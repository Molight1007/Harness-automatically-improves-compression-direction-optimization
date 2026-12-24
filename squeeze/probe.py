"""Static candidate discovery. Everything here is a *floor*, never a delete list.

A static hit means "nobody calls this by name", not "this is redundant". The
autoCode cleanup reported 357 lines this way and a human found 8,860: a 24x gap.
So every candidate carries `floor_only=True` and must survive `judge` first.

Class methods are scanned too, and removal cascades: a method only called by
another zero-reference method is itself zero-reference (best_agent had 63 such
lines hidden inside `AgenticSystem`).
"""

from __future__ import annotations

import ast
from dataclasses import asdict, dataclass
from typing import Iterable, Iterator

from squeeze import graph as depgraph

# Names a harness calls without a visible reference (tool registries, hooks).
_CONVENTION_NAMES = {"tool_function", "tool_info", "tool_name", "setup", "teardown"}
# Methods the stdlib calls by dynamic dispatch: ast.NodeVisitor does
# getattr(self, "visit_" + type(node).__name__). Scanning class methods without
# this guard reports every visitor method as zero-reference.
_CONVENTION_PREFIXES = ("visit_", "test_")


@dataclass
class Candidate:
    kind: str          # dead_file | zero_ref | pure_forward | hotspot
    path: str
    symbol: str        # function/class name, empty for whole files
    start: int         # 1-based line span, 0 for whole file
    end: int
    k_lines_nb: int
    floor_only: bool = True
    suspicion: str = ""  # why a static hit may be wrong
    hint: str = ""       # for hotspot candidates: the known cost claim

    def as_dict(self) -> dict:
        return asdict(self)


def _count_name(text: str, name: str) -> int:
    """Raw occurrences across every file, including the defining one (discipline 3)."""
    return sum(1 for line in text.splitlines() if name in line)


def _is_pure_forward(node: ast.AST) -> bool:
    body = [s for s in getattr(node, "body", []) if not isinstance(s, ast.Expr) or not isinstance(s.value, ast.Constant)]
    if len(body) != 1 or not isinstance(body[0], ast.Return):
        return False
    value = body[0].value
    return isinstance(value, ast.Call)


def _iter_defs(nodes: Iterable[ast.AST]) -> Iterator[ast.AST]:
    """Top-level defs plus one level of class methods; nested defs are skipped."""
    for node in nodes:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield node
        elif isinstance(node, ast.ClassDef):
            yield node
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    yield sub


def _blank_span(text: str, start: int, end: int) -> str:
    """Replace a 1-based inclusive line span with empty lines so counting skips it."""
    lines = text.splitlines(keepends=True)
    for i in range(max(0, start - 1), min(len(lines), end)):
        lines[i] = "\n" if lines[i].endswith("\n") else ""
    return "".join(lines)


def _dynamic_guard(path: str, graph: depgraph.Graph) -> str:
    """Return a reason to distrust 'dead' when runtime loading may reach the file."""
    dirname = path.rsplit("/", 1)[0] if "/" in path else ""
    if dirname in graph.dynamic_dirs:
        return f"directory {dirname}/ loads modules at runtime"
    if dirname in graph.dynamic_open_dirs:
        return f"directory {dirname}/ has dynamic loads with unknown targets"
    return ""


def scan(sources: dict[str, str], entries: Iterable[str], k_of: dict[str, int]) -> list[Candidate]:
    """Find whole-file and symbol-level candidates. `k_of` maps path to net code."""
    graph = depgraph.build(sources)
    out: list[Candidate] = []
    whole_file: set[str] = set()

    for path in depgraph.dead_files(graph, list(entries)):
        if not path.endswith(".py"):
            continue
        if path.startswith("tests/") or "/tests/" in path:
            continue  # test files are not shipped and never deletion targets
        guard = _dynamic_guard(path, graph)
        # A file nobody imports is only a candidate if no test imports it either.
        test_refs = [c for c in depgraph.referenced_by(graph, path) if c.startswith("tests/")]
        if test_refs:
            continue
        if path.endswith("__init__.py"):
            continue
        whole_file.add(path)
        out.append(
            Candidate(
                kind="dead_file",
                path=path,
                symbol="",
                start=0,
                end=0,
                k_lines_nb=k_of.get(path, 0),
                suspicion=guard or ("referenced by tests" if test_refs else ""),
            )
        )

    # Symbol scan with cascade: a symbol whose only mentions sit inside already
    # zero-reference spans is zero-reference too (blank -> recount -> new hits).
    working = dict(sources)
    seen: set[tuple[str, str]] = set()
    for _round in range(5):
        all_text = "\n".join(working.values())
        found: list[Candidate] = []
        for path, text in working.items():
            if path.startswith("tests/") or path in whole_file:
                continue
            try:
                tree = ast.parse(text)
            except SyntaxError:
                continue
            for node in _iter_defs(tree.body):
                name = node.name
                if name.startswith("__") and name.endswith("__"):
                    continue
                if name in _CONVENTION_NAMES:
                    continue  # tool registration looks these up by name at runtime
                if name.startswith(_CONVENTION_PREFIXES):
                    continue  # ast visitor / pytest dispatch by name
                if (path, name) in seen:
                    continue
                span = (node.lineno, node.end_lineno or node.lineno)
                occurrences = _count_name(all_text, name)
                # Name appears once => definition only, so nothing can call it.
                # Two or more => it has a caller; removing it would mean rewriting the
                # caller, which is a replacement job and out of scope for this version.
                if occurrences <= 1:
                    kind = "pure_forward" if _is_pure_forward(node) else "zero_ref"
                    found.append(
                        Candidate(
                            kind=kind,
                            path=path,
                            symbol=name,
                            start=span[0],
                            end=span[1],
                            k_lines_nb=max(1, span[1] - span[0] + 1),
                            suspicion="name may be reached via getattr/registry",
                        )
                    )
        if not found:
            break
        for c in found:
            seen.add((c.path, c.symbol))
            out.append(c)
            if c.symbol and c.path in working:
                # Blank so the next round can discover symbols only this one referenced.
                working[c.path] = _blank_span(working[c.path], c.start, c.end)
    return sorted(out, key=lambda c: -c.k_lines_nb)
