"""Import graph for one agent directory: who reaches whom, and which files are dead.

Two facts this module exists to prevent:
  - a file that nothing imports may still be loaded at runtime (`importlib` + glob),
  - a file that only tests import is not a product file.
Both were real mistakes in the autoCode cleanup (2.4% dead code, 848 lines of
dynamically loaded tools nearly deleted).
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from typing import Sequence

_DYNAMIC_IMPORT = re.compile(r"import_module|__import__|glob\(")


@dataclass
class Graph:
    forward: dict[str, tuple[str, ...]]
    reverse: dict[str, tuple[str, ...]]
    unresolved: list[tuple[str, str]] = field(default_factory=list)
    dynamic_dirs: set[str] = field(default_factory=set)


def _module_name(path: str) -> str:
    return path[:-3].replace("/", ".") if path.endswith(".py") else path.replace("/", ".")


def _resolve(module: str, path: str, known: dict[str, str]) -> str | None:
    """Map an imported module name to a file in the scanned set."""
    if module.startswith("."):
        parts = path.split("/")[:-1]
        for token in module.split("."):
            if token == "":
                continue
            if token == "..":
                if parts:
                    parts.pop()
            else:
                parts.append(token)
        candidate = ".".join(parts)
    else:
        candidate = module
    while candidate:
        if candidate in known:
            return known[candidate]
        # `from tools import x` resolves to the package initialiser, which is also
        # where the dynamic-loading guard lives.
        if f"{candidate}.__init__" in known:
            return known[f"{candidate}.__init__"]
        if "." not in candidate:
            break
        candidate = candidate.rsplit(".", 1)[0]
    return None


def build(sources: dict[str, str]) -> Graph:
    """Parse imports; a directory whose __init__ loads modules dynamically is kept alive."""
    known = {_module_name(p): p for p in sources}
    forward: dict[str, list[str]] = {p: [] for p in sources}
    unresolved: list[tuple[str, str]] = []
    dynamic_dirs: set[str] = set()

    for path, text in sources.items():
        try:
            tree = ast.parse(text)
        except SyntaxError:
            unresolved.append((path, "<syntax-error>"))
            continue
        dirname = path.rsplit("/", 1)[0] if "/" in path else ""
        if path.endswith("__init__.py") and _DYNAMIC_IMPORT.search(text):
            dynamic_dirs.add(dirname)

        for node in ast.walk(tree):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = node.module or ""
                if node.level:
                    base = "." * node.level + base
                names = [base]
                # `from pkg import mod` where mod is a sibling file
                for alias in node.names:
                    names.append(f"{base}.{alias.name}" if base and not base.startswith(".") else base + alias.name)
            for name in names:
                target = _resolve(name, path, known)
                if target and target != path:
                    forward[path].append(target)
                elif not target and not name.startswith(("os", "sys", "json", "re", "ast", "io", "typing")):
                    unresolved.append((path, name))

    reverse: dict[str, list[str]] = {p: [] for p in sources}
    for path, targets in forward.items():
        for target in set(targets):
            reverse[target].append(path)

    return Graph(
        forward={p: tuple(sorted(set(t))) for p, t in forward.items()},
        reverse={p: tuple(sorted(c)) for p, c in reverse.items()},
        unresolved=unresolved,
        dynamic_dirs=dynamic_dirs,
    )


def closure(graph: Graph, entries: Sequence[str]) -> set[str]:
    """Files reachable from the given entry points."""
    seen: set[str] = set()
    stack = [e for e in entries if e in graph.forward]
    while stack:
        path = stack.pop()
        if path in seen:
            continue
        seen.add(path)
        if path.rsplit("/", 1)[0] in graph.dynamic_dirs:
            # whole directory is live: its modules are imported at runtime
            seen.update(p for p in graph.forward if p.rsplit("/", 1)[0] == path.rsplit("/", 1)[0])
            continue
        stack.extend(t for t in graph.forward[path] if t not in seen)
    return seen


def dead_files(graph: Graph, entries: Sequence[str]) -> tuple[str, ...]:
    """Files no entry reaches. Callers must still check test references."""
    reachable = closure(graph, entries)
    return tuple(sorted(p for p in graph.forward if p not in reachable))


def referenced_by(graph: Graph, path: str) -> tuple[str, ...]:
    """Files importing this one, excluding itself."""
    return tuple(c for c in graph.reverse.get(path, ()) if c != path)
