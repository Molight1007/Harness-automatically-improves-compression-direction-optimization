"""Import graph for one agent directory: who reaches whom, and which files are dead.

Two facts this module exists to prevent:
  - a file that nothing imports may still be loaded at runtime (`importlib` + glob),
  - a file that only tests import is not a product file.
Both were real mistakes in the autoCode cleanup (2.4% dead code, 848 lines of
dynamically loaded tools nearly deleted).

Dynamic loads are found by AST in every program file (not by same-line regex):
calls, f-strings and simple constant/join expressions resolve to files where possible;
a site whose target is still unknown keeps its caller's directory alive and out of hard evidence.
"""

from __future__ import annotations

import ast
import fnmatch
import posixpath
import re
from dataclasses import dataclass, field
from typing import Sequence

_LOADERS = frozenset({"import_module", "__import__", "glob", "iglob", "rglob"})
_WILDCARDS = "*?["
_LITERALISH = re.compile(r"[\w]")


@dataclass
class Graph:
    forward: dict[str, tuple[str, ...]]
    reverse: dict[str, tuple[str, ...]]
    unresolved: list[tuple[str, str]] = field(default_factory=list)
    dynamic_dirs: set[str] = field(default_factory=set)
    dynamic_refs: list[dict] = field(default_factory=list)
    dynamic_keep: set[str] = field(default_factory=set)
    dynamic_open_dirs: set[str] = field(default_factory=set)


def _module_name(path: str) -> str:
    return path[:-3].replace("/", ".") if path.endswith(".py") else path.replace("/", ".")


def _dirname(path: str) -> str:
    return path.rsplit("/", 1)[0] if "/" in path else ""


def _literal_hits(literal: str, base_dir: str, sources: dict[str, str]) -> set[str]:
    """Files a dynamic-loading string literal can refer to (best effort; empty when unknown)."""
    s = literal.strip().replace("\\", "/")
    if not s:
        return set()
    if any(ch in s for ch in _WILDCARDS):
        pattern = s.rsplit("/", 1)[-1]
        d = base_dir
        if "/" in s:
            head = s.rsplit("/", 1)[0]
            d = posixpath.normpath(posixpath.join(base_dir, head) if base_dir else head)
            d = "" if d == "." else d
        return {
            p for p in sources
            if _dirname(p) == d and fnmatch.fnmatch(p.rsplit("/", 1)[-1], pattern)
        }
    cand = s[:-3] if s.endswith(".py") else s
    if cand.startswith("__") and cand.endswith("__"):
        return set()
    tail = "/".join(x for x in cand.replace(".", "/").split("/") if x)
    if not tail:
        return set()
    hits = {
        p for p in sources
        if p[:-3] == tail or p[:-3].endswith("/" + tail) or p[:-3].startswith(tail + "/")
    }
    if not hits and "/" not in tail:
        hits = {p for p in sources if p.rsplit("/", 1)[-1][:-3] == tail}
    return hits


def _pattern_hits(pattern: str, base_dir: str, sources: dict[str, str]) -> set[str]:
    """Files a resolved string pattern can reach; `*` marks a part only known at runtime."""
    s = pattern.strip().replace("\\", "/")
    if not s:
        return set()
    if not any(ch in s for ch in _WILDCARDS):
        return _literal_hits(s, base_dir, sources)
    segs = s.split("/")
    # A pattern whose first directory segment is pure wildcard (e.g. f"{d}/*.py") is too broad.
    if len(segs) > 1 and not _LITERALISH.search(segs[0]):
        return set()
    if len(segs) == 1 and not s.endswith(".py") and not _LITERALISH.search(s):
        return set()
    if "/" in s or s.endswith(".py") or s.startswith("*."):
        if "/" in s:
            if s.startswith("/"):
                target = posixpath.normpath(s).lstrip("/")
            else:
                joined = posixpath.join(base_dir, s) if base_dir else s
                target = posixpath.normpath(joined)
                if target.startswith("./"):
                    target = target[2:]
            return {p for p in sources if fnmatch.fnmatch(p, target)}
        return {
            p for p in sources
            if _dirname(p) == base_dir and fnmatch.fnmatch(p.rsplit("/", 1)[-1], s)
        }
    m = s[:-3] if s.endswith(".py") else s
    mpat = "/".join(x for x in m.replace(".", "/").split("/") if x)
    return {
        p for p in sources
        if p.endswith(".py") and (
            fnmatch.fnmatch(p[:-3], mpat) or fnmatch.fnmatch(p.rsplit("/", 1)[-1][:-3], mpat)
        )
    }


def _string_pattern(node: ast.expr, env: dict[str, str]) -> str | None:
    """Best-effort string pattern for an expression; None when it is not statically string-like.

    Constant parts stay literal, runtime parts become `*`, so prefixes and suffixes still anchor.
    """
    if isinstance(node, ast.Constant):
        return node.value if isinstance(node.value, str) else None
    if isinstance(node, ast.Name):
        return env.get(node.id)
    if isinstance(node, ast.JoinedStr):
        parts: list[str] = []
        for v in node.values:
            if isinstance(v, ast.Constant) and isinstance(v.value, str):
                parts.append(v.value)
            elif isinstance(v, ast.FormattedValue) and v.format_spec is None:
                sub = _string_pattern(v.value, env)
                parts.append(sub if sub is not None else "*")
            else:
                parts.append("*")
        return "".join(parts)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _string_pattern(node.left, env)
        right = _string_pattern(node.right, env)
        if left is not None and right is not None:
            return left + right
        return None
    if isinstance(node, ast.Call):
        name = _loader_name(node.func)
        if name == "join":
            pats = [_string_pattern(a, env) for a in node.args]
            if pats and all(p is not None for p in pats):
                return "/".join(p for p in pats if p is not None)
    return None


def _loader_name(func: ast.expr) -> str:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return ""


def _update_env(st: ast.stmt, env: dict[str, str]) -> None:
    """Track simple string constants (`X = "s"`, `X = A + ".b"`); drop X when re-assigned unknown."""
    if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
        name = st.targets[0].id
        pat = _string_pattern(st.value, env)
    elif isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name):
        name = st.target.id
        pat = _string_pattern(st.value, env) if st.value is not None else None
    else:
        return
    if pat is not None:
        env[name] = pat
    else:
        env.pop(name, None)


def _module_env(tree: ast.Module) -> dict[str, str]:
    """Module-level string constants, including simple top-level if/try bodies."""
    env: dict[str, str] = {}

    def walk(stmts: list[ast.stmt]) -> None:
        for st in stmts:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            _update_env(st, env)
            walk(_stmt_children(st))

    walk(tree.body)
    return env


def _stmt_exprs(st: ast.stmt) -> list[ast.expr]:
    """Expressions evaluated by this statement itself (not by its nested statements)."""
    if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return list(st.decorator_list) + list(st.args.defaults) + [d for d in st.args.kw_defaults if d]
    if isinstance(st, ast.ClassDef):
        return list(st.decorator_list) + list(st.bases)
    if isinstance(st, ast.If):
        return [st.test]
    if isinstance(st, (ast.For, ast.AsyncFor)):
        return [st.iter]
    if isinstance(st, ast.While):
        return [st.test]
    if isinstance(st, (ast.With, ast.AsyncWith)):
        return [it.context_expr for it in st.items]
    if isinstance(st, ast.Return):
        return [st.value] if st.value else []
    if isinstance(st, ast.Assign):
        return [st.value] + list(st.targets)
    if isinstance(st, ast.AnnAssign):
        return [st.value] if st.value else []
    if isinstance(st, ast.Expr):
        return [st.value]
    if isinstance(st, ast.Raise):
        return [st.exc] if st.exc else []
    if isinstance(st, ast.Assert):
        return [st.test]
    return []


def _stmt_children(st: ast.stmt) -> list[ast.stmt]:
    kids: list[ast.stmt] = []
    for name in ("body", "orelse", "finalbody"):
        part = getattr(st, name, None)
        if isinstance(part, list):
            kids.extend(x for x in part if isinstance(x, ast.stmt))
    handlers = getattr(st, "handlers", None)
    if handlers:
        for h in handlers:
            kids.extend(h.body)
    return kids


def _record_site(call: ast.Call, env: dict[str, str], path: str, base_dir: str,
                 sources: dict[str, str]) -> dict:
    patterns: list[str] = []
    for a in list(call.args) + [kw.value for kw in call.keywords]:
        if isinstance(a, ast.Starred):
            continue
        p = _string_pattern(a, env)
        if p is not None and p.strip():
            patterns.append(p.strip().replace("\\", "/"))
    hits: set[str] = set()
    for p in patterns:
        hits |= _pattern_hits(p, base_dir, sources)
    return {
        "path": path, "line": call.lineno, "literals": patterns,
        "hits": sorted(hits), "resolved": bool(hits),
    }


def _dynamic_sites(path: str, text: str, sources: dict[str, str],
                   tree: ast.Module | None = None) -> list[dict]:
    """Runtime-loading call sites in one file plus the files their arguments can reach."""
    try:
        tree = tree if tree is not None else ast.parse(text)
    except SyntaxError:
        return []
    out: list[dict] = []
    base_dir = _dirname(path)

    def visit_expr(expr: ast.expr, env: dict[str, str]) -> None:
        for node in ast.walk(expr):
            if isinstance(node, ast.Call) and _loader_name(node.func) in _LOADERS:
                out.append(_record_site(node, env, path, base_dir, sources))

    def collect(stmts: list[ast.stmt], env: dict[str, str]) -> None:
        for st in stmts:
            if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                defaults = _stmt_exprs(st)
                for expr in defaults:
                    visit_expr(expr, env)
                collect(st.body, dict(env))
                continue
            for expr in _stmt_exprs(st):
                visit_expr(expr, env)
            _update_env(st, env)
            collect(_stmt_children(st), env)

    collect(tree.body, dict(_module_env(tree)))
    out.sort(key=lambda r: r["line"])
    return out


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
    """Parse imports and dynamic loads in every file; unresolved sites keep a dir live."""
    known = {_module_name(p): p for p in sources}
    forward: dict[str, list[str]] = {p: [] for p in sources}
    unresolved: list[tuple[str, str]] = []
    dynamic_dirs: set[str] = set()
    dynamic_refs: list[dict] = []
    dynamic_keep: set[str] = set()
    dynamic_open_dirs: set[str] = set()

    for path, text in sources.items():
        try:
            tree = ast.parse(text)
        except SyntaxError:
            unresolved.append((path, "<syntax-error>"))
            continue
        dirname = _dirname(path)
        sites = _dynamic_sites(path, text, sources, tree)
        for site in sites:
            if site["hits"]:
                dynamic_keep.update(site["hits"])
                dynamic_open_dirs.update(_dirname(p) for p in site["hits"])
            else:
                # Target only known at runtime: keep the caller's directory alive and non-hard.
                dynamic_keep.update(p for p in sources if _dirname(p) == dirname)
                dynamic_open_dirs.add(dirname)
        if sites:
            dynamic_refs.extend(sites)
            if path.endswith("__init__.py"):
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
        dynamic_refs=dynamic_refs,
        dynamic_keep=dynamic_keep,
        dynamic_open_dirs=dynamic_open_dirs,
    )


def closure(graph: Graph, entries: Sequence[str]) -> set[str]:
    """Files reachable from entry points, plus files kept alive by dynamic loads."""
    seen: set[str] = set(graph.dynamic_keep)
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
    # Importing pkg.mod also runs pkg/__init__.py, so a reached package keeps its initialiser.
    for path in list(seen):
        parts = path.split("/")[:-1]
        for i in range(1, len(parts) + 1):
            init = "/".join(parts[:i]) + "/__init__.py"
            if init in graph.forward:
                seen.add(init)
    return seen


def dead_files(graph: Graph, entries: Sequence[str]) -> tuple[str, ...]:
    """Files no entry reaches. Callers must still check test references."""
    reachable = closure(graph, entries)
    return tuple(sorted(p for p in graph.forward if p not in reachable))


def referenced_by(graph: Graph, path: str) -> tuple[str, ...]:
    """Files importing this one, excluding itself."""
    return tuple(c for c in graph.reverse.get(path, ()) if c != path)
