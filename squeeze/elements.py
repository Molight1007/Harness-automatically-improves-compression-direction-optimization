"""Deterministic atom inventory and hard-coupling groups for the v3 layered harness map.

Atoms are functions/methods, prompt texts, tool modules, or remaining module-level code; the LLM
groups atoms into blocks and assigns layers, while coverage and coupling are program-audited.
Anchors: docs/Harness分层切块与分层优先级指标_设计v3_20261221.md §3.
"""

from __future__ import annotations

import ast
import math
import re
from collections import defaultdict

from squeeze import gates
from squeeze import k as kmod

LAYERS: dict[str, str] = {
    "L0": "入口与配置",
    "L1": "控制流与编排",
    "L2": "提示词与上下文",
    "L3": "工具与动作面",
    "L4": "模型调用",
    "L5": "环境与仓库操作",
    "L6": "状态与辅助",
}
SCORE_LAYERS = tuple(k for k in LAYERS if k != "L0")

_PROMPT_MIN_CHARS = 600
_ENV_WORDS = ("docker", "sandbox", "git", "shell", "bash", "repo", "workspace", "filesystem")
_CTRL_WORDS = ("agent", "loop", "control", "orchestr", "plan", "router", "workflow", "runner", "evaluate")
GENERIC_NAMES = {"main", "run", "init", "call", "test", "setup", "close", "start", "stop"}


def layer_hint(path: str, kind: str = "code") -> str:
    """Deterministic layer guess from kind/path/name; a hint only, never an audit verdict."""
    low = path.lower()
    name = low.rsplit("/", 1)[-1]
    stem = name[:-3] if name.endswith(".py") else name
    if kind == "prompt" or "prompt" in low or "instruction" in low:
        return "L2"
    if kind == "tool" or low.startswith("tools/"):
        return "L3"
    if "llm" in stem or "model_client" in stem or "api_client" in stem:
        return "L4"
    if any(w in low for w in _ENV_WORDS):
        return "L5"
    if stem in ("config", "settings", "constants") or low.startswith("config"):
        return "L0"
    if any(w in stem for w in _CTRL_WORDS):
        return "L1"
    return "L6"


def _slice(text: str, ranges: list[list[int]]) -> str:
    lines = text.splitlines()
    out: list[str] = []
    for a, b in ranges:
        if b >= a:
            out.extend(lines[max(0, a - 1) : b])
    return "\n".join(out)


def _span_k(segment: str) -> int:
    if not segment.strip():
        return 0
    for cand in (segment, _dedent(segment)):
        try:
            return kmod.count_lines_nb(cand)
        except kmod.MeasureError:
            continue
    return len(segment.splitlines())


def _dedent(text: str) -> str:
    lines = text.splitlines()
    first = next((ln for ln in lines if ln.strip()), "")
    prefix = len(first) - len(first.lstrip())
    if prefix == 0:
        return text
    pad = " " * prefix
    return "\n".join(ln[len(pad):] if ln.startswith(pad) else ln for ln in lines)


def _chars(text: str, ranges: list[list[int]]) -> int:
    lines = text.splitlines()
    return sum(len(lines[i - 1]) + 1 for a, b in ranges for i in range(a, b + 1) if 1 <= i <= len(lines))


def _tool_info_chars(text: str) -> int:
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return 0
    lines = text.splitlines()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "tool_info":
            return len("\n".join(lines[node.lineno - 1 : node.end_lineno or node.lineno]))
    return 0


_MIN_LIT_CHARS = 12


def _doc_ids(tree: ast.AST) -> set[int]:
    ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = getattr(node, "body", [])
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
                    and isinstance(body[0].value.value, str):
                ids.add(id(body[0].value))
    return ids


def _lit_chars(node: ast.AST, skip: set[int] | None = None) -> int:
    """Characters of non-docstring string literals inside node; counts prompt text embedded in functions."""
    skip = skip or set()
    total = 0
    for sub in ast.walk(node):
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str) and id(sub) not in skip:
            if len(sub.value) >= _MIN_LIT_CHARS:
                total += len(sub.value)
    return total


def _gaps(ranges: list[tuple[int, int]], total: int) -> list[list[int]]:
    out: list[list[int]] = []
    cur = 1
    for a, b in sorted(ranges):
        if a > cur:
            out.append([cur, a - 1])
        cur = max(cur, b + 1)
    if cur <= total:
        out.append([cur, total])
    return out


def _protected(path: str, symbol: str) -> bool:
    return (path, symbol) in gates.PROTECTED_SYMBOLS


def _atom(kind: str, path: str, symbol: str, ranges: list[list[int]], text: str, k: int,
          chars: int, visible_chars: int, layer: str) -> dict:
    return {
        "id": "",
        "kind": kind,
        "path": path,
        "symbol": symbol,
        "ranges": ranges,
        "layer_hint": layer,
        "k_lines_nb": k,
        "chars": chars,
        "visible_chars": visible_chars,
        "visible_tokens_est": int(math.ceil(visible_chars / 4)) if visible_chars else 0,
        "protected": _protected(path, symbol),
        "file_protected": path in gates.PROTECTED_WHOLE_DELETE,
    }


def _classify_file(path: str, text: str) -> list[dict]:
    lines = text.splitlines()
    n = len(lines)
    if n == 0:
        return []
    name = path.rsplit("/", 1)[-1]
    if path.startswith("prompts/") and name.endswith(".py"):
        try:
            ptree = ast.parse(text)
            vis = _lit_chars(ptree, _doc_ids(ptree))
        except SyntaxError:
            vis = 0
        vis = vis or len(text)
        return [_atom("prompt", path, name[:-3], [[1, n]], text, _span_k(text), len(text), vis, "L2")]
    if path.startswith("tools/") and name.endswith(".py") and name != "__init__.py":
        vis = _tool_info_chars(text) or len(text)
        return [_atom("tool", path, name[:-3], [[1, n]], text, _span_k(text), len(text), vis, layer_hint(path, "tool"))]

    try:
        tree = ast.parse(text)
    except SyntaxError:
        return [_atom("module", path, "<module>", [[1, n]], text, _span_k(text), len(text), 0, layer_hint(path))]

    doc_ids = _doc_ids(tree)
    funcs: list[tuple[str, str, int, int, ast.AST]] = []
    prompts: list[tuple[str, int, int]] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            start = min([node.lineno] + [d.lineno for d in node.decorator_list])
            funcs.append((node.name, "function", start, node.end_lineno or node.lineno, node))
        elif isinstance(node, ast.ClassDef):
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    start = min([sub.lineno] + [d.lineno for d in sub.decorator_list])
                    funcs.append((f"{node.name}.{sub.name}", "method", start, sub.end_lineno or sub.lineno, sub))
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            value = node.value
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            if isinstance(value, ast.Constant) and isinstance(value.value, str) and len(value.value) >= _PROMPT_MIN_CHARS:
                sym = targets[0].id if targets and isinstance(targets[0], ast.Name) else "<prompt>"
                prompts.append((sym, node.lineno, node.end_lineno or node.lineno))

    atoms: list[dict] = []
    covered: list[tuple[int, int]] = []
    for sym, kind, start, end, node in funcs:
        ranges = [[start, end]]
        seg = _slice(text, ranges)
        vis = _lit_chars(node, doc_ids)
        atoms.append(_atom(kind, path, sym, ranges, text, _span_k(seg), len(seg), vis, layer_hint(path)))
        covered.append((start, end))
    for sym, start, end in prompts:
        ranges = [[start, end]]
        seg = _slice(text, ranges)
        atoms.append(_atom("prompt", path, sym, ranges, text, _span_k(seg), len(seg), len(seg), "L2"))
        covered.append((start, end))

    gaps = _gaps(covered, n)
    if gaps:
        others = sum(a["k_lines_nb"] for a in atoms)
        total_k = _span_k(text)
        gchars = _chars(text, gaps)
        atoms.append(_atom("module", path, "<module>", gaps, text, max(0, total_k - others), gchars, 0, layer_hint(path)))
    return atoms


def _ref_text(atom: dict, sources: dict[str, str]) -> str:
    return _slice(sources.get(atom["path"], ""), atom["ranges"])


def _leaf(symbol: str) -> str:
    return symbol.rsplit(".", 1)[-1]


def _mentions(text: str, name: str) -> bool:
    return bool(name) and re.search(rf"\b{re.escape(name)}\b", text) is not None


def _hard_groups(atoms: list[dict], sources: dict[str, str]) -> list[list[str]]:
    """Same-file atoms that must stay in one block: mutual references, prompt + its consumer."""
    parent = {a["id"]: a["id"] for a in atoms}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    by_file: dict[str, list[dict]] = defaultdict(list)
    for a in atoms:
        if a["kind"] in ("function", "method", "prompt") and a["ranges"]:
            by_file[a["path"]].append(a)

    for path, items in by_file.items():
        texts = {a["id"]: _ref_text(a, sources) for a in items}
        for i, a in enumerate(items):
            for b in items[i + 1 :]:
                na, nb = _leaf(a["symbol"]), _leaf(b["symbol"])
                if not na or not nb or na == nb:
                    continue
                if a["kind"] == "prompt" or b["kind"] == "prompt":
                    prompt_atom, other = (a, b) if a["kind"] == "prompt" else (b, a)
                    prompt_name = prompt_atom["symbol"].rsplit(".", 1)[-1]
                    if prompt_name and prompt_name != "<prompt>" and _mentions(texts[other["id"]], prompt_name):
                        union(a["id"], b["id"])
                    continue
                if _mentions(texts[a["id"]], nb) and _mentions(texts[b["id"]], na):
                    union(a["id"], b["id"])

    groups: dict[str, list[str]] = defaultdict(list)
    for a in atoms:
        groups[find(a["id"])].append(a["id"])
    return sorted((sorted(ids) for ids in groups.values() if len(ids) > 1), key=lambda g: g[0])


def atom_text(atom: dict, sources: dict[str, str]) -> str:
    """Source slice covered by one atom (for static mention counts)."""
    return _slice(sources.get(atom["path"], ""), atom["ranges"])


def build_elements(sources: dict[str, str]) -> dict:
    """Build sorted atoms with stable ids, hard coupling groups, and size summary."""
    atoms: list[dict] = []
    for path in sorted(sources):
        atoms.extend(_classify_file(path, sources[path]))
    atoms.sort(key=lambda a: (a["path"], a["ranges"][0][0] if a["ranges"] else 0, a["symbol"]))
    for i, a in enumerate(atoms, 1):
        a["id"] = f"a{i:03d}"
    groups = _hard_groups(atoms, sources)
    kinds: dict[str, int] = defaultdict(int)
    for a in atoms:
        kinds[a["kind"]] += 1
    return {
        "atoms": atoms,
        "hard_groups": groups,
        "summary": {
            "atom_count": len(atoms),
            "by_kind": dict(sorted(kinds.items())),
            "k_total": sum(a["k_lines_nb"] for a in atoms),
            "visible_tokens_est_total": sum(a["visible_tokens_est"] for a in atoms),
            "protected_atoms": sum(1 for a in atoms if a["protected"]),
            "hard_group_count": len(groups),
        },
    }
