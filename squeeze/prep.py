"""S0 deterministic preparation: scope filtering, index, and full-coverage chunks.

Scope discipline: docs/tests/configs/data are excluded and listed in 00_excluded.json;
every kept `.py` line must land in exactly one chunk (asserted, never truncated).
Anchors: squeeze-v3-design.md §3.1, §6.
"""

from __future__ import annotations

import ast
from pathlib import Path

from squeeze import graph as depgraph
from squeeze import k as kmod
from squeeze.v3util import num_lines

_SKIP_DIRS = {
    ".git", "__pycache__", ".venv", "venv", "node_modules",
    ".pytest_cache", ".mypy_cache", ".idea", ".tmp", "backup",
}
_DOC_SUFFIXES = {".md", ".rst", ".txt"}
_CFG_SUFFIXES = {".json", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".jsonl"}


def read_py(root: Path) -> dict[str, str]:
    """All .py files under root (tests included); used by apply/restore gates."""
    out: dict[str, str] = {}
    for p in sorted(root.rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        out[p.relative_to(root).as_posix()] = p.read_text(encoding="utf-8")
    return out


def _exclude_reason(rel: str) -> str:
    if rel.startswith("tests/") or "/tests/" in rel:
        return "tests/ 为测试目录，不参与分析与修改"
    suffix = Path(rel).suffix.lower()
    if suffix in _DOC_SUFFIXES:
        return "文档，不是程序"
    if suffix in _CFG_SUFFIXES:
        return "配置/数据，不是程序"
    return "非程序文件"


def collect_scope(root: Path) -> tuple[dict[str, str], list[dict]]:
    """Return (included .py sources, excluded file list with reasons)."""
    included: dict[str, str] = {}
    excluded: list[dict] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        parts = rel.split("/")
        if any(part in _SKIP_DIRS for part in parts):
            continue
        if any(part.startswith(".") for part in parts[:-1]):
            continue
        if p.suffix.lower() == ".py" and not (rel.startswith("tests/") or "/tests/" in rel):
            included[rel] = p.read_text(encoding="utf-8")
        else:
            excluded.append({"path": rel, "reason": _exclude_reason(rel)})
    return included, excluded


def _symbols(text: str) -> list[dict]:
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []
    out: list[dict] = []

    def add(node, name: str, kind: str) -> None:
        start = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
        out.append({
            "name": name, "kind": kind,
            "start": start, "end": node.end_lineno or node.lineno,
        })

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            add(node, node.name, "function")
        elif isinstance(node, ast.ClassDef):
            add(node, node.name, "class")
            for sub in node.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    add(sub, f"{node.name}.{sub.name}", "method")
    return out


def collect_tests(root: Path, limit: int = 400) -> list[str]:
    """Read-only names of test functions under tests/ dirs; never treated as editable code."""
    out: list[str] = []
    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(root).as_posix()
        if not (rel.startswith("tests/") or "/tests/" in rel):
            continue
        if "__pycache__" in path.parts or path.name.startswith("."):
            continue
        try:
            tree = ast.parse(path.read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeDecodeError):
            continue
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
                out.append(f"{rel}::{node.name}")
            elif isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
                for sub in node.body:
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) and sub.name.startswith("test_"):
                        out.append(f"{rel}::{node.name}.{sub.name}")
            if len(out) >= limit:
                return out
    return out


def build_index(sources: dict[str, str], entries: list[str], tests: list[str] | None = None) -> dict:
    """Global index: files, symbols, K, imports, unreachable files, dynamic sites, test names."""
    g = depgraph.build(sources)
    files: dict[str, dict] = {}
    for path, text in sources.items():
        try:
            k = kmod.count_lines_nb(text)
        except kmod.MeasureError:
            k = len(text.splitlines())
        files[path] = {
            "lines": len(text.splitlines()),
            "chars": len(text),
            "k_lines_nb": k,
            "symbols": _symbols(text),
            "imports": list(g.forward.get(path, ())),
            "imported_by": list(g.reverse.get(path, ())),
        }
    reachable = depgraph.closure(g, entries)
    open_dirs = set(g.dynamic_open_dirs)

    def _open_dir(p: str) -> bool:
        return (p.rsplit("/", 1)[0] if "/" in p else "") in open_dirs

    return {
        "entries": list(entries),
        "files": files,
        "orphan_files": sorted(p for p in sources if p not in reachable and not _open_dir(p)),
        "dynamic_dirs": sorted(g.dynamic_dirs),
        "dynamic_open_dirs": sorted(open_dirs),
        "dynamic_open_files": sorted(p for p in sources if p not in reachable and _open_dir(p)),
        "dynamic_refs": g.dynamic_refs,
        "tests": list(tests or []),
    }


def brief_index(index: dict) -> str:
    """Compact index text given to the model alongside chunks."""
    rows = []
    for path, info in sorted(index["files"].items()):
        syms = ", ".join(f"{s['name']}@{s['start']}" for s in info["symbols"][:14])
        imp = ", ".join(info["imports"][:8])
        rows.append(
            f"- {path} ({info['lines']} lines, K={info['k_lines_nb']}) symbols: {syms or '-'}; imports: {imp or '-'}"
        )
    orphan = ", ".join(index.get("orphan_files", [])) or "-"
    text = (
        "Global index (file, symbols@start-line, imports):\n"
        + "\n".join(rows)
        + f"\nUnreachable-from-entry files (still included as code): {orphan}"
    )
    tests = index.get("tests") or []
    if tests:
        shown = tests[:200]
        tail = f"\n（共 {len(tests)} 个，仅列前 {len(shown)} 个）" if len(tests) > len(shown) else ""
        text += (
            "\n\n测试函数清单（只读参考：不要修改测试；仅用于判断哪些行为被测试固定）：\n"
            + "\n".join(f"- {t}" for t in shown)
            + tail
        )
    return text


def _split_file_parts(path: str, text: str, max_chars: int) -> list[dict]:
    """Split an oversized file on top-level AST boundaries (line slices by budget)."""
    lines = text.splitlines()
    if not lines:
        return [{"path": path, "start": 1, "end": 0}]
    n = len(lines)
    if len(text) <= max_chars:
        return [{"path": path, "start": 1, "end": n}]

    breaks = {0}
    try:
        tree = ast.parse(text)
        for node in tree.body:
            idx = node.lineno - 1
            if 0 < idx < n:
                breaks.add(idx)
    except SyntaxError:
        pass
    cuts = sorted(breaks | {n})
    raw_segs = [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1)]

    expanded: list[tuple[int, int]] = []
    for a, b in raw_segs:
        seg_chars = sum(len(lines[i]) + 1 for i in range(a, b))
        if seg_chars <= max_chars:
            expanded.append((a, b))
            continue
        start = a
        acc = 0
        for i in range(a, b):
            line_chars = len(lines[i]) + 1
            if acc and acc + line_chars > max_chars:
                expanded.append((start, i))
                start, acc = i, 0
            acc += line_chars
        if start < b:
            expanded.append((start, b))

    parts: list[tuple[int, int]] = []
    for a, b in expanded:
        seg_chars = sum(len(lines[i]) + 1 for i in range(a, b))
        if parts:
            la, lb = parts[-1]
            prev_chars = sum(len(lines[i]) + 1 for i in range(la, lb))
            if prev_chars + seg_chars <= max_chars and lb == a:
                parts[-1] = (la, b)
                continue
        parts.append((a, b))
    return [{"path": path, "start": a + 1, "end": b} for a, b in parts]


def _part_chars(part: dict, sources: dict[str, str]) -> int:
    lines = sources[part["path"]].splitlines()
    return sum(len(x) + 1 for x in lines[part["start"] - 1 : part["end"]])


def _neighbors(chunk_files: set[str], index: dict, sources: dict[str, str], limit: int = 3000) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    used = 0
    for path in sorted(chunk_files):
        info = index["files"].get(path, {})
        for target in info.get("imports", []):
            if target in chunk_files or target in seen or target not in sources:
                continue
            seen.add(target)
            tinfo = index["files"].get(target, {})
            syms = [s for s in tinfo.get("symbols", []) if s["kind"] != "class"] or tinfo.get("symbols", [])
            lines = sources[target].splitlines()
            blocks = []
            for s in syms[:2]:
                seg = "\n".join(lines[s["start"] - 1 : min(s["end"], s["start"] + 13)])
                blocks.append(f"--- {target}:{s['start']} {s['name']} ---\n" + num_lines(seg, s["start"]))
            text = f"[跨块引用摘录 {target}]\n" + "\n".join(blocks)
            if not blocks:
                continue
            if len(text) > 1200:
                text = text[:1200] + "\n[truncated]"
            if used + len(text) > limit:
                break
            out.append(text)
            used += len(text)
            if len(out) >= 4:
                return out
    return out


def make_chunks(index: dict, sources: dict[str, str], max_chars: int = 30000) -> list[dict]:
    """Dependency-cluster chunks covering every source line exactly once."""
    parent = {p: p for p in sources}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for path, info in index["files"].items():
        for target in info.get("imports", []):
            if target in parent:
                union(path, target)
    # Same-directory files share a chunk (prompts/, tools/, utils/ stay together when they fit).
    by_dir: dict[str, list[str]] = {}
    for path in sorted(sources):
        by_dir.setdefault(path.rsplit("/", 1)[0] if "/" in path else "", []).append(path)
    for files in by_dir.values():
        for other in files[1:]:
            union(files[0], other)

    comps: dict[str, list[str]] = {}
    for path in sorted(sources):
        comps.setdefault(find(path), []).append(path)

    chunks_parts: list[list[dict]] = []
    for key in sorted(comps, key=lambda k: comps[k][0]):
        units: list[dict] = []
        for path in comps[key]:
            units.extend(_split_file_parts(path, sources[path], max_chars))
        cur: list[dict] = []
        cur_chars = 0
        for part in units:
            chars = _part_chars(part, sources)
            if cur and cur_chars + chars > max_chars:
                chunks_parts.append(cur)
                cur, cur_chars = [], 0
            cur.append(part)
            cur_chars += chars
        if cur:
            chunks_parts.append(cur)

    out: list[dict] = []
    for i, parts in enumerate(chunks_parts, 1):
        files = sorted({p["path"] for p in parts})
        out.append({
            "id": f"c{i}",
            "files": files,
            "parts": parts,
            "chars": sum(_part_chars(p, sources) for p in parts),
            "neighbors": _neighbors(set(files), index, sources),
        })
    return out


def assert_coverage(chunks: list[dict], sources: dict[str, str]) -> None:
    """Every line of every included file is in exactly one chunk part."""
    covered: dict[str, list[tuple[int, int]]] = {p: [] for p in sources}
    for ch in chunks:
        for part in ch["parts"]:
            covered[part["path"]].append((part["start"], part["end"]))
    for path, text in sources.items():
        total = len(text.splitlines())
        spans = sorted((a, b) for a, b in covered.get(path, []) if b >= a)
        expect = 1
        for a, b in spans:
            if a != expect:
                raise ValueError(f"chunk coverage gap/overlap in {path}: expected line {expect}, got span {a}-{b}")
            expect = b + 1
        if total == 0:
            if spans:
                raise ValueError(f"chunk coverage oddity in empty file {path}: {spans}")
            continue
        if expect != total + 1:
            raise ValueError(f"chunk coverage incomplete in {path}: covered to {expect - 1} of {total}")


def render_chunk(chunk: dict, sources: dict[str, str]) -> str:
    out = [f"【分块 {chunk['id']}】包含文件: {', '.join(chunk['files'])}"]
    for part in chunk["parts"]:
        lines = sources[part["path"]].splitlines()
        seg = "\n".join(lines[part["start"] - 1 : part["end"]])
        out.append(f"\n===== {part['path']} (lines {part['start']}-{part['end']}) =====")
        out.append(num_lines(seg, part["start"]))
    if chunk.get("neighbors"):
        out.append("\n【跨块引用摘录（接口参考）】")
        out.extend(chunk["neighbors"])
    return "\n".join(out)
