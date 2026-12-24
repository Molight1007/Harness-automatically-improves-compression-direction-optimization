"""Shared helpers for the v3 four-stage pipeline (prep -> map -> audit -> impl -> solve -> apply).

Everything here is deterministic or a thin wrapper around `llm.Client`; no stage logic.
Anchors: `squeeze-v3-design.md` §5, §9.
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

from squeeze import llm

# S2 finding kinds whose output never affects the result (treated as strong evidence, deletable).
# Aliases are accepted so model wording like always_true/unused_result lands on the same bucket.
NOOP_KINDS = frozenset({"noop", "always_true", "verdict_ignored", "outcome_independent", "unused_result"})

REVIEW_METHOD = """【审查方法】对每段代码按同一顺序判断：
1. 职责：它解决什么问题，在什么时机被调用，输入什么、产出什么、由谁使用结果。
2. 实现：从程序入口沿调用路径确认它是否真的被执行、结果是否被使用（给出 file:line；动态入口、注册表、字符串调用同样算）。
3. 结论：active 在用，且按职责工作；superseded 同一职责已有另一实现完整接管，旧路径不再被调用；unwired 代码存在，但从程序入口不可达或结果无人使用；waste 执行了，但不改变结果。此外，在用但意义不大的功能（职责重复、仅做简单转发或格式转换、只为遗留路径服务）记为 low_value，须单独列出并附证据与删或改的建议。
约束：改动必须保持程序对外可见的行为——函数返回值、写出的文件内容、生成的文本、发起的调用——不得减少调用方得到的信息，也不得改变计算与判定的结果；优化只允许来自去掉不改变结果的执行、修复缺陷和等价简化。"""


class StageError(RuntimeError):
    """A stage cannot continue safely (bad output or transport failure)."""


def save_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def dump_raw(raw_dir: Path, name: str, text: str) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_") or "raw"
    (raw_dir / f"{safe}.txt").write_text(text or "", encoding="utf-8")


def ask_json(
    client: llm.Client,
    system: str,
    user: str,
    tag: str,
    raw_dir: Path,
    stage: str,
    max_tokens: int = 10000,
    tries: int = 2,
) -> dict:
    """One JSON answer; transport/parse errors retry once with a larger token cap."""
    last: Exception | None = None
    for attempt in range(tries):
        cap = max_tokens if attempt == 0 else max(max_tokens * 2, 16000)
        try:
            raw = client.ask(system, user, tag=f"{stage}:{tag}", max_tokens=cap)
        except llm.LLMError as exc:
            last = exc
            continue
        dump_raw(raw_dir, f"{stage}-{tag}-a{attempt + 1}", raw)
        try:
            return llm.Client.parse_json(raw)
        except llm.LLMError as exc:
            last = exc
            continue
    raise StageError(f"{stage}:{tag}: {last}")


def ask_valid(
    client: llm.Client,
    system: str,
    user: str,
    tag: str,
    raw_dir: Path,
    stage: str,
    validate,
    max_tokens: int = 10000,
) -> dict:
    """Ask until `validate(data) == []`; up to 3 attempts, then StageError."""
    msg = user
    errors: list[str] = []
    for attempt in range(3):
        t = tag if attempt == 0 else (f"{tag}-retry" if attempt == 1 else f"{tag}-retry{attempt}")
        data = ask_json(client, system, msg, t, raw_dir, stage, max_tokens=max_tokens)
        try:
            errors = validate(data)
        except Exception as exc:  # noqa: BLE001 - malformed output must become a retry, not a crash
            errors = [f"校验时遇到无法处理的字段: {type(exc).__name__}: {exc}"]
        if not errors:
            return data
        msg = (
            user
            + "\n\n上一次输出不合格处：\n- "
            + "\n- ".join(errors[:8])
            + "\n请只按要求的结构完整重新输出一次 JSON，修正上述问题。"
        )
    raise StageError(f"{stage}:{tag}: 输出校验失败: {'; '.join(errors[:3])}")


def num_lines(text: str, start: int = 1) -> str:
    return "\n".join(f"{i:4d}| {line}" for i, line in enumerate(text.splitlines(), start))


def as_int(value, default: int = 0) -> int:
    """Best-effort int for model-produced fields; callers validate before normalizing."""
    try:
        if isinstance(value, bool):
            return int(value)
        return int(value)
    except (TypeError, ValueError):
        return default


def is_int_like(value) -> bool:
    if isinstance(value, bool):
        return True
    if isinstance(value, int):
        return True
    if isinstance(value, str) and value.strip().lstrip("-").isdigit():
        return True
    return False


def parse_loc(loc: str) -> tuple[str, int, int]:
    """`path:12-30` or `path:12` or `path` -> (path, start, end)."""
    s = str(loc or "").strip()
    m = re.match(r"^(.+?):(\d+)(?:\s*-\s*(\d+))?$", s)
    if m:
        a = int(m.group(2))
        b = int(m.group(3) or a)
        return m.group(1).strip(), a, max(a, b)
    return s, 0, 0


_LOC_SPLIT_RE = re.compile(r"[,;，；\n]+")


def loc_list(value) -> list[str]:
    """Normalize a location field (string, comma/分号 joined string, or list) into location strings."""
    items = value if isinstance(value, (list, tuple)) else [value]
    out: list[str] = []
    for item in items:
        for part in _LOC_SPLIT_RE.split(str(item or "")):
            part = part.strip()
            if part:
                out.append(part)
    return out


def first_loc(value, default: str = "") -> str:
    """First normalized location from a possibly multi-valued location field."""
    locs = loc_list(value)
    return locs[0] if locs else default


def text_list(value) -> list[str]:
    """Normalize an id/name field that may be a list or a comma-joined string."""
    if isinstance(value, (list, tuple)):
        items = list(value)
    else:
        items = re.split(r"[,;，；\n]+", str(value or ""))
    return [str(x).strip() for x in items if str(x).strip()]


def truthy(value) -> bool:
    """Boolean coercion for model-produced flags such as `new`."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value or "").strip().lower() in ("true", "1", "yes", "y", "是")


def file_of(loc: str) -> str:
    return parse_loc(loc)[0]


def snippet(sources: dict[str, str], loc: str, radius: int = 40) -> str:
    path, a, b = parse_loc(loc)
    if path not in sources:
        return ""
    lines = sources[path].splitlines()
    if not lines:
        return ""
    if a <= 0:
        a = b = 1
    lo = max(1, a - radius)
    hi = min(len(lines), max(b, a) + radius)
    body = "\n".join(lines[lo - 1 : hi])
    return f"===== {path} (lines {lo}-{hi}) =====\n" + num_lines(body, lo)


def _enclosing_span(text: str, line: int) -> tuple[int, int, str] | None:
    """Innermost def/class span containing `line` (decorators included)."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return None
    best = None

    def span(node):
        start = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
        return start, (node.end_lineno or node.lineno)

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            s, e = span(node)
            if s <= line <= e:
                best = (s, e, node.name, node)
                break
    if best is None:
        return None
    while True:
        found = None
        for child in getattr(best[3], "body", []):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                s, e = span(child)
                if s <= line <= e:
                    found = (s, e, child.name, child)
                    break
        if found is None:
            break
        best = found
    return best[0], best[1], best[2]


def context_for(sources: dict[str, str], loc: str, radius: int = 60, max_chars: int = 9000) -> str:
    """Enclosing def/class body (full) plus up to 4 call sites; falls back to +/-radius snippet."""
    path, a, b = parse_loc(loc)
    text = sources.get(path)
    if not text:
        return ""
    lines = text.splitlines()
    if not lines or a <= 0:
        return snippet(sources, loc, radius)
    span = _enclosing_span(text, a)
    if span is None or (span[1] - span[0] + 1) > 240:
        return snippet(sources, loc, radius)
    start, end, name = span
    parts = [
        f"===== {path} 中 {name} 的完整实现 (lines {start}-{end}) =====\n"
        + num_lines("\n".join(lines[start - 1 : end]), start)
    ]
    pat = re.compile(rf"\b{re.escape(name)}\s*\(")
    sites: list[tuple[str, int]] = []
    for p2, t2 in sorted(sources.items()):
        if p2.startswith("tests/") or "/tests/" in p2:
            continue
        for i, ln in enumerate(t2.splitlines(), 1):
            if p2 == path and start <= i <= end:
                continue
            s = ln.strip()
            if s.startswith(("def ", "async def ", "class ")) or not pat.search(ln):
                continue
            sites.append((p2, i))
            if len(sites) >= 4:
                break
        if len(sites) >= 4:
            break
    for p2, i in sites:
        l2 = sources[p2].splitlines()
        lo = max(1, i - 2)
        hi = min(len(l2), i + 2)
        parts.append(
            f"--- 调用点 {p2}:{i} ---\n" + num_lines("\n".join(l2[lo - 1 : hi]), lo)
        )
    out = "\n\n".join(parts)
    if len(out) > max_chars:
        return snippet(sources, loc, min(radius, 45))
    return out


def callsite_context(
    sources: dict[str, str], locs: list[str], max_chars: int = 3000, max_sites: int = 4
) -> str:
    """Short caller snippets for the symbols enclosing `locs` (tests skipped, budgeted)."""
    symbols: list[str] = []
    spans: list[tuple[str, int, int]] = []
    for loc in locs:
        path, a, _ = parse_loc(loc)
        text = sources.get(path)
        if not text or a <= 0:
            continue
        span = _enclosing_span(text, a)
        if span:
            name = span[2]
            if name.startswith("__") and name.endswith("__"):
                continue
            if name not in symbols:
                symbols.append(name)
                spans.append((path, span[0], span[1]))
    if not symbols:
        return ""
    sites: list[tuple[str, int, str]] = []
    for p2, t2 in sorted(sources.items()):
        if p2.startswith("tests/") or "/tests/" in p2:
            continue
        lines = t2.splitlines()
        for i, ln in enumerate(lines, 1):
            s = ln.strip()
            if s.startswith(("def ", "async def ", "class ", "#")):
                continue
            hit = next((sym for sym in symbols if re.search(rf"\b{re.escape(sym)}\s*\(", ln)), None)
            if hit is None:
                continue
            if any(p2 == sp[0] and sp[1] <= i <= sp[2] for sp in spans):
                continue
            sites.append((p2, i, hit))
            if len(sites) >= max_sites:
                break
        if len(sites) >= max_sites:
            break
    parts: list[str] = []
    used = 0
    seen: set[tuple[str, int]] = set()
    for p2, i, sym in sites:
        if (p2, i) in seen:
            continue
        seen.add((p2, i))
        l2 = sources[p2].splitlines()
        lo = max(1, i - 3)
        hi = min(len(l2), i + 3)
        block = (
            f"--- 调用点 {p2}:{i}（调用 {sym}）---\n"
            + num_lines("\n".join(l2[lo - 1 : hi]), lo)
        )
        if used + len(block) > max_chars:
            break
        parts.append(block)
        used += len(block)
    return "\n".join(parts)
