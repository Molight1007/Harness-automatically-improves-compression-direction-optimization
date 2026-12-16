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

VISIBILITY_RULE = """【红线：模型能看到的信息就是能力，不得靠削减它省 token】
这是一个做任务的 coding agent。它做题时能看到的全部输入只有：任务指令与系统提示词、对话历史（含此前每次工具调用返回的完整输出）、当前这次工具返回的文本、工具的名称/说明/参数定义。
这些内容是它完成任务所依赖的信息本身，不是冗余。严禁提出任何让它们变少、变模糊或被截断的改动，例如：
- 截断、摘要、折叠、丢弃对话历史或旧的工具输出；
- 对工具输出做截断或省略（只留头尾也算）；
- 文件读取默认只返回前面一部分（原实现返回全文的）；
- 写操作默认不再返回修改后的内容；
- 删除或缩短模型会读到的提示词、工具说明、参数定义。
即使能省很多 token、即使理由写着「以后可按需再读」，也一律禁止。
提任何改动前，先讲清：这段代码/文本在一次任务里做什么、谁依赖它、改坏后模型会缺什么；说不清就不许动。
合法的省 token/省时间方向只有：去掉重复执行的步骤或测试、避免无效等待和反复重试、成功即早停、缓存或合并重复计算、用程序代替不必要的模型调用、删除真正无人使用的死代码。改写必须保持模型能看到的内容不变。"""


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
    """Ask until `validate(data) == []`; one corrective retry, then StageError."""
    msg = user
    errors: list[str] = []
    for attempt in range(2):
        t = tag if attempt == 0 else f"{tag}-retry"
        data = ask_json(client, system, msg, t, raw_dir, stage, max_tokens=max_tokens)
        errors = validate(data)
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
