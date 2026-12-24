"""S4 review gate: LLM critic against external-behavior regressions before a diff is applied.

The critic gets the solution, the original problem record, the normalized diff, the
before/after source of changed target functions and caller snippets, so it judges real
effects instead of guessing from a diff fragment. Rejects only three red lines: less
externally visible information, changed workflow/judgement, unrelated additions.
Anchors: squeeze-v3-design.md §4.
"""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

from squeeze import v3util

_VERDICTS = {"allow", "reject"}
_VERDICT_ALIASES = {
    "allow": "allow", "允许": "allow", "通过": "allow", "同意": "allow", "pass": "allow", "ok": "allow", "approve": "allow",
    "reject": "reject", "拒绝": "reject", "不通过": "reject", "驳回": "reject", "block": "reject",
}


def _norm_verdict(value) -> str:
    s = str(value or "").strip().lower()
    if s in _VERDICT_ALIASES:
        return _VERDICT_ALIASES[s]
    if any(k in s for k in ("拒绝", "不通过", "不予通过", "驳回", "reject", "block", "deny")):
        return "reject"
    if any(k in s for k in ("允许", "通过", "同意", "allow", "pass", "approve")):
        return "allow"
    return s

_SYSTEM = """你在审查一个 Python 项目的改动是否可以应用。你会看到：修改方案、原始问题记录、改动 diff、被改函数的改前/改后代码与调用点摘录。
只按三条红线判断：
1. 对外可见的信息不变：函数的返回值、写出的文件内容、生成的文本、发起的调用，不得变少、变模糊或被截断。
2. 对外行为不变：正常流程照常走完（该执行的步骤不得跳过或失效），结果的计算与判定不变。
3. 不做方案之外的事：改动只实现方案描述的内容，不顺手新增无关逻辑或重构。
落在任一条判 reject；等价简化、修复缺陷、去掉不改变结果的执行（提前退出、去重复步骤、缓存）、调整重试或默认参数、内部实现改变但对外返回不变、删除无调用的死代码判 allow。拿不准时，只有落在上述三条才 reject。
只输出 JSON：{"verdict":"allow|reject","reason":"一句话，写明依据哪一条与位置","suggested_fix":"不通过时给出满足要求的最小改法，否则写 none"}"""

_SYSTEM_OVERALL = """你在审查一个 Python 项目一轮多处改动合并后的总 diff 是否可以保留。下面给出每条已应用方案的摘要与合并后的总 diff。
检查跨改动的相互破坏：两处改动互相抵消、重复删除同一实现、一处依赖另一处已删掉的代码、合并后流程步骤缺失或顺序改变、对外返回的信息变少。没有这些问题判 allow。
只输出 JSON：{"verdict":"allow|reject","reason":"一句话","suggested_fix":"不通过时写明问题位置，否则写 none"}"""


def _validate(data: dict) -> list[str]:
    errs: list[str] = []
    if not isinstance(data, dict):
        return ["顶层不是 JSON 对象"]
    if _norm_verdict(data.get("verdict")) not in _VERDICTS:
        errs.append("verdict 必须是 allow 或 reject")
    if not str(data.get("reason") or "").strip():
        errs.append("缺 reason")
    return errs


def _symbol(text: str, name: str) -> str | None:
    """Source of the first def/method named `name` in `text` (None when absent)."""
    if not text:
        return None
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return None
    lines = text.splitlines()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            start = min([node.lineno] + [d.lineno for d in node.decorator_list])
            return "\n".join(lines[start - 1 : node.end_lineno])
    return None


def build_context(
    before: dict[str, str],
    after_texts: dict[str, str],
    targets: list[dict],
    max_chars: int = 14000,
) -> str:
    """Before/after source of changed target functions, new files, and caller snippets."""
    parts: list[str] = []
    for t in targets:
        path = str(t.get("path") or "")
        sym = str(t.get("symbol") or "").strip()
        if not path:
            continue
        if t.get("new"):
            text = after_texts.get(path) or ""
            if text:
                parts.append(f"===== 新文件 {path} =====\n" + text[:6000])
            continue
        if sym:
            name = sym.split(".")[-1]
            old_src = _symbol(before.get(path, ""), name)
            new_src = _symbol(after_texts.get(path) or "", name)
            if old_src or new_src:
                parts.append(f"===== {path}:{sym} 改前 =====\n" + (old_src or "（原文件不存在该符号）"))
                parts.append(f"===== {path}:{sym} 改后 =====\n" + (new_src or "（该符号已被删除）"))
        else:
            old_text = before.get(path, "") or ""
            new_text = after_texts.get(path) or ""
            if old_text or new_text:
                if len(old_text) + len(new_text) <= 8000:
                    parts.append(f"===== {path} 改前 =====\n" + old_text)
                    parts.append(f"===== {path} 改后 =====\n" + new_text)
    locs = [
        f"{t.get('path')}:{int(t.get('start') or 0)}"
        for t in targets
        if not t.get("new") and int(t.get("start") or 0) > 0
    ]
    callers = v3util.callsite_context(before, locs, max_chars=2500, max_sites=3)
    if callers:
        parts.append("===== 调用点上下文 =====\n" + callers)
    out = "\n\n".join(parts)
    if len(out) > max_chars:
        out = out[:max_chars] + "\n...（上下文过长，已截断）"
    return out


def review_change(
    client, sol: dict, diff: str, raw_dir: Path, tag: str,
    problem: dict | None = None, context: str = "",
) -> dict:
    """One critic call on a normalized diff; returns {'verdict','reason','suggested_fix'}."""
    brief = {
        k: sol.get(k) for k in (
            "problem_id", "type", "change", "contract",
            "why_it_works", "generalization", "risk", "revert_if",
        )
    }
    body = diff if len(diff) <= 24000 else diff[:24000] + "\n...（diff 过长，只给前 24000 字符）"
    user = "方案：\n" + json.dumps(brief, ensure_ascii=False, indent=1)
    if problem:
        user += "\n\n原始问题记录：\n" + json.dumps(problem, ensure_ascii=False, indent=1)
    user += "\n\n改动 diff：\n```diff\n" + body + "\n```"
    if context:
        user += "\n\n改动前后的相关代码：\n" + context
    user += "\n\n只输出 JSON。"
    data = v3util.ask_valid(
        client, _SYSTEM, user, tag=f"review-{tag}", raw_dir=raw_dir, stage="s4",
        validate=_validate, max_tokens=2000,
    )
    return {
        "verdict": _norm_verdict(data.get("verdict")),
        "reason": str(data.get("reason") or "").strip(),
        "suggested_fix": str(data.get("suggested_fix") or "").strip(),
    }


_OVERALL_DIFF_LIMIT = 30000


def _split_diff(diff: str) -> list[str]:
    """Split a unified diff into file chunks on `diff --git` headers."""
    chunks: list[str] = []
    cur: list[str] = []
    for line in diff.splitlines(keepends=True):
        if line.startswith("diff --git ") and cur:
            chunks.append("".join(cur))
            cur = [line]
        else:
            cur.append(line)
    if cur:
        chunks.append("".join(cur))
    return chunks or [diff]


def _split_oversized(chunk: str, limit: int) -> list[str]:
    """Split one oversized file chunk on hunk headers; hard-split a single huge hunk."""
    units: list[str] = []
    cur: list[str] = []
    for line in chunk.splitlines(keepends=True):
        if line.startswith("@@ ") and cur:
            units.append("".join(cur))
            cur = [line]
        else:
            cur.append(line)
    if cur:
        units.append("".join(cur))
    parts: list[str] = []
    for unit in units:
        while len(unit) > limit:
            parts.append(unit[:limit])
            unit = unit[limit:]
        if unit:
            parts.append(unit)
    return parts


_SYMBOL_DEF = re.compile(r"^(?:async\s+def|def|class)\s+([A-Za-z_]\w*)")
_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_DIFF_HEADER = re.compile(r"^diff --git a/\S+ b/(\S+)")
_MIN_DEF_LEN = 4
_RELATED_BUDGET = 12000


def _chunk_info(chunk: str) -> tuple[frozenset[str], frozenset[str]]:
    """Files in one file-chunk and, for a deleted file, its module stems."""
    files: set[str] = set()
    deleted = False
    for line in chunk.splitlines():
        m = _DIFF_HEADER.match(line)
        if m:
            files.add(m.group(1))
        elif line.startswith("deleted file mode"):
            deleted = True
    stems: set[str] = set()
    if deleted:
        for f in files:
            base = f.rsplit("/", 1)[-1]
            stem = base[:-3] if base.endswith(".py") else base
            if len(stem) >= _MIN_DEF_LEN and not (stem.startswith("__") and stem.endswith("__")):
                stems.add(stem)
    return frozenset(files), frozenset(stems)


def _piece_meta(text: str, files: frozenset[str] = frozenset(),
                stems: frozenset[str] = frozenset()) -> dict:
    """Files, added/removed def-class names, and changed-line identifiers of one diff piece."""
    out_files: set[str] = set(files)
    defs: set[str] = set(stems)
    idents: set[str] = set()
    for line in text.splitlines():
        m = _DIFF_HEADER.match(line)
        if m:
            out_files.add(m.group(1))
            continue
        if line.startswith(("deleted file mode", "+++", "---", "@@", "index ", "similarity ",
                            "rename ", "new file mode", "old mode", "new mode", "Binary files")):
            continue
        if line.startswith(("+", "-")):
            body = line[1:]
            idents.update(_IDENT.findall(body))
            m = _SYMBOL_DEF.match(body.strip())
            if m:
                name = m.group(1)
                if len(name) >= _MIN_DEF_LEN and not (name.startswith("__") and name.endswith("__")):
                    defs.add(name)
    return {"files": out_files, "defs": defs, "idents": idents}


def _related(a: dict, b: dict) -> bool:
    """Two diff pieces may interact: same file, or one removes/changes a def the other touches."""
    if a["files"] & b["files"]:
        return True
    return bool((a["defs"] & b["idents"]) or (b["defs"] & a["idents"]))


def _related_text(prior: list[str], budget: int) -> tuple[str, bool]:
    """Join prior related diff texts within `budget`; returns (text, truncated)."""
    parts: list[str] = []
    used = 0
    truncated = False
    for j, txt in enumerate(prior, 1):
        header = f"--- 前序相关改动 {j}/{len(prior)} ---\n"
        remain = budget - used
        if remain <= len(header):
            truncated = True
            break
        if len(txt) <= remain - len(header):
            parts.append(header + txt)
            used += len(header) + len(txt)
        else:
            parts.append(header + txt[: remain - len(header)] + "\n...（该段原文过长，已截断）\n")
            truncated = True
            break
    if len(parts) < len(prior):
        truncated = True
    return "".join(parts), truncated


def _plan_segments(diff: str, limit: int) -> list[dict]:
    """Pack pieces into segments; related pieces share a group so the later ones see earlier text.

    Related = same file, or a removed/changed def whose name appears in the other's changed lines.
    A group that does not fit one call keeps its earlier segments' raw diff as `prior`.
    """
    if len(diff) <= limit:
        return [{"text": diff, "group": 0, "prior": []}]
    pieces: list[str] = []
    metas: list[dict] = []
    for chunk in _split_diff(diff):
        files, stems = _chunk_info(chunk)
        parts = [chunk] if len(chunk) <= limit else _split_oversized(chunk, limit)
        for p in parts:
            pieces.append(p)
            metas.append(_piece_meta(p, files, stems))
    parent = list(range(len(pieces)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(len(pieces)):
        for j in range(i + 1, len(pieces)):
            if _related(metas[i], metas[j]):
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri
    groups: dict[int, list[int]] = {}
    for i in range(len(pieces)):
        groups.setdefault(find(i), []).append(i)
    segs: list[dict] = []
    for gid, idxs in sorted(groups.items(), key=lambda kv: kv[1][0]):
        packed: list[str] = []
        cur = ""
        for i in idxs:
            p = pieces[i]
            if cur and len(cur) + len(p) > limit:
                packed.append(cur)
                cur = ""
            cur += p
        if cur:
            packed.append(cur)
        for k, txt in enumerate(packed):
            segs.append({"text": txt, "group": gid, "prior": packed[:k]})
    return segs or [{"text": diff, "group": 0, "prior": []}]


def _segment_brief(seg: str) -> dict:
    """Files touched and defs/classes removed in one segment, for cross-segment context."""
    meta = _piece_meta(seg)
    removed: list[str] = []
    for line in seg.splitlines():
        if line.startswith("-") and not line.startswith("---"):
            m = _SYMBOL_DEF.match(line[1:].strip())
            if m:
                removed.append(m.group(1))
    return {"files": sorted(meta["files"]), "removed_symbols": sorted(set(removed))}


def _ask_overall(client, briefs: list[dict], body: str, note: str, tag: str, raw_dir: Path) -> dict:
    """One overall-critic call over `body`; raises v3util.StageError when no valid answer."""
    user = "已应用的方案：\n" + json.dumps(briefs, ensure_ascii=False, indent=1)
    if note:
        user += "\n\n" + note
    user += "\n\n合并后的总 diff：\n```diff\n" + body + "\n```\n\n只输出 JSON。"
    data = v3util.ask_valid(
        client, _SYSTEM_OVERALL, user, tag=tag, raw_dir=raw_dir, stage="s4",
        validate=_validate, max_tokens=2000,
    )
    return {
        "verdict": _norm_verdict(data.get("verdict")),
        "reason": str(data.get("reason") or "").strip(),
        "suggested_fix": str(data.get("suggested_fix") or "").strip(),
    }


def review_overall(
    client, applied_solutions: list[dict], diff: str, raw_dir: Path,
    limit: int = _OVERALL_DIFF_LIMIT, related_budget: int = _RELATED_BUDGET,
) -> dict:
    """Overall cross-change critic; related changes share a segment, long ones see prior text.

    Only an explicit allow passes. A failed or incomplete review returns verdict
    `no_verdict` (never allow), so the caller reverts instead of keeping the change.
    """
    briefs = [
        {k: s.get(k) for k in ("problem_id", "type", "change", "contract", "targets")}
        for s in applied_solutions
    ]
    segments = _plan_segments(diff, max(1000, int(limit)))
    total = len(segments)
    if total == 1:
        try:
            out = _ask_overall(client, briefs, segments[0]["text"], "", "review-overall", raw_dir)
        except v3util.StageError as exc:
            return {"verdict": "no_verdict", "reason": f"整体审查未完成（调用或校验失败）：{exc}",
                    "suggested_fix": "none", "skipped": False, "segments": 1, "done": 0}
        return {**out, "skipped": False, "segments": 1, "done": 1}
    seen: list[dict] = []
    done = 0
    for i, seg in enumerate(segments, 1):
        note = (
            f"总 diff 超过上限，已切成 {total} 段依次审查；当前是第 {i}/{total} 段。"
            f"此前 {i - 1} 段已审且未发现问题，后续段在下一轮。只看本段以及与已审部分的相互影响。"
        )
        if seen:
            note += (
                "\n前序各段改动摘要（改到的文件与被删除的函数/类，用来看跨段依赖或重复删除）：\n"
                + json.dumps(seen, ensure_ascii=False)
            )
        if seg["prior"]:
            related, cut = _related_text(seg["prior"], max(0, int(related_budget)))
            note += (
                "\n本段与以下前序改动互相影响（改到同一文件或同一函数/类），请连同这些原文一起看，"
                "判断是否互相抵消、重复删除、依赖已删代码：\n```diff\n" + related + "\n```"
            )
            if cut:
                note += "\n（前序相关改动原文过长，超出部分已截断未展示。）"
        try:
            out = _ask_overall(client, briefs, seg["text"], note, f"review-overall-s{i}", raw_dir)
        except v3util.StageError as exc:
            return {"verdict": "no_verdict", "reason": f"整体审查第 {i}/{total} 段未完成：{exc}",
                    "suggested_fix": "none", "skipped": False, "segments": total, "done": done}
        if out["verdict"] == "reject":
            return {**out, "reason": f"第 {i}/{total} 段：{out['reason']}",
                    "skipped": False, "segments": total, "done": i}
        seen.append({"segment": i, **_segment_brief(seg["text"])})
        done = i
    return {"verdict": "allow", "reason": f"总 diff 分 {total} 段审查，全部通过",
            "suggested_fix": "none", "skipped": False, "segments": total, "done": total}
