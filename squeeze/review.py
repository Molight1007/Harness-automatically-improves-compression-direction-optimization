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


def review_overall(
    client, applied_solutions: list[dict], diff: str, raw_dir: Path
) -> dict:
    """One critic call over the cumulative diff of all applied solutions (cross-change check)."""
    briefs = [
        {k: s.get(k) for k in ("problem_id", "type", "change", "contract", "targets")}
        for s in applied_solutions
    ]
    body = diff if len(diff) <= 30000 else diff[:30000] + "\n...（总 diff 过长，只给前 30000 字符）"
    user = (
        "已应用的方案：\n" + json.dumps(briefs, ensure_ascii=False, indent=1)
        + "\n\n合并后的总 diff：\n```diff\n" + body + "\n```\n\n只输出 JSON。"
    )
    data = v3util.ask_valid(
        client, _SYSTEM_OVERALL, user, tag="review-overall", raw_dir=raw_dir, stage="s4",
        validate=_validate, max_tokens=2000,
    )
    return {
        "verdict": _norm_verdict(data.get("verdict")),
        "reason": str(data.get("reason") or "").strip(),
        "suggested_fix": str(data.get("suggested_fix") or "").strip(),
    }
