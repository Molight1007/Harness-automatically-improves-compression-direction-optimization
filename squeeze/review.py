"""S4 review gate: LLM critic against external-behavior regressions before a diff is applied.

Static gates only catch crashes; this asks whether a change reduces what callers receive
(return values, file contents, generated text, issued calls) or alters how results are
computed and judged. Uncertain answers count as reject. Anchors: squeeze-v3-design.md §4.
"""

from __future__ import annotations

import json
from pathlib import Path

from squeeze import v3util

_VERDICTS = {"allow", "reject"}

_SYSTEM = """你在审查一个 Python 项目的改动是否可以应用。依据两条：
1. 对外可见的信息不变：函数的返回值、写出的文件内容、生成的文本、发起的调用，不得变少、变模糊或被截断。
2. 对外行为不变：正常流程照常走完（该执行的步骤不得跳过或失效），结果的计算与判定不变。
落在第 1 或第 2 条的改动判 reject；等价简化、修复缺陷、去掉不改变结果的执行（提前退出、去重复步骤、缓存）、调整重试或默认参数、内部实现改变但对外返回不变、删除无调用的死代码判 allow。拿不准时，只有落在第 1 或第 2 条才 reject。
只输出 JSON：{"verdict":"allow|reject","reason":"一句话","suggested_fix":"不通过时给出满足要求的最小改法，否则写 none"}"""


def _validate(data: dict) -> list[str]:
    errs: list[str] = []
    if not isinstance(data, dict):
        return ["顶层不是 JSON 对象"]
    if str(data.get("verdict") or "").strip().lower() not in _VERDICTS:
        errs.append("verdict 必须是 allow 或 reject")
    if not str(data.get("reason") or "").strip():
        errs.append("缺 reason")
    return errs


def review_change(client, sol: dict, diff: str, raw_dir: Path, tag: str) -> dict:
    """One critic call on a normalized diff; returns {'verdict','reason','suggested_fix'}."""
    brief = {
        k: sol.get(k) for k in (
            "problem_id", "type", "change", "contract",
            "why_it_works", "generalization", "risk", "revert_if",
        )
    }
    body = diff if len(diff) <= 16000 else diff[:16000] + "\n...（diff 过长，只给前 16000 字符）"
    user = (
        "方案：\n" + json.dumps(brief, ensure_ascii=False, indent=1)
        + "\n\n改动 diff：\n```diff\n" + body + "\n```\n\n只输出 JSON。"
    )
    data = v3util.ask_valid(
        client, _SYSTEM, user, tag=f"review-{tag}", raw_dir=raw_dir, stage="s4",
        validate=_validate, max_tokens=2000,
    )
    return {
        "verdict": str(data.get("verdict") or "").strip().lower(),
        "reason": str(data.get("reason") or "").strip(),
        "suggested_fix": str(data.get("suggested_fix") or "").strip(),
    }
