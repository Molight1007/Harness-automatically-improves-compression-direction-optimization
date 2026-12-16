"""S4 review gate: LLM critic against visibility/behavior regressions before a diff is applied.

Static gates only catch crashes; this asks whether a change removes what the solving model can
see (tool output / history / file content / prompt) or deletes/alters behavior still needed at
runtime. Uncertain answers count as reject. Anchors: squeeze-v3-design.md §4.
"""

from __future__ import annotations

import json
from pathlib import Path

from squeeze import v3util

_VERDICTS = {"allow", "reject"}

_SYSTEM = """你是改动审查员。下面是一个自动改进工具给「会自我修改的 coding agent」提出的改动方案和对应代码 diff。
这个 agent 做题时，模型能看到的全部输入只有：任务指令与系统提示词、对话历史（含此前每次工具调用返回的完整输出）、当前这次工具的返回文本、工具的名称/说明/参数定义。这些是它完成任务所依赖的信息本身。
只拒绝以下两类改动：
A. 让模型能看到的内容变少或变模糊：截断、摘要、折叠或丢弃工具输出或对话历史；文件读取默认只返回一部分（原来返回全文的）；写操作默认不再返回修改后的内容；删除或缩短模型会读到的提示词、工具说明、参数定义。
B. 删掉或废掉仍在工作的关键步骤（例如不再执行测试、不再评分、不再把结果写回、把正常流程变成不可用），或者让评分、测试结果明显判错。
以下情况一律允许（allow），不要拒绝：等价简化、修复 bug、增加提前退出或早停、跳过无用的重复步骤、缓存重复计算、调整重试策略或默认参数、修改平局裁决规则、改工具内部实现但返回给模型的内容不变、删除静态确认零引用且不在关键流程里的死代码。
拿不准时：影响属于 A 或 B 才 reject，否则 allow。
只输出 JSON：{"verdict":"allow|reject","reason":"一句话","suggested_fix":"若不通过，给出满足要求的最小改法；没有就写 none"}"""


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
            "problem_id", "type", "change", "function_role", "visible_info_impact",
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
