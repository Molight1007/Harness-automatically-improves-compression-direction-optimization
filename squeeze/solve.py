"""S3 LLM step: turn every discovered problem into a solution, or record a design flaw.

Coverage is enforced programmatically: every U*/I* problem id must appear in either
`solutions` or `design_flaws`; missing ones get one补问, then an auto-recorded flaw.
Flaws with a concrete suggestion get one conversion pass (`flaw2sol`) before acceptance.
Anchors: squeeze-v3-design.md §3.4.
"""

from __future__ import annotations

import json
from pathlib import Path

from squeeze import llm
from squeeze.v3util import VISIBILITY_RULE, as_int, ask_valid, context_for, is_int_like

_SOL_TYPES = {"delete", "rewrite", "merge", "tool_or_flow"}

_SYSTEM = """你在做优化分析。下面列出一个 AI coding agent 的 harness 在前两阶段发现的全部问题索引（只供你避免跨问题冲突参考），
并给出本批需要你处理的问题（U*：已失去意义的功能；I*：低效实现）及相关位置源码摘录（含所在函数/类全文与调用点）。
要求对每一条本批问题都给出处理，一条都不能漏：
1. 能解决：写进 solutions，字段：
   - problem_id：对应的问题编号
   - type：delete | rewrite | merge | tool_or_flow
   - targets：要改的目标数组，每项 {"path":"...","symbol":"...","start":0,"end":0}；如果是新建文件，加 "new":true（symbol 可为空，start/end 为 0）
   - change：具体怎么改（新增文件要说明接口与行为；改流程要说明改哪几行）
   - function_role：你改的这段代码/功能在一次任务里是做什么的、谁依赖它（写清模型是否直接读它的输出）
   - visible_info_impact：为什么这个改动不会减少模型能看到的输入（工具输出、对话历史、文件内容、提示词/工具说明）
   - why_it_works：为什么能解决问题、为什么不破坏功能
   - generalization：为什么这个改动是通用机制、与具体仓库/题目/语言无关
   - risk：风险；revert_if：什么情况下回退
2. 确实无法在仓库内自动修改时：写进 design_flaws，字段：problem_id、where、symptom、root_cause、consequence、evidence（file:line）、suggestion、why_not_auto（缺什么导致不能自动改：外部接口/新数据/并发基建等）。
3. 每条问题只能出现在 solutions 或 design_flaws 之一。只要当前仓库内能通过改代码解决，就必须写进 solutions，不要用 design_flaw 逃避；design_flaw 只留给确实需要仓库外接口/协议、新数据或新基础设施的问题。但如果某个问题唯一能想到的改法是削减模型可见信息（截断/摘要历史、截断工具输出、默认少读文件内容等，见红线），就不许写 solutions，写成 design_flaw 并在 why_not_auto 写明「属于 agent 信息通道的设计约束，不能用削减信息的改动解决」。
硬规则：
- 删除仍被调用的功能时，必须同时把调用点列进 targets 一起改（先替换后删除）。
- 低效实现可用 rewrite（等价简化）、merge（重复留一处）、tool_or_flow（加工具或改流程）。
- 流程级改动（循环提前退出/早停、跳过重复步骤、目标测试子集、避免重复计算或重复转换、去掉无谓重试）属于 rewrite 或 tool_or_flow：targets 指向对应函数/类（start/end 可为真实区间或 0），必须给出具体 change，不得因跨函数或需要看多处代码而写 design_flaw。
- 若新实现会替代已有旧实现：必须原地替换并在 targets 里包含旧实现（删除或合并），禁止在旧实现旁新增一套等价实现并存。
- 泛化：不得针对具体仓库、题号、测试名或语言硬编码/特判（如 django/astropy/sphinx、instance_id、测试 nodeid）；每个 solution 必须填 generalization。
- 加工具：新增 tools/<name>.py，实现 tool_info()（返回含 name/description/input_schema 的 dict）和 tool_function(...)；tools/__init__.py 用 glob 自动发现，不要改注册表。工具必须通用（不出现仓库名、题号、语言特判）、不引入新依赖、可回退。
- 不得改变评分规则，不得删除仍在使用的必要功能。对话历史、工具输出、文件内容、提示词与工具定义属于模型做题所依赖的必要信息，不是冗余。
只输出 JSON：
{"solutions":[{"problem_id":"U1","type":"delete","targets":[{"path":"path.py","symbol":"fn","start":70,"end":98}],"change":"...","function_role":"...","visible_info_impact":"...","why_it_works":"...","generalization":"...","risk":"...","revert_if":"..."}],
 "design_flaws":[{"problem_id":"I7","where":"path.py:120","symptom":"...","root_cause":"...","consequence":"...","evidence":"path.py:120","suggestion":"...","why_not_auto":"..."}]}

""" + VISIBILITY_RULE

_CONVERT_ADDON = """这一批问题上一轮曾被记为 design_flaw，但已经给出可执行的 suggestion。
只要能在当前仓库内通过改代码解决（包括循环控制、早停、目标测试子集、前缀稳定、工具 schema 等流程级改动；不得削减模型可见信息），就必须给出 solutions；不要因为改动跨函数、需要看多处代码或没有运行时数据就退回 design_flaw。
只有确实需要修改仓库外部接口/协议、依赖新数据或新基础设施时才允许保留 design_flaw，并必须填写 why_not_auto（说明缺什么）。"""


def _problems(audit_data: dict, findings: dict) -> list[dict]:
    out: list[dict] = []
    cards = {
        str(f.get("id", "")): {
            "name": f.get("name", ""),
            "purpose": f.get("purpose", ""),
            "responsibility": f.get("responsibility", ""),
            "where": f.get("where", []),
        }
        for f in audit_data.get("functions", [])
    }
    for u in audit_data.get("useless", []):
        out.append({
            "problem_id": u["id"],
            "source": "S1",
            "kind": "useless_function",
            "name": u.get("name", ""),
            "where": u.get("where", ""),
            "former_purpose": u.get("former_purpose", ""),
            "why_obsolete": u.get("why_obsolete", ""),
            "replaced_by": u.get("replaced_by", ""),
            "keep_risk": u.get("keep_risk", ""),
        })
    for it in findings.get("inefficiencies", []):
        out.append({
            "problem_id": it["id"],
            "source": "S2",
            "kind": "inefficiency",
            "function_id": it.get("function_id", ""),
            "function_card": cards.get(str(it.get("function_id", "")), {}),
            "where": it.get("where", ""),
            "kind_detail": it.get("kind", ""),
            "what": it.get("what", ""),
            "why": it.get("why", ""),
            "better": it.get("better", ""),
            "evidence": it.get("evidence", ""),
            "estimated_gain": it.get("estimated_gain", "unknown"),
        })
    return out


def _normalize_solution(s: dict) -> dict:
    targets = []
    for t in s.get("targets") or []:
        if not isinstance(t, dict):
            continue
        raw_path = str(t.get("path") or "").strip().replace("\\", "/")
        while raw_path.startswith("./"):
            raw_path = raw_path[2:]
        new_raw = t.get("new")
        new_flag = new_raw is True or str(new_raw).strip().lower() in ("true", "1", "yes")
        targets.append({
            "path": raw_path,
            "symbol": str(t.get("symbol") or "").strip(),
            "start": as_int(t.get("start"), 0),
            "end": as_int(t.get("end"), 0),
            "new": new_flag,
        })
    return {
        "problem_id": str(s.get("problem_id") or "").strip(),
        "type": str(s.get("type") or "").strip().lower(),
        "targets": targets,
        "change": str(s.get("change") or "").strip(),
        "function_role": str(s.get("function_role") or "").strip(),
        "visible_info_impact": str(s.get("visible_info_impact") or "").strip(),
        "why_it_works": str(s.get("why_it_works") or "").strip(),
        "generalization": str(s.get("generalization") or "").strip(),
        "replaces": str(s.get("replaces") or "").strip(),
        "risk": str(s.get("risk") or "").strip(),
        "revert_if": str(s.get("revert_if") or "").strip(),
    }


def _normalize_flaw(f: dict) -> dict:
    return {
        "problem_id": str(f.get("problem_id") or "").strip(),
        "where": str(f.get("where") or "").strip(),
        "symptom": str(f.get("symptom") or "").strip(),
        "root_cause": str(f.get("root_cause") or "").strip(),
        "consequence": str(f.get("consequence") or "").strip(),
        "evidence": str(f.get("evidence") or "").strip(),
        "suggestion": str(f.get("suggestion") or "").strip(),
        "why_not_auto": str(f.get("why_not_auto") or "").strip(),
    }


def _batch_validate(allowed: set[str], convert_flaws: bool = False):
    def validate(data: dict) -> list[str]:
        errs: list[str] = []
        if not isinstance(data, dict):
            return ["顶层不是 JSON 对象"]
        sols = data.get("solutions")
        flaws = data.get("design_flaws")
        if not isinstance(sols, list):
            errs.append("solutions 必须是数组")
            sols = []
        if not isinstance(flaws, list):
            errs.append("design_flaws 必须是数组")
            flaws = []
        seen: set[str] = set()
        for i, s in enumerate(sols):
            if not isinstance(s, dict):
                errs.append(f"solutions[{i}] 不是对象")
                continue
            pid = str(s.get("problem_id") or "").strip()
            if pid not in allowed:
                errs.append(f"solutions[{i}].problem_id 不在本批问题中: {pid}")
            if pid in seen:
                errs.append(f"问题重复处理: {pid}")
            seen.add(pid)
            if str(s.get("type") or "").strip().lower() not in _SOL_TYPES:
                errs.append(f"solutions[{i}].type 必须是 {'|'.join(sorted(_SOL_TYPES))}")
            targets = s.get("targets")
            if not isinstance(targets, list) or not targets:
                errs.append(f"solutions[{i}] 缺 targets 数组")
            else:
                for j, t in enumerate(targets):
                    if not isinstance(t, dict) or not str(t.get("path") or "").strip():
                        errs.append(f"solutions[{i}].targets[{j}] 缺 path")
                        continue
                    for key in ("start", "end"):
                        if key in t and not is_int_like(t.get(key)):
                            errs.append(f"solutions[{i}].targets[{j}].{key} 必须是整数")
            for key in ("change", "function_role", "visible_info_impact", "why_it_works", "generalization"):
                if not str(s.get(key) or "").strip():
                    errs.append(f"solutions[{i}] 缺 {key}")
        for i, f in enumerate(flaws):
            if not isinstance(f, dict):
                errs.append(f"design_flaws[{i}] 不是对象")
                continue
            pid = str(f.get("problem_id") or "").strip()
            if pid not in allowed:
                errs.append(f"design_flaws[{i}].problem_id 不在本批问题中: {pid}")
            if pid in seen:
                errs.append(f"问题重复处理: {pid}")
            seen.add(pid)
            required = ("where", "symptom", "root_cause", "consequence", "suggestion")
            if convert_flaws:
                required = required + ("why_not_auto",)
            for key in required:
                if not str(f.get(key) or "").strip():
                    errs.append(f"design_flaws[{i}] 缺 {key}")
        return errs

    return validate


def _ask_batch(
    client, problems, sources, raw_dir, tag, hints="", missing_only=False, all_brief="",
    convert_flaws: bool = False,
) -> tuple[list, list]:
    allowed = {p["problem_id"] for p in problems}
    snippets = []
    for p in problems:
        where = p.get("where", "")
        sn = context_for(sources, where, radius=60)
        snippets.append(f"【问题 {p['problem_id']}】\n" + json.dumps(p, ensure_ascii=False, indent=1) + ("\n" + sn if sn else ""))
    prefix = ""
    if convert_flaws:
        prefix = (
            "这一批问题上一轮被记为 design_flaw，但已给出可执行建议。请优先把它们转为 solutions；"
            "确实无法自动改时才保留 design_flaw 并填 why_not_auto。\n\n"
        )
    elif missing_only:
        prefix = "补漏：下面这些问题上一轮没有给出处理，请只处理这些遗漏问题。\n\n"
    user = (
        prefix
        + ("全部问题索引（只供避免冲突，不要处理非本批问题）：\n" + all_brief + "\n\n" if all_brief else "")
        + "本批待处理问题清单：\n"
        + "\n\n".join(snippets)
        + (f"\n\n附加线索（可选）：{hints}" if hints else "")
    )
    system = _SYSTEM + ("\n\n" + _CONVERT_ADDON if convert_flaws else "")
    data = ask_valid(
        client, system, user, tag=tag, raw_dir=raw_dir, stage="s3",
        validate=_batch_validate(allowed, convert_flaws=convert_flaws), max_tokens=12000,
    )
    return list(data.get("solutions", [])), list(data.get("design_flaws", []))


def build(
    client: llm.Client,
    audit_data: dict,
    findings: dict,
    sources: dict[str, str],
    raw_dir: Path,
    hints: str = "",
    batch_size: int = 5,
) -> dict:
    """Run S3 batches until every problem has a solution or a recorded design flaw."""
    problems = _problems(audit_data, findings)
    if not problems:
        return {"solutions": [], "design_flaws": []}
    all_brief = "\n".join(
        f"- {p['problem_id']} | {p.get('where', '')} | "
        + str(p.get("what") or p.get("name") or "")[:120]
        for p in problems
    )

    solutions: dict[str, dict] = {}
    flaws: dict[str, dict] = {}

    for bi in range(0, len(problems), batch_size):
        batch = problems[bi : bi + batch_size]
        sols, fls = _ask_batch(
            client, batch, sources, raw_dir, tag=f"b{bi // batch_size + 1}",
            hints=hints, all_brief=all_brief,
        )
        for s in sols:
            item = _normalize_solution(s)
            solutions.setdefault(item["problem_id"], item)
        for f in fls:
            item = _normalize_flaw(f)
            flaws.setdefault(item["problem_id"], item)

    missing = [p for p in problems if p["problem_id"] not in solutions and p["problem_id"] not in flaws]
    if missing:
        sols, fls = _ask_batch(
            client, missing, sources, raw_dir, tag="missing", hints=hints, missing_only=True,
            all_brief=all_brief,
        )
        for s in sols:
            if s.get("problem_id") in {p["problem_id"] for p in missing}:
                item = _normalize_solution(s)
                solutions.setdefault(item["problem_id"], item)
        for f in fls:
            if f.get("problem_id") in {p["problem_id"] for p in missing}:
                item = _normalize_flaw(f)
                flaws.setdefault(item["problem_id"], item)

    still = [p for p in problems if p["problem_id"] not in solutions and p["problem_id"] not in flaws]
    for p in still:
        flaws[p["problem_id"]] = {
            "problem_id": p["problem_id"],
            "where": p.get("where", ""),
            "symptom": "S3 未给出该问题的方案",
            "root_cause": "模型漏答（补问后仍缺失），程序补记",
            "consequence": "该问题没有被处理，仍然留在 harness 中",
            "evidence": p.get("evidence", p.get("where", "")),
            "suggestion": "检查该问题是否描述准确，补充人工分析",
            "auto": True,
        }

    by_id = {p["problem_id"]: p for p in problems}
    convertible = [
        by_id[pid] for pid, f in flaws.items()
        if pid in by_id and str(f.get("suggestion") or "").strip()
    ]
    if convertible:
        sols, fls = _ask_batch(
            client, convertible, sources, raw_dir, tag="flaw2sol", hints=hints,
            all_brief=all_brief, convert_flaws=True,
        )
        for s in sols:
            pid = str(s.get("problem_id") or "").strip()
            if pid in by_id:
                item = _normalize_solution(s)
                solutions[pid] = item
                flaws.pop(pid, None)
        for f in fls:
            pid = str(f.get("problem_id") or "").strip()
            if pid in by_id and pid not in solutions:
                flaws[pid] = _normalize_flaw(f)

    order = {p["problem_id"]: i for i, p in enumerate(problems)}
    return {
        "solutions": sorted(solutions.values(), key=lambda s: order.get(s["problem_id"], 10**6)),
        "design_flaws": sorted(flaws.values(), key=lambda f: order.get(f["problem_id"], 10**6)),
    }


def solutions_markdown(data: dict) -> str:
    lines = ["# S3 优化方案", ""]
    if not data.get("solutions"):
        lines.append("（没有可自动应用的方案）")
    for s in data.get("solutions", []):
        lines.append(f"## {s.get('problem_id', '')} [{s.get('type', '')}]")
        lines.append(f"- 改动：{s.get('change', '')}")
        if s.get("function_role"):
            lines.append(f"- 功能与依赖：{s['function_role']}")
        if s.get("visible_info_impact"):
            lines.append(f"- 可见信息影响：{s['visible_info_impact']}")
        lines.append(f"- 为什么有效：{s.get('why_it_works', '')}")
        if s.get("generalization"):
            lines.append(f"- 泛化说明：{s['generalization']}")
        if s.get("replaces"):
            lines.append(f"- 取代：{s['replaces']}")
        tg = []
        for t in s.get("targets", []):
            flag = " (新文件)" if t.get("new") else f" {t.get('symbol', '')}:{t.get('start', 0)}-{t.get('end', 0)}"
            tg.append(f"{t.get('path', '')}{flag}")
        lines.append("- 目标：" + "；".join(tg))
        if s.get("risk"):
            lines.append(f"- 风险：{s['risk']}")
        if s.get("revert_if"):
            lines.append(f"- 回退条件：{s['revert_if']}")
        lines.append("")
    if data.get("design_flaws"):
        lines.append("## 无方案 / 设计失误")
        for f in data["design_flaws"]:
            lines.append(f"- {f['problem_id']} @ `{f.get('where', '')}`：{f.get('symptom', '')}")
    return "\n".join(lines) + "\n"


def flaws_markdown(flaws: list[dict]) -> str:
    lines = [
        "# 设计失误反馈报告",
        "",
        f"共 {len(flaws)} 条无法自动解决的问题。每条包含：问题、位置、根因、后果、证据、给开发者的建议。",
        "",
    ]
    for i, f in enumerate(flaws, 1):
        lines.append(f"## {i}. {f.get('problem_id', '')}：{f.get('symptom', '')}")
        lines.append(f"- 位置：{f.get('where', '')}")
        lines.append(f"- 根因：{f.get('root_cause', '')}")
        lines.append(f"- 后果：{f.get('consequence', '')}")
        lines.append(f"- 证据：{f.get('evidence', '') or '-'}")
        lines.append(f"- 给开发者的建议：{f.get('suggestion', '')}")
        lines.append("")
    return "\n".join(lines) + "\n"
