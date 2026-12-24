"""S2 LLM step: per active function + one workflow pass, verify contract and find waste.

Per function: describe the logic, verify the contract, list model calls and input sizes,
and report waste/duplicate/costly execution (with caller snippets). After all functions,
one cross-function pass walks the S0 workflow and reports inter-step waste. Oversized files
are split on line boundaries. Every function card gets an impl_score (S1-flagged cards also get a card-level disposition:
delete = whole card dead, rewrite = card keeps used parts); uncovered cards are recorded, not
dropped silently. Findings over the cap are grouped by root cause and the program keeps
representatives ranked by severity/gain (not model order); unkept findings are reported, not
lost. Anchors: squeeze-v3-design.md §3.3.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

from squeeze import graph as depgraph
from squeeze import llm, prep
from squeeze.v3util import REVIEW_METHOD, StageError, ask_valid, callsite_context, file_of, first_loc, loc_list, num_lines, parse_loc, text_list

_SYSTEM = """你在检查一个 Python 项目的某个功能：先给这个功能的实现质量分，再检查实现里有没有不改变结果的执行，或重复、代价过高的执行。输入包含功能卡、文件规模清单（程序统计的字符数）、该功能相关的源码与调用点摘录。
输出两部分：
1. implementations（本功能至少一条，function_id 填本功能 id）
   - logic：从入口到出口按执行顺序讲清代码逻辑。
   - contract_check：逐项核对功能卡的职责——代码是否真的做到了、结果是否真的被使用；有缺口写明位置与事实（如声称做了却没做、结果被丢弃、条件永不成立、异常被吞掉）。
   - impl_score：本功能实现质量分，0–10 的整数（越高越好）：
       9–10 职责完全兑现，没有可省的重复或无效工作；
       6–8 有轻微冗余或小缺口，不影响主要结果；
       3–5 有明确的空耗、重复或代价过高，或部分职责未兑现；
       0–2 核心职责未兑现（恒真、结果丢弃、关键路径走不通）或大面积空耗。
   - score_basis：2–4 句给分依据，必须带源码位置（path:行）。
   - llm_calls：每次调用模型的位置与用途，每项 {where, when, what, input}（input 为此次发送的文本来源）；没有就空数组。
   - prompt_notes：源码里 prompts/ 下文本的用途、规模与重复情况。
   - tool_notes：tools/ 下模块对外暴露的接口定义规模与用途。
   - 功能卡带 s1_verdict（S1 已判为 superseded / unwired / low_value）时必须再给：
       disposition：对整张功能卡的处置——delete（整卡无独立作用、已被取代、未接线且无复用价值，应整体删除）或 rewrite（卡片仍有部分在用或有复用价值，整卡保留并清理/改写；卡内 S1 指出的无用子函数由后续按条目单独处理，不在本字段范围）；
       disposition_basis：1–2 句理由并带位置；拿不准时选 delete。
2. inefficiencies（空耗与浪费；没有就空数组）
   只收这四类，且必须在给定源码里有位置：
   - waste：执行了但不改变结果——产出不影响最终结果或状态。
   - noop：判定恒真/永远通过、返回值或产出无人使用、执行对最终结果没有任何影响（可整段删除或简化）。
   - duplicate：同一工作重复执行且结果相同（同一数据重复读取/构建/发送，可合并的多次相同调用）。
   - costly：代价明显偏高而收益很小——例如构造或发送远超需要的大段输入随后丢弃或截断、循环内重复整段计算、为简单信息反复做完整转换。
   每项：kind（waste|noop|duplicate|costly）、severity（high|medium|low，按对耗时/成本/正确性的影响）、where（path:行）、what（执行了什么）、why（为什么说它不改变结果或浪费在哪）、better（怎么改且对外行为不变）、gain（每次运行大约省多少调用/token/时间，估不出写 unknown）。
   每条都要能落到给定源码；仅靠减少对外返回信息、跳过必要步骤或改变判定才能解决的问题不要报告。
只输出 JSON：
{"implementations":[{"function_id":"F1","logic":"...","contract_check":"...","impl_score":7,"score_basis":"...","llm_calls":[{"where":"path:12","when":"...","what":"...","input":"..."}],"prompt_notes":"...","tool_notes":"..."}],
 "inefficiencies":[{"kind":"waste","severity":"medium","where":"path:120","what":"...","why":"...","better":"...","gain":"unknown"}]}
""" + "\n" + REVIEW_METHOD

_WORKFLOW_SYSTEM = """你在检查一个 Python 项目一次完整运行的工作流：下面给出执行步骤（按顺序）、每一步涉及的功能与代码位置、各功能的职责与实现摘要，以及已经单独报告过的问题。
请沿着步骤之间的数据流核对，重点找跨函数的浪费，不重复已报告的问题：
- 上游产出被下游截断、丢弃或重复构造；
- 同一信息在多个步骤重复读取、计算或多次发送；
- 循环、重试或回退里重复执行相同操作；
- 为大段内容做低收益的转换或多次复制。
只报告能在给定源码定位、且改动后不减少对外可见信息、不改变计算与判定结果的问题；没有就空数组。
每条：kind（waste|noop|duplicate|costly）、where（path:行）、what、why、better、gain（估不出写 unknown）、functions（相关功能 id）。
只输出 JSON：
{"workflow_inefficiencies":[{"kind":"duplicate","where":"path:120","what":"...","why":"...","better":"...","gain":"unknown","functions":["F1","F2"]}]}"""

_KINDS = {"waste", "noop", "duplicate", "costly"}
_KIND_ALIASES = {
    "waste": "waste", "空耗": "waste", "无用": "waste",
    "noop": "noop", "always_true": "noop", "unused_result": "noop", "outcome_independent": "noop",
    "verdict_ignored": "noop", "恒真": "noop", "无人使用": "noop", "无关": "noop",
    "duplicate": "duplicate", "重复": "duplicate",
    "costly": "costly", "高成本": "costly", "低效": "costly",
}


def _span_owner(where: str, spans: dict[str, list[tuple[int, int, str]]]) -> str:
    """S1 useless id whose line span fully covers `where` in the same file, or empty."""
    path, a, b = parse_loc(where)
    if not path or a <= 0:
        return ""
    for s, e, uid in spans.get(path, []):
        if a >= s and b <= e:
            return uid
    return ""


def _norm_kind(value) -> str:
    s = str(value or "").strip().lower()
    if s in _KIND_ALIASES:
        return _KIND_ALIASES[s]
    for key, val in _KIND_ALIASES.items():
        if key in s:
            return val
    return "waste"


_SEVERITIES = {"high", "medium", "low"}
_SEVERITY_ALIASES = {
    "high": "high", "高": "high", "严重": "high",
    "medium": "medium", "mid": "medium", "中": "medium", "一般": "medium",
    "low": "low", "低": "low", "轻微": "low",
}
_DISPOSITIONS = {"delete", "rewrite"}


def _norm_severity(value, default: str = "") -> str:
    s = str(value or "").strip().lower()
    if s in _SEVERITY_ALIASES:
        return _SEVERITY_ALIASES[s]
    for key, val in _SEVERITY_ALIASES.items():
        if key in s:
            return val
    return default


def _norm_disposition(value) -> str:
    s = str(value or "").strip().lower()
    if s in _DISPOSITIONS:
        return s
    if s in ("删除", "删"):
        return "delete"
    if s in ("改写", "重写", "修改"):
        return "rewrite"
    return ""


def _score_ok(value) -> bool:
    if isinstance(value, bool):
        return False
    try:
        return float(value).is_integer() and 0 <= int(float(value)) <= 10
    except (TypeError, ValueError):
        return False


def _validate(data: dict, flagged: set[str] | None = None) -> list[str]:
    """Check S2 reply: every implementation carries an integer impl_score + score_basis; every
    inefficiency carries a severity; flagged (S1-useless) cards must give a disposition."""
    errs: list[str] = []
    if not isinstance(data, dict):
        return ["顶层不是 JSON 对象"]
    flag = {str(x) for x in (flagged or set())}
    imps = data.get("implementations")
    if not isinstance(imps, list):
        errs.append("implementations 必须是数组")
    else:
        for i, item in enumerate(imps):
            if not isinstance(item, dict):
                errs.append(f"implementations[{i}] 不是对象")
                continue
            if not str(item.get("logic") or "").strip():
                errs.append(f"implementations[{i}] 缺 logic")
            if not str(item.get("contract_check") or "").strip():
                errs.append(f"implementations[{i}] 缺 contract_check")
            if not _score_ok(item.get("impl_score")):
                errs.append(f"implementations[{i}].impl_score 必须是 0 到 10 的整数")
            if not str(item.get("score_basis") or "").strip():
                errs.append(f"implementations[{i}] 缺 score_basis")
            if not isinstance(item.get("llm_calls", []), list):
                errs.append(f"implementations[{i}].llm_calls 必须是数组")
            need_disp = bool(flag)
            if need_disp:
                if _norm_disposition(item.get("disposition")) not in _DISPOSITIONS:
                    errs.append(f"implementations[{i}].disposition 必须是 delete 或 rewrite（S1 已判无用）")
                if not str(item.get("disposition_basis") or "").strip():
                    errs.append(f"implementations[{i}] 缺 disposition_basis")
    ineffs = data.get("inefficiencies")
    if not isinstance(ineffs, list):
        errs.append("inefficiencies 必须是数组")
    else:
        for i, it in enumerate(ineffs):
            if not isinstance(it, dict):
                errs.append(f"inefficiencies[{i}] 不是对象")
                continue
            for key in ("where", "what", "why", "better"):
                if not str(it.get(key) or "").strip():
                    errs.append(f"inefficiencies[{i}] 缺 {key}")
            if _norm_severity(it.get("severity")) not in _SEVERITIES:
                errs.append(f"inefficiencies[{i}].severity 必须是 high|medium|low")
    return errs


def _validate_workflow(data: dict, sources: dict[str, str]) -> list[str]:
    errs: list[str] = []
    if not isinstance(data, dict):
        return ["顶层不是 JSON 对象"]
    items = data.get("workflow_inefficiencies")
    if not isinstance(items, list):
        return ["workflow_inefficiencies 必须是数组"]
    for i, it in enumerate(items):
        if not isinstance(it, dict):
            errs.append(f"workflow_inefficiencies[{i}] 不是对象")
            continue
        for key in ("where", "what", "why", "better"):
            if not str(it.get(key) or "").strip():
                errs.append(f"workflow_inefficiencies[{i}] 缺 {key}")
        for w in loc_list(it.get("where")):
            p, _, _ = parse_loc(w)
            if p and p not in sources:
                errs.append(f"workflow_inefficiencies[{i}].where 指向不存在的文件: {w}")
    return errs


_CONSOLIDATE_SYSTEM = """下面是检查同一个项目各功能后得到的全部问题（编号 I*，共 __N__ 条）。请按「同一根因」把它们归并成若干组：
- 同一类问题被不同功能重复报出时，必须并入同一组，只保留描述最清楚、影响最大的一条作为代表。
- 每组给：pattern（一句话概括这类问题）、ids（属于该组的全部编号，必须覆盖全部输入编号，每个编号只出现一次）、keep_ids（组内代表，通常 1 条；影响特别大的组可给 2 条，第一项首选）。
- 组内只放同一根因；组数尽量不超过 __MAX__（超过时程序按严重度与收益保留前 __MAX__ 组，不按模型排序）。不要丢掉任何编号。
只输出 JSON：{"groups":[{"pattern":"...","ids":["I1","I5"],"keep_ids":["I5"]}],"drop_note":"一句话说明分组口径"}"""

_SEVERITY_RANK = {"high": 3, "medium": 2, "low": 1}
_GAIN_UNKNOWN = {"", "unknown", "未知", "无", "n/a", "-"}


def _finding_priority(findings: list[dict] | None) -> dict[str, tuple]:
    """id -> (severity rank, gain-known flag, -input index) for program-side retention priority."""
    prio: dict[str, tuple] = {}
    for i, it in enumerate(findings or []):
        if not isinstance(it, dict) or not it.get("id"):
            continue
        sev = _SEVERITY_RANK.get(str(it.get("severity") or "").lower(), 2)
        gain_known = 0 if str(it.get("gain") or "").strip().lower() in _GAIN_UNKNOWN else 1
        prio[str(it["id"])] = (sev, gain_known, -i)
    return prio


def select_groups(
    groups: list[dict], allowed: set[str], max_keep: int, findings: list[dict] | None = None
) -> tuple[list[str], list[str]]:
    """Pick kept ids from model-assigned groups, up to max_keep.

    With findings: each group's representative is its highest (severity, gain-known) member and
    groups get budget in that priority order, not model order. Without findings: model keep_ids
    first and group order (legacy).
    """
    prio = _finding_priority(findings)
    clean: list[tuple[list[str], list[str], tuple]] = []
    for g in groups:
        if not isinstance(g, dict):
            continue
        ids = [str(x) for x in (g.get("ids") or []) if str(x) in allowed]
        if not ids:
            continue
        reps = [str(x) for x in (g.get("keep_ids") or []) if str(x) in ids]
        if not reps:
            reps = ids[:1]
        if prio:
            best = max(ids, key=lambda x: prio.get(x, (0, 0, 0)))
            reps = [best] + [x for x in reps if x != best]
            gprio = prio.get(best, (0, 0, 0))
        else:
            gprio = (0, 0, 0)
        clean.append((ids, reps, gprio))
    order = sorted(range(len(clean)), key=lambda i: clean[i][2], reverse=True)
    keep: list[str] = []
    seen: set[str] = set()
    notes: list[str] = []
    for i in order:
        if len(keep) >= max_keep:
            break
        x = clean[i][1][0]
        if x not in seen:
            keep.append(x)
            seen.add(x)
    for i in order:
        for x in clean[i][1][1:]:
            if len(keep) >= max_keep:
                break
            if x not in seen:
                keep.append(x)
                seen.add(x)
    left = sum(1 for ids, _reps, _g in clean if not any(x in seen for x in ids))
    if left:
        how = "按严重度/收益优先" if prio else ""
        notes.append(f"分组数 {len(clean)} 超过上限 {max_keep}，{how}保留代表，{left} 组未留代表")
    return keep, notes


def consolidate(
    client: llm.Client, findings: list[dict], raw_dir: Path, max_keep: int = 20
) -> tuple[list[str], str]:
    """Group findings by pattern via the model; program keeps per-group reps ranked by severity."""
    compact = [
        {k: it.get(k) for k in (
            "id", "function_id", "kind", "severity", "where", "what", "why", "better", "gain",
        )}
        for it in findings
    ]
    allowed = {it["id"] for it in findings}
    system = _CONSOLIDATE_SYSTEM.replace("__MAX__", str(max_keep)).replace("__N__", str(len(findings)))
    user = (
        "全部问题（JSON）：\n" + json.dumps(compact, ensure_ascii=False, indent=1)
        + f"\n\n请把全部 {len(findings)} 条按同一根因归并（组数尽量不超过 {max_keep}），并覆盖所有编号。"
    )

    def validate(data: dict) -> list[str]:
        errs: list[str] = []
        if not isinstance(data, dict):
            return ["顶层不是 JSON 对象"]
        groups = data.get("groups")
        if not isinstance(groups, list) or not groups:
            return ["groups 必须是非空数组"]
        seen: set[str] = set()
        for i, g in enumerate(groups):
            if not isinstance(g, dict):
                errs.append(f"groups[{i}] 不是对象")
                continue
            ids = g.get("ids")
            id_set: set[str] = set()
            if not isinstance(ids, list) or not ids:
                errs.append(f"groups[{i}].ids 必须是非空数组")
            else:
                for x in ids:
                    sx = str(x)
                    id_set.add(sx)
                    if sx not in allowed:
                        errs.append(f"groups[{i}].ids 含不存在的编号: {sx}")
                    elif sx in seen:
                        errs.append(f"编号被重复归组: {sx}")
                    else:
                        seen.add(sx)
            reps = g.get("keep_ids")
            if not isinstance(reps, list) or not reps:
                errs.append(f"groups[{i}].keep_ids 必须是非空数组")
            elif any(str(x) not in id_set for x in reps):
                errs.append(f"groups[{i}].keep_ids 必须来自本组 ids")
        missing = sorted(allowed - seen)
        if missing:
            errs.append(f"以下编号没有归组（必须覆盖全部编号）: {', '.join(missing[:10])}")
        return errs

    data = ask_valid(
        client, system, user, tag="consolidate", raw_dir=raw_dir, stage="s2",
        validate=validate, max_tokens=12000,
    )
    keep, notes = select_groups(data.get("groups", []), allowed, max_keep, findings=findings)
    note = str(data.get("drop_note") or "").strip()
    if notes:
        note = (note + "；" if note else "") + "；".join(notes)
    return keep, note


def _part_chars(part: dict, sources: dict[str, str]) -> int:
    lines = sources[part["path"]].splitlines()
    return sum(len(x) + 1 for x in lines[part["start"] - 1 : part["end"]])


def _split_blocks(files: set[str], sources: dict[str, str], max_chars: int) -> list[dict]:
    blocks: list[dict] = []
    for path in sorted(files):
        if path in sources:
            blocks.extend(prep._split_file_parts(path, sources[path], max_chars))
    return blocks


def _pack_blocks(blocks: list[dict], sources: dict[str, str], max_chars: int) -> list[list[dict]]:
    groups: list[list[dict]] = []
    cur: list[dict] = []
    cur_chars = 0
    for b in blocks:
        c = _part_chars(b, sources)
        if cur and cur_chars + c > max_chars:
            groups.append(cur)
            cur, cur_chars = [], 0
        cur.append(b)
        cur_chars += c
    if cur:
        groups.append(cur)
    return groups or [[]]


def _render_blocks(blocks: list[dict], sources: dict[str, str]) -> str:
    out: list[str] = []
    for b in blocks:
        lines = sources[b["path"]].splitlines()
        seg = "\n".join(lines[b["start"] - 1 : b["end"]])
        out.append(
            f"===== {b['path']} (lines {b['start']}-{b['end']}) =====\n"
            + num_lines(seg, b["start"])
        )
    return "\n\n".join(out)


def _tool_info_chars(text: str) -> int:
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return 0
    lines = text.splitlines()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "tool_info":
            return len("\n".join(lines[node.lineno - 1 : node.end_lineno]))
    return 0


def _support_manifest(sources: dict[str, str]) -> str:
    rows = {"prompts": [], "tools": []}
    for p in sorted(sources):
        if p.endswith("__init__.py"):
            continue
        if p.startswith("prompts/") and p.endswith(".py"):
            text = sources[p]
            first = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
            rows["prompts"].append({"path": p, "chars": len(text), "first_line": first[:120]})
        elif p.startswith("tools/") and p.endswith(".py"):
            text = sources[p]
            rows["tools"].append({
                "path": p, "chars": len(text), "tool_info_chars": _tool_info_chars(text),
            })
    return (
        "【文件规模清单（程序统计：prompts/ 与 tools/ 下各文件的实际字符数）】\n"
        + json.dumps(rows, ensure_ascii=False, indent=1)
    )


def _support_files(
    base_files: set[str], sources: dict[str, str], graph: depgraph.Graph, code_blob: str
) -> set[str]:
    out: set[str] = set()
    for p in base_files:
        for target in graph.forward.get(p, ()):
            if not (target.startswith("prompts/") or target.startswith("tools/")):
                continue
            if target.endswith("__init__.py") or target not in sources:
                continue
            stem = Path(target).stem
            if len(sources[target]) <= 8000 or stem in code_blob:
                out.add(target)
    for p in sources:
        if p.endswith("__init__.py"):
            continue
        if not (p.startswith("prompts/") or p.startswith("tools/")):
            continue
        stem = Path(p).stem
        if stem and stem in code_blob:
            out.add(p)
    return {p for p in out if p not in base_files}


def _ask_function(
    client: llm.Client,
    fid: str,
    card: dict,
    manifest: str,
    blocks: list[dict],
    sources: dict[str, str],
    raw_dir: Path,
    tag: str,
    extra: str = "",
    call_ctx: str = "",
    flagged: bool = False,
):
    user = (
        "功能卡（JSON）：\n"
        + json.dumps(card, ensure_ascii=False, indent=1)
        + "\n\n"
        + manifest
        + "\n\n该功能涉及的源码"
        + ("\n\n" + _render_blocks(blocks, sources) if blocks else "")
        + extra
    )
    if call_ctx:
        user += "\n\n【调用点上下文（调用本功能的位置）】\n" + call_ctx
    flag_set = {fid} if flagged else set()
    return ask_valid(
        client, _SYSTEM, user, tag=tag, raw_dir=raw_dir, stage="s2",
        validate=lambda d: _validate(d, flag_set), max_tokens=12000,
    )


def _card_spans(fn: dict) -> list[tuple[str, int, int]]:
    locs = loc_list(fn.get("where"))
    for cb in fn.get("code_blocks") or []:
        if isinstance(cb, dict):
            locs.extend(loc_list(cb.get("where")))
    spans: list[tuple[str, int, int]] = []
    for loc in locs:
        p, a, b = parse_loc(loc)
        if p and a > 0:
            spans.append((p, a, max(a, b)))
    return spans


def _overlap_hit(fn: dict, items: list[dict]) -> dict | None:
    """First S1 entry whose location overlaps the card's own spans (useless / low_value)."""
    spans = _card_spans(fn)
    for u in items or []:
        if not isinstance(u, dict):
            continue
        p, a, b = parse_loc(u.get("where"))
        if not p or a <= 0:
            continue
        if any(sp == p and a <= e and b >= s for sp, s, e in spans):
            return u
    return None


def workflow_review(
    client: llm.Client,
    workflow: list[dict],
    audit_data: dict,
    implementations: list[dict],
    existing: list[dict],
    sources: dict[str, str],
    raw_dir: Path,
    max_chars: int = 26000,
) -> list[dict]:
    """One cross-function pass over the S0 workflow: trace data between steps and report waste."""
    steps = [
        {k: s.get(k) for k in ("step", "when", "what", "where", "functions")}
        for s in workflow
    ]
    cards = [
        {"id": f.get("id"), "name": f.get("name"), "contract": f.get("contract"), "where": f.get("where", [])}
        for f in audit_data.get("functions", [])
        if f.get("status") == "active"
    ]
    briefs = [
        {
            "function_id": it.get("function_id"),
            "logic": str(it.get("logic") or "")[:500],
            "contract_check": str(it.get("contract_check") or "")[:200],
            "llm_calls": (it.get("llm_calls") or [])[:4],
        }
        for it in implementations
    ]
    reported = [
        {"where": it.get("where"), "what": str(it.get("what") or "")[:120]} for it in existing[:60]
    ]
    payload = json.dumps(
        {"workflow": steps, "functions": cards, "implementations": briefs, "reported": reported},
        ensure_ascii=False, indent=1,
    )
    if len(payload) > max_chars:
        payload = payload[:max_chars] + "\n...（上下文过长，已截断）"
    data = ask_valid(
        client, _WORKFLOW_SYSTEM,
        "项目一次完整运行的工作流与实现摘要（JSON）：\n" + payload
        + "\n\n请找出跨步骤、跨功能的浪费，输出 JSON。",
        tag="workflow", raw_dir=raw_dir, stage="s2",
        validate=lambda d: _validate_workflow(d, sources), max_tokens=10000,
    )
    out: list[dict] = []
    for it in data.get("workflow_inefficiencies", []):
        if not isinstance(it, dict):
            continue
        fids = text_list(it.get("functions"))
        out.append({
            "kind": _norm_kind(it.get("kind")),
            "function_id": ",".join(fids) or "workflow",
            "severity": _norm_severity(it.get("severity"), "medium"),
            "where": first_loc(it.get("where")),
            "what": str(it.get("what") or "").strip(),
            "why": str(it.get("why") or "").strip(),
            "better": str(it.get("better") or "").strip(),
            "gain": str(it.get("gain") or "unknown").strip(),
            "source": "workflow",
        })
    return out


def build(
    client: llm.Client,
    audit_data: dict,
    sources: dict[str, str],
    raw_dir: Path,
    max_chars: int = 40000,
    max_findings: int = 20,
    harness_map: dict | None = None,
) -> dict:
    """Score every function card's implementation (impl_score + disposition for S1-useless
    cards) and report I1..Im inefficiencies; uncovered cards are recorded, not dropped silently.
    """
    functions = [f for f in audit_data.get("functions", []) if isinstance(f, dict)]
    useless_list = [u for u in (audit_data.get("useless") or []) if isinstance(u, dict)]
    low_list = [u for u in (audit_data.get("low_value") or []) if isinstance(u, dict)]
    uncovered_functions: list[str] = list(audit_data.get("uncovered_functions", []))
    uncovered_files: set[str] = set(audit_data.get("uncovered_files", []))
    graph = depgraph.build(sources)
    manifest = _support_manifest(sources)
    implementations: list[dict] = []
    function_scores: dict[str, dict] = {}
    ineffs: list[dict] = []

    def add_reply(data: dict, fid: str, seen: set[str], s1_verdict: str) -> None:
        got = False
        for item in data.get("implementations", []):
            item = dict(item)
            item["function_id"] = fid
            item.setdefault("prompt_notes", "")
            item.setdefault("tool_notes", "")
            item.setdefault("llm_calls", [])
            score = int(float(item.get("impl_score")))
            item["impl_score"] = score
            item["score_basis"] = str(item.get("score_basis") or "").strip()
            disp = _norm_disposition(item.get("disposition"))
            item["disposition"] = disp
            item["disposition_basis"] = str(item.get("disposition_basis") or "").strip()
            item["s1_verdict"] = s1_verdict
            implementations.append(item)
            got = True
            prev = function_scores.get(fid)
            parts = int((prev or {}).get("parts", 0)) + 1
            if prev is None or score < int(prev["impl_score"]):
                function_scores[fid] = {
                    "impl_score": score, "score_basis": item["score_basis"],
                    "disposition": disp, "disposition_basis": item["disposition_basis"],
                    "s1_verdict": s1_verdict, "parts": parts,
                }
            else:
                prev["parts"] = parts
        if got:
            seen.add(fid)
        for it in data.get("inefficiencies", []):
            item = {k: it.get(k) for k in ("kind", "where", "what", "why", "better", "gain")}
            item["function_id"] = fid
            item["kind"] = _norm_kind(item.get("kind"))
            item["severity"] = _norm_severity(it.get("severity"), "medium")
            item["what"] = str(item.get("what") or "").strip()
            item["why"] = str(item.get("why") or "").strip()
            item["better"] = str(item.get("better") or "").strip()
            item["where"] = first_loc(item.get("where"))
            item["gain"] = str(item.get("gain") or "unknown").strip()
            ineffs.append(item)

    for fn in functions:
        fid = fn["id"]
        hit = _overlap_hit(fn, useless_list)
        s1_verdict = ""
        if hit is not None:
            s1_verdict = str(hit.get("verdict") or "unwired")
        else:
            lv = _overlap_hit(fn, low_list)
            if lv is not None or fn.get("low_value"):
                s1_verdict = "low_value"
        files: set[str] = set()
        for w in loc_list(fn.get("where")):
            files.add(file_of(w))
        for cb in fn.get("code_blocks", []):
            if isinstance(cb, dict):
                files.add(file_of(first_loc(cb.get("where"))))
        files = {p for p in files if p in sources}
        if not files:
            uncovered_functions.append(fid)
            continue
        code_blob = "\n".join(sources[p] for p in sorted(files))
        support = _support_files(files, sources, graph, code_blob)
        all_files = files | support
        blocks = _split_blocks(all_files, sources, max_chars)
        groups = _pack_blocks(blocks, sources, max_chars)
        card = {
            "id": fid, "name": fn.get("name", ""), "purpose": fn.get("purpose", ""),
            "contract": fn.get("contract", ""), "call_path": fn.get("call_path", ""),
            "where": loc_list(fn.get("where")),
        }
        if s1_verdict:
            card["s1_verdict"] = s1_verdict
            if hit is not None:
                card["s1_evidence"] = str(hit.get("evidence") or "")
                card["s1_replaced_by"] = str(hit.get("replaced_by") or "")
        locs = loc_list(fn.get("where"))
        locs += [
            w for cb in (fn.get("code_blocks") or [])
            if isinstance(cb, dict) for w in loc_list(cb.get("where"))
        ]
        call_ctx = callsite_context(sources, locs, max_chars=3500, max_sites=4)
        seen: set[str] = set()
        flagged = bool(s1_verdict)
        try:
            for pi, group in enumerate(groups, 1):
                data = _ask_function(
                    client, fid, card, manifest, group, sources, raw_dir,
                    tag=f"{fid}-p{pi}",
                    extra=f"（第 {pi}/{len(groups)} 部分）" if len(groups) > 1 else "",
                    call_ctx=call_ctx, flagged=flagged,
                )
                add_reply(data, fid, seen, s1_verdict)
            if fid not in seen:
                retry_blocks = groups[0] if groups else []
                data = _ask_function(
                    client, fid, card, manifest, retry_blocks, sources, raw_dir,
                    tag=f"{fid}-missing",
                    extra=(
                        "\n\n上一次没有返回该功能的 implementations 条目。"
                        "本次必须返回至少一条 implementations（function_id 填本功能 id，logic 与 contract_check 必填）。"
                    ),
                    call_ctx=call_ctx, flagged=flagged,
                )
                add_reply(data, fid, seen, s1_verdict)
        except StageError:
            pass
        if fid not in seen:
            uncovered_functions.append(fid)
            uncovered_files.update(files)

    workflow = list((harness_map or {}).get("workflow") or [])
    if workflow:
        try:
            ineffs.extend(workflow_review(
                client, workflow, audit_data, implementations, ineffs, sources, raw_dir
            ))
        except StageError:
            pass

    useless_spans: dict[str, list[tuple[int, int, str]]] = {}
    for u in useless_list:
        for loc in loc_list(u.get("where")):
            p, a, b = parse_loc(loc)
            if p and a > 0:
                useless_spans.setdefault(p, []).append((a, max(a, b), str(u.get("id") or "")))
    reported_pairs = {
        (it.get("where"), it.get("what"))
        for it in ineffs if it.get("source") != "workflow"
    }
    seen_keys: set[tuple[str, str, str]] = set()
    normalized: list[dict] = []
    skipped_overlap: list[dict] = []
    for it in ineffs:
        if it.get("source") == "workflow" and (it.get("where"), it.get("what")) in reported_pairs:
            continue
        key = (it["function_id"], it["where"], it["what"])
        if key in seen_keys:
            continue
        seen_keys.add(key)
        owner = _span_owner(str(it.get("where") or ""), useless_spans)
        if owner:
            skipped_overlap.append({**it, "covered_by": owner})
            continue
        item = dict(it)
        item["severity"] = _norm_severity(item.get("severity"), "medium")
        item["id"] = f"I{len(normalized) + 1}"
        normalized.append(item)

    dropped: list[dict] = []
    drop_note = ""
    if len(normalized) > max_findings:
        try:
            keep_ids, drop_note = consolidate(client, normalized, raw_dir, max_findings)
        except StageError as exc:
            keep_ids = [it["id"] for it in normalized[:max_findings]]
            drop_note = f"分组调用失败，按原始顺序保留前 {len(keep_ids)} 条（{exc}）"
        by_id = {it["id"]: it for it in normalized}
        kept_set = set(keep_ids)
        dropped = [
            {**by_id[it["id"]], "orig_id": it["id"]}
            for it in normalized if it["id"] not in kept_set
        ]
        selected = [by_id[i] for i in keep_ids if i in by_id]
        for i, item in enumerate(selected, 1):
            item["id"] = f"I{i}"
        normalized = selected

    out = {
        "implementations": implementations,
        "function_scores": function_scores,
        "inefficiencies": normalized,
        "uncovered_functions": sorted(set(uncovered_functions)),
        "uncovered_files": sorted(uncovered_files),
    }
    if dropped:
        out["dropped_findings"] = dropped
        out["drop_note"] = drop_note
    if skipped_overlap:
        out["skipped_s1_overlap"] = skipped_overlap
    return out


def markdown(data: dict) -> str:
    lines = ["# S2 功能实现与空耗清单"]
    scores = data.get("function_scores") or {}
    if scores:
        lines += ["## 实现质量分（0–10，越高越好）", "",
                  "| 功能 | 质量分 | 依据 | S1 判定 | 处置 |", "|---|---:|---|---|---|"]
        for fid in sorted(scores, key=lambda x: (int(str(x)[1:]) if str(x)[1:].isdigit() else 10**6, str(x))):
            s = scores[fid]
            lines.append(
                f"| {fid} | {s.get('impl_score')} | {str(s.get('score_basis') or '').replace('|', '/')[:160]} | "
                f"{s.get('s1_verdict', '')} | {s.get('disposition', '')} |"
            )
        lines.append("")
    lines.append("## 实现说明")
    for impl in data.get("implementations", []):
        lines.append(f"### {impl.get('function_id', '')}")
        lines.append(impl.get("logic", ""))
        if impl.get("contract_check"):
            lines.append(f"- 职责核对：{impl['contract_check']}")
        if impl.get("impl_score") is not None:
            lines.append(f"- 质量分：{impl.get('impl_score')}（{impl.get('score_basis', '')}）")
        if impl.get("disposition"):
            lines.append(f"- 处置：{impl.get('disposition')}（{impl.get('disposition_basis', '')}）")
        calls = impl.get("llm_calls") or []
        if calls:
            lines.append("模型调用：")
            for c in calls:
                lines.append(
                    f"- `{c.get('where', '')}` {c.get('when', '')}：{c.get('what', '')}"
                    f"（输入：{c.get('input', '-')}）"
                )
        if impl.get("prompt_notes"):
            lines.append(f"- prompts/ 文本：{impl['prompt_notes']}")
        if impl.get("tool_notes"):
            lines.append(f"- tools/ 接口：{impl['tool_notes']}")
        lines.append("")
    if data.get("uncovered_functions"):
        lines.append("## 未覆盖功能（禁止作为修改目标）")
        lines.append(", ".join(data["uncovered_functions"]))
        lines.append("")
    lines.append("## 空耗与浪费（待 S3 给方案）")
    if not data.get("inefficiencies"):
        lines.append("（无）")
    for it in data.get("inefficiencies", []):
        lines.append(
            f"- **{it['id']}** [{it.get('kind', '')}/{it.get('severity', '')}] `{it.get('where', '')}`"
            f"（功能 {it.get('function_id', '')}）"
        )
        lines.append(f"  - 执行了什么：{it.get('what', '')}")
        lines.append(f"  - 为什么不改变结果：{it.get('why', '')}")
        lines.append(f"  - 更好的方案：{it.get('better', '')}")
        lines.append(f"  - 预计收益：{it.get('gain', 'unknown')}")
    dropped = data.get("dropped_findings") or []
    if dropped:
        lines += ["", f"## 已归并的低效条目（{len(dropped)} 条，同根因由保留条目代表，未进入排序）", ""]
        if data.get("drop_note"):
            lines.append(f"- 归并说明：{data['drop_note']}")
        for it in dropped:
            lines.append(
                f"- {it.get('orig_id') or it.get('id', '')} [{it.get('kind', '')}/{it.get('severity', '')}] "
                f"`{it.get('where', '')}`（功能 {it.get('function_id', '')}）：{str(it.get('what') or '')[:120]}"
            )
    skipped = data.get("skipped_s1_overlap") or []
    if skipped:
        lines += ["", "## 已被 S1 无用功能覆盖、不重复报告的条目", ""]
        for it in skipped:
            lines.append(
                f"- {it.get('covered_by')} 已覆盖 `{it.get('where', '')}`：{str(it.get('what') or '')[:100]}"
            )
    return "\n".join(lines) + "\n"
