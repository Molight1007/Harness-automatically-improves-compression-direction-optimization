"""S2 LLM step: explain how each active function is implemented and find costly spots.

Per function: describe logic, LLM calls, prompts, tools; report inefficiencies focused on
token and time cost, each with a better alternative. Prompt files and a compact tool
manifest are supplied explicitly; oversized files are split on line boundaries. Every
active function must produce an implementation note (one follow-up ask; still missing is
recorded as uncovered and cannot be edited). Anchors: squeeze-v3-design.md §3.3.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

from squeeze import graph as depgraph
from squeeze import llm, prep
from squeeze.v3util import VISIBILITY_RULE, StageError, ask_valid, file_of, num_lines

_SYSTEM = """你在分析一个 AI coding agent 的 harness 中某个功能是怎么实现的，并找出低效的实现。
只分析给定的功能与源码，不要改代码，不要给整棵树重新设计；不要建议针对具体仓库、题目或语言的硬编码/特判，只提出通用机制。
输入里会附带【提示词与工具清单】（每个 prompts/*.py、tools/*.py 的实际字符数与 tool_info 大小），
以及该功能相关的提示词/工具源码；请用这些事实说明提示词、工具说明是怎么给模型用的（不要建议删改模型需要读到的内容）。
请输出两部分：
1. implementations：该功能的实现说明（必须至少一条，function_id 填本功能 id）
   - function_id
   - logic：按执行顺序讲清代码逻辑
   - llm_calls：该功能中每次调用大模型的情况（数组，每项含 where、when、what、prompt、tools、note；没有就空数组）
   - prompt_notes：给 LLM 的提示词有什么特点/问题（长度、重复、有没有已无用指令等）
   - tool_notes：给 LLM 的工具（哪些工具、schema 大小、是否必要等）
2. inefficiencies：低效实现清单（没有就空数组，不要编造、不要凑数）。重点找「显著影响」的问题：
   - token 消耗巨大：重复调用模型、成功后仍继续、用 LLM 做程序就能做的事、重复构造或重复转换同样的内容、把同一批测试反复跑等
   - 时间消耗巨大：串行慢步骤、无谓重试、重复执行整仓测试、循环次数过多、空转等待等
   只报告影响显著的问题（每次任务反复发生，或单次数据量/耗时很大，或能明显减少模型调用/输入 token/等待时间）。
   一次性微小开销（多开一次文件、一个局部变量的小操作、纯代码风格等）不要报告。每个功能最多 4 条，按影响从大到小排序。
   每项必须含：function_id、where（path:行）、kind（token|time|both）、what（现象）、evidence（file:line）、why（为什么会这么耗）、better（更好的替代方案，具体到怎么做）、estimated_gain（尽量给每次任务能省多少调用/token/时间，估不出写 unknown）。
   better 必须是不减少模型可见信息的做法（见下方红线）；如果某个低效点只能靠削减模型可见信息来解决，就不要报告它。
只输出 JSON：
{"implementations":[{"function_id":"F1","logic":"...","llm_calls":[{"where":"path:12","when":"...","what":"...","prompt":"path 或 内联","tools":["..."],"note":"..."}],"prompt_notes":"...","tool_notes":"..."}],
 "inefficiencies":[{"function_id":"F1","where":"path:120","kind":"token","what":"...","evidence":"path:120","why":"...","better":"...","estimated_gain":"..."}]}

""" + VISIBILITY_RULE


def _validate(data: dict) -> list[str]:
    errs: list[str] = []
    if not isinstance(data, dict):
        return ["顶层不是 JSON 对象"]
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
            if not isinstance(item.get("llm_calls", []), list):
                errs.append(f"implementations[{i}].llm_calls 必须是数组")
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
            if str(it.get("kind") or "").lower() not in ("token", "time", "both"):
                errs.append(f"inefficiencies[{i}].kind 必须是 token|time|both")
    return errs


_CONSOLIDATE_SYSTEM = """下面是分析一个 AI coding agent 的 harness 各功能实现后得到的全部低效点（编号 I*，共 __N__ 条）。
你的任务是把它们按「同一根因 / 同一类问题」归并成若干组，供下一阶段逐组解决：
- 同一类问题被不同功能重复报出时（例如多个功能都指出同一个重复执行步骤、同一处重复调用模型），必须并入同一组，只保留描述最清楚、影响最大的一条作为代表。
- 每组给：pattern（一句话概括这类问题）、ids（属于该组的全部编号，必须覆盖全部输入编号，每个编号只出现一次）、keep_ids（组内最值得交给下一阶段解决的代表，通常 1 条；影响特别大的组可给 2 条，第一项是首选）。
- 组按影响从大到小排序；最多 __MAX__ 组。不要丢掉任何编号。
只输出 JSON：{"groups":[{"pattern":"...","ids":["I1","I5"],"keep_ids":["I5"]}],"drop_note":"一句话说明分组口径"}"""


def select_groups(groups: list[dict], allowed: set[str], max_keep: int) -> tuple[list[str], list[str]]:
    """Pick kept ids from model-assigned groups: every group gets a representative while budget allows."""
    clean: list[tuple[list[str], list[str]]] = []
    for g in groups:
        ids = [str(x) for x in (g.get("ids") or []) if str(x) in allowed]
        if not ids:
            continue
        reps = [str(x) for x in (g.get("keep_ids") or []) if str(x) in ids]
        if not reps:
            reps = ids[:1]
        clean.append((ids, reps))
    keep: list[str] = []
    seen: set[str] = set()
    notes: list[str] = []
    for _ids, reps in clean:
        if len(keep) >= max_keep:
            notes.append(f"分组数 {len(clean)} 超过上限 {max_keep}，后 {len(clean) - len(keep)} 组未留代表")
            break
        if reps[0] not in seen:
            keep.append(reps[0])
            seen.add(reps[0])
    for _ids, reps in clean:
        for x in reps[1:]:
            if len(keep) >= max_keep:
                break
            if x not in seen:
                keep.append(x)
                seen.add(x)
    return keep, notes


def consolidate(
    client: llm.Client, findings: list[dict], raw_dir: Path, max_keep: int = 20
) -> tuple[list[str], str]:
    """Group findings by pattern via the model; program keeps one representative per group (<= max_keep)."""
    compact = [
        {k: it.get(k) for k in (
            "id", "function_id", "where", "kind", "what", "why", "better", "estimated_gain",
        )}
        for it in findings
    ]
    allowed = {it["id"] for it in findings}
    system = _CONSOLIDATE_SYSTEM.replace("__MAX__", str(max_keep)).replace("__N__", str(len(findings)))
    user = (
        "全部低效点（JSON）：\n" + json.dumps(compact, ensure_ascii=False, indent=1)
        + f"\n\n请把全部 {len(findings)} 条归并为不超过 {max_keep} 组，并覆盖所有编号。"
    )

    def validate(data: dict) -> list[str]:
        errs: list[str] = []
        if not isinstance(data, dict):
            return ["顶层不是 JSON 对象"]
        groups = data.get("groups")
        if not isinstance(groups, list) or not groups:
            return ["groups 必须是非空数组"]
        if len(groups) > max_keep:
            errs.append(f"组数 {len(groups)} 超过上限 {max_keep}")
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
    keep, notes = select_groups(data.get("groups", []), allowed, max_keep)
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
        "【提示词与工具清单（程序统计）】\n"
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
    return ask_valid(
        client, _SYSTEM, user, tag=tag, raw_dir=raw_dir, stage="s2",
        validate=_validate, max_tokens=8000,
    )


def build(
    client: llm.Client,
    audit_data: dict,
    sources: dict[str, str],
    raw_dir: Path,
    max_chars: int = 40000,
    max_findings: int = 20,
) -> dict:
    """Analyze all active functions; returns implementations + normalized inefficiencies (I1..Im)."""
    functions = [
        f for f in audit_data.get("functions", [])
        if f.get("status") not in ("suspect_useless", "uncovered")
    ]
    uncovered_functions: list[str] = list(audit_data.get("uncovered_functions", []))
    uncovered_files: set[str] = set(audit_data.get("uncovered_files", []))
    graph = depgraph.build(sources)
    manifest = _support_manifest(sources)
    implementations: list[dict] = []
    ineffs: list[dict] = []

    def add_reply(data: dict, fid: str, seen: set[str]) -> None:
        got = False
        for item in data.get("implementations", []):
            item = dict(item)
            item["function_id"] = fid
            item.setdefault("prompt_notes", "")
            item.setdefault("tool_notes", "")
            item.setdefault("llm_calls", [])
            implementations.append(item)
            got = True
        if got:
            seen.add(fid)
        for it in data.get("inefficiencies", []):
            item = {k: it.get(k) for k in (
                "where", "kind", "what", "evidence", "why", "better", "estimated_gain",
            )}
            item["function_id"] = fid
            item["kind"] = str(item.get("kind") or "both").lower()
            item["what"] = str(item.get("what") or "").strip()
            item["why"] = str(item.get("why") or "").strip()
            item["better"] = str(item.get("better") or "").strip()
            item["where"] = str(item.get("where") or "").strip()
            item["evidence"] = str(item.get("evidence") or item["where"]).strip()
            item["estimated_gain"] = str(item.get("estimated_gain") or "unknown").strip()
            ineffs.append(item)

    for fn in functions:
        fid = fn["id"]
        files: set[str] = set()
        for w in fn.get("where", []):
            files.add(file_of(w))
        for cb in fn.get("code_blocks", []):
            files.add(file_of(cb.get("where", "")))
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
            "responsibility": fn.get("responsibility", ""), "where": fn.get("where", []),
        }
        seen: set[str] = set()
        for pi, group in enumerate(groups, 1):
            data = _ask_function(
                client, fid, card, manifest, group, sources, raw_dir,
                tag=f"{fid}-p{pi}",
                extra=f"（第 {pi}/{len(groups)} 部分）" if len(groups) > 1 else "",
            )
            add_reply(data, fid, seen)
        if fid not in seen:
            retry_blocks = groups[0] if groups else []
            data = _ask_function(
                client, fid, card, manifest, retry_blocks, sources, raw_dir,
                tag=f"{fid}-missing",
                extra=(
                    "\n\n上一次没有返回该功能的 implementations 条目。"
                    "本次必须返回至少一条 implementations（function_id 填本功能 id，logic 必填）。"
                ),
            )
            add_reply(data, fid, seen)
        if fid not in seen:
            uncovered_functions.append(fid)
            uncovered_files.update(files)

    seen_keys: set[tuple[str, str, str]] = set()
    normalized: list[dict] = []
    for it in ineffs:
        key = (it["function_id"], it["where"], it["what"])
        if key in seen_keys:
            continue
        seen_keys.add(key)
        item = dict(it)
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
        dropped = [by_id[it["id"]] for it in normalized if it["id"] not in set(keep_ids)]
        selected = [by_id[i] for i in keep_ids if i in by_id]
        for i, item in enumerate(selected, 1):
            item["id"] = f"I{i}"
        normalized = selected

    out = {
        "implementations": implementations,
        "inefficiencies": normalized,
        "uncovered_functions": sorted(set(uncovered_functions)),
        "uncovered_files": sorted(uncovered_files),
    }
    if dropped:
        out["dropped_findings"] = dropped
        out["drop_note"] = drop_note
    return out


def markdown(data: dict) -> str:
    lines = ["# S2 功能实现与低效点清单", "## 实现说明"]
    for impl in data.get("implementations", []):
        lines.append(f"### {impl.get('function_id', '')}")
        lines.append(impl.get("logic", ""))
        calls = impl.get("llm_calls") or []
        if calls:
            lines.append("LLM 调用：")
            for c in calls:
                lines.append(
                    f"- `{c.get('where', '')}` {c.get('when', '')}：{c.get('what', '')}"
                    f"（提示词：{c.get('prompt', '-')}；工具：{', '.join(c.get('tools') or []) or '-'}）"
                )
        if impl.get("prompt_notes"):
            lines.append(f"- 提示词：{impl['prompt_notes']}")
        if impl.get("tool_notes"):
            lines.append(f"- 工具：{impl['tool_notes']}")
        lines.append("")
    if data.get("uncovered_functions"):
        lines.append("## 未覆盖功能（禁止作为修改目标）")
        lines.append(", ".join(data["uncovered_functions"]))
        lines.append("")
    lines.append("## 低效实现（待 S3 给方案）")
    if not data.get("inefficiencies"):
        lines.append("（无）")
    for it in data.get("inefficiencies", []):
        lines.append(f"- **{it['id']}** [{it.get('kind', '')}] `{it.get('where', '')}`（功能 {it.get('function_id', '')}）")
        lines.append(f"  - 现象：{it.get('what', '')}")
        lines.append(f"  - 为什么会耗：{it.get('why', '')}")
        lines.append(f"  - 更好的方案：{it.get('better', '')}")
        lines.append(f"  - 预计收益：{it.get('estimated_gain', 'unknown')}")
    return "\n".join(lines) + "\n"
