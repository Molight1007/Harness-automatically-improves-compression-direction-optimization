"""S0 LLM step: read every source chunk and build the harness function map + workflow.

Program validates ids, locations and references; unwrap in markdown for reading.
Anchors: squeeze-v3-design.md §3.1.
"""

from __future__ import annotations

import json
from pathlib import Path

from squeeze import llm, prep
from squeeze.v3util import StageError, as_int, ask_valid, is_int_like, loc_list, parse_loc, text_list

_SYSTEM_CHUNK = """你在读一个 Python 项目的源码（带真实行号）。请还原它被调用一次时的主要过程，只依据给出的代码事实：
1. chunk_summary：本块整体负责什么（1-3 句）。
2. functions：本块承载的功能，每项 name（简短功能名）、purpose（为什么需要它）、where（本块内 path:起始行-结束行 列表）。
3. workflow：按运行顺序，本块参与的步骤，每项 when（何时触发）、what（做什么）、where（path:行）、functions（相关功能 name，可空）。
4. relations：与其它功能的调用或数据关系（简短字符串列表）。
只输出一个 JSON 对象：
{"chunk_summary":"...","functions":[{"name":"...","purpose":"...","where":["path.py:10-40"]}],"workflow":[{"when":"...","what":"...","where":"path.py:12","functions":["..."]}],"relations":["..."]}"""

_SYSTEM_MERGE = """下面是同一个 Python 项目按源码分块阅读后得到的局部记录。请合并成一份完整的功能清单：
- system_summary：这个项目完整运行一次时做什么（2-4 句）。
- functions：功能清单，每项含唯一 id（F1、F2、...）、name（简短功能名）、purpose（它存在的理由，1-2 句）、where（path:起始行-结束行 列表，必须来自给定文件与行号）。
合并重复或同一功能散落多处的内容；只保留能从给定材料确认的内容，不要编造。只输出 JSON：
{"system_summary":"...","functions":[{"id":"F1","name":"...","purpose":"...","where":["path.py:10-40"]}]}"""

_SYSTEM_FLOW = """下面给出同一个 Python 项目按源码分块阅读后的局部记录，以及已合并的功能清单（id | name | purpose）。请输出完整的执行流程与功能关系：
- workflow：按真实执行顺序排列的步骤，每项 step（从 1 递增）、when（何时触发）、what（做什么）、where（path:行）、functions（功能 id 列表，必须来自已给清单）。
- relations：功能间关系，每项 from、to（必须来自已给功能 id）、kind（calls|data|prompt|tool 之一）、note（简短说明）。
每个源码文件都必须至少出现在一个 workflow.where 或 functions.where 中（functions 已覆盖的不用重复）。只输出 JSON：
{"workflow":[{"step":1,"when":"...","what":"...","where":"path.py:12","functions":["F1"]}],"relations":[{"from":"F1","to":"F2","kind":"calls","note":"..."}]}"""


def _validate_chunk(data: dict) -> list[str]:
    errs: list[str] = []
    if not isinstance(data, dict):
        return ["顶层不是 JSON 对象"]
    if not isinstance(data.get("chunk_summary"), str) or not data["chunk_summary"].strip():
        errs.append("chunk_summary 必须是非空字符串")
    funcs = data.get("functions")
    if not isinstance(funcs, list):
        errs.append("functions 必须是数组")
    else:
        for i, f in enumerate(funcs):
            if not isinstance(f, dict):
                errs.append(f"functions[{i}] 不是对象")
                continue
            if not str(f.get("name") or "").strip() or not str(f.get("purpose") or "").strip():
                errs.append(f"functions[{i}] 缺 name/purpose")
            if not loc_list(f.get("where")):
                errs.append(f"functions[{i}] 缺 where")
    wf = data.get("workflow")
    if not isinstance(wf, list):
        errs.append("workflow 必须是数组")
    else:
        for i, w in enumerate(wf):
            if not isinstance(w, dict) or not str(w.get("what") or "").strip():
                errs.append(f"workflow[{i}] 缺 what")
    if not isinstance(data.get("relations"), list):
        errs.append("relations 必须是数组")
    return errs


def _validate_map(data: dict, allowed_files: set[str]) -> list[str]:
    errs: list[str] = []
    if not isinstance(data, dict):
        return ["顶层不是 JSON 对象"]
    if not str(data.get("system_summary") or "").strip():
        errs.append("system_summary 不能为空")
    funcs = data.get("functions")
    ids: set[str] = set()
    if not isinstance(funcs, list) or not funcs:
        errs.append("functions 必须是非空数组")
        funcs = []
    for i, f in enumerate(funcs):
        if not isinstance(f, dict):
            errs.append(f"functions[{i}] 不是对象")
            continue
        fid = str(f.get("id") or "").strip()
        if not fid:
            errs.append(f"functions[{i}] 缺 id")
        elif fid in ids:
            errs.append(f"功能 id 重复: {fid}")
        else:
            ids.add(fid)
        if not str(f.get("name") or "").strip() or not str(f.get("purpose") or "").strip():
            errs.append(f"functions[{i}] 缺 name/purpose")
        locs = loc_list(f.get("where"))
        if not locs:
            errs.append(f"functions[{i}] 缺 where 数组")
        else:
            for w in locs:
                p, _, _ = parse_loc(w)
                if p not in allowed_files:
                    errs.append(f"functions[{i}] where 指向不存在的文件: {w}")
    wf = data.get("workflow")
    if not isinstance(wf, list) or not wf:
        errs.append("workflow 必须是非空数组")
        wf = []
    for i, s in enumerate(wf):
        if not isinstance(s, dict):
            errs.append(f"workflow[{i}] 不是对象")
            continue
        if not str(s.get("what") or "").strip() or not str(s.get("when") or "").strip():
            errs.append(f"workflow[{i}] 缺 when/what")
        if "step" in s and not is_int_like(s.get("step")):
            errs.append(f"workflow[{i}].step 必须是整数")
        for w in loc_list(s.get("where")):
            p, _, _ = parse_loc(w)
            if p and p not in allowed_files:
                errs.append(f"workflow[{i}].where 指向不存在的文件: {w}")
        for fid in text_list(s.get("functions")):
            if fid not in ids:
                errs.append(f"workflow[{i}] 引用了不存在的功能 id: {fid}")
    rels = data.get("relations")
    if not isinstance(rels, list):
        errs.append("relations 必须是数组")
        rels = []
    for i, r in enumerate(rels):
        if not isinstance(r, dict):
            errs.append(f"relations[{i}] 不是对象")
            continue
        if str(r.get("from")) not in ids or str(r.get("to")) not in ids:
            errs.append(f"relations[{i}] 的 from/to 必须是已有功能 id")
    return errs


def _validate_funcs(data: dict, allowed_files: set[str]) -> list[str]:
    """Validate the functions-merge half: system_summary + functions (ids unique, locations known)."""
    errs: list[str] = []
    if not isinstance(data, dict):
        return ["顶层不是 JSON 对象"]
    if not str(data.get("system_summary") or "").strip():
        errs.append("system_summary 不能为空")
    funcs = data.get("functions")
    ids: set[str] = set()
    if not isinstance(funcs, list) or not funcs:
        errs.append("functions 必须是非空数组")
        funcs = []
    for i, f in enumerate(funcs):
        if not isinstance(f, dict):
            errs.append(f"functions[{i}] 不是对象")
            continue
        fid = str(f.get("id") or "").strip()
        if not fid:
            errs.append(f"functions[{i}] 缺 id")
        elif fid in ids:
            errs.append(f"功能 id 重复: {fid}")
        else:
            ids.add(fid)
        if not str(f.get("name") or "").strip() or not str(f.get("purpose") or "").strip():
            errs.append(f"functions[{i}] 缺 name/purpose")
        locs = loc_list(f.get("where"))
        if not locs:
            errs.append(f"functions[{i}] 缺 where 数组")
        else:
            for w in locs:
                p, _, _ = parse_loc(w)
                if p not in allowed_files:
                    errs.append(f"functions[{i}] where 指向不存在的文件: {w}")
    return errs


def _validate_flow(data: dict, ids: set[str], allowed_files: set[str], func_files: set[str]) -> list[str]:
    """Validate the flow-merge half: workflow/relations refs plus full-file coverage."""
    errs: list[str] = []
    if not isinstance(data, dict):
        return ["顶层不是 JSON 对象"]
    wf = data.get("workflow")
    if not isinstance(wf, list) or not wf:
        errs.append("workflow 必须是非空数组")
        wf = []
    covered = set(func_files)
    for i, s in enumerate(wf):
        if not isinstance(s, dict):
            errs.append(f"workflow[{i}] 不是对象")
            continue
        if not str(s.get("what") or "").strip() or not str(s.get("when") or "").strip():
            errs.append(f"workflow[{i}] 缺 when/what")
        if "step" in s and not is_int_like(s.get("step")):
            errs.append(f"workflow[{i}].step 必须是整数")
        for w in loc_list(s.get("where")):
            p, _, _ = parse_loc(w)
            if p and p not in allowed_files:
                errs.append(f"workflow[{i}].where 指向不存在的文件: {w}")
            elif p:
                covered.add(p)
        for fid in text_list(s.get("functions")):
            if fid not in ids:
                errs.append(f"workflow[{i}] 引用了不存在的功能 id: {fid}")
    rels = data.get("relations")
    if not isinstance(rels, list):
        errs.append("relations 必须是数组")
        rels = []
    for i, r in enumerate(rels):
        if not isinstance(r, dict):
            errs.append(f"relations[{i}] 不是对象")
            continue
        if str(r.get("from")) not in ids or str(r.get("to")) not in ids:
            errs.append(f"relations[{i}] 的 from/to 必须是已有功能 id")
    missing = sorted(allowed_files - covered)
    if missing:
        errs.append(f"以下源码文件未出现在 functions 或 workflow 的 where 中: {', '.join(missing)}")
    return errs


def build(client: llm.Client, sources: dict[str, str], index: dict, chunks: list[dict], raw_dir: Path) -> dict:
    """Run S0: per-chunk reading then two merge calls (functions; flow). Raises StageError on failure."""
    from squeeze.prep import render_chunk

    brief = prep.brief_index(index)
    parts: list[dict] = []
    for ch in chunks:
        user = (
            brief
            + "\n\n"
            + "请阅读下面的源码分块并输出 JSON。\n\n"
            + render_chunk(ch, sources)
        )
        data = ask_valid(
            client, _SYSTEM_CHUNK, user, tag=f"chunk-{ch['id']}", raw_dir=raw_dir,
            stage="s0", validate=_validate_chunk, max_tokens=8000,
        )
        parts.append({
            "chunk": ch["id"],
            "files": ch["files"],
            "chunk_summary": data.get("chunk_summary", ""),
            "functions": [
                {**f, "where": loc_list(f.get("where"))}
                for f in data.get("functions", []) if isinstance(f, dict)
            ],
            "workflow": [
                {**w, "where": "; ".join(loc_list(w.get("where"))), "functions": text_list(w.get("functions"))}
                for w in data.get("workflow", []) if isinstance(w, dict)
            ],
            "relations": data.get("relations", []),
        })

    merge_user = (
        brief
        + "\n\n各分块的阅读结果（JSON）：\n"
        + json.dumps(parts, ensure_ascii=False, indent=1)
        + "\n\n请合并成完整的功能清单，输出 JSON。"
    )
    allowed_files = set(sources)

    merged_funcs = ask_valid(
        client, _SYSTEM_MERGE, merge_user, tag="merge", raw_dir=raw_dir,
        stage="s0", validate=lambda d: _validate_funcs(d, allowed_files), max_tokens=16000,
    )
    funcs_list = [f for f in merged_funcs.get("functions", []) if isinstance(f, dict)]
    ids = {str(f.get("id") or "").strip() for f in funcs_list} - {""}
    func_files: set[str] = set()
    for f in funcs_list:
        for w in loc_list(f.get("where")):
            p, _, _ = parse_loc(w)
            if p:
                func_files.add(p)
    funcs_brief = "\n".join(
        f"- {f.get('id')} | {f.get('name')} | {str(f.get('purpose') or '')[:80]}"
        for f in funcs_list
    )
    flow_user = (
        merge_user
        + "\n\n已合并的功能清单（id | name | purpose）：\n"
        + funcs_brief
        + "\n\n请输出 workflow 与 relations，输出 JSON。"
    )
    flow = ask_valid(
        client, _SYSTEM_FLOW, flow_user, tag="merge-flow", raw_dir=raw_dir,
        stage="s0", validate=lambda d: _validate_flow(d, ids, allowed_files, func_files),
        max_tokens=16000,
    )
    merged = {
        "system_summary": str(merged_funcs.get("system_summary") or "").strip(),
        "functions": funcs_list,
        "workflow": flow.get("workflow") or [],
        "relations": flow.get("relations") or [],
    }
    final_errs = _validate_map(merged, allowed_files)
    if final_errs:
        raise StageError(f"s0:merge: 合并校验失败: {'; '.join(final_errs[:3])}")

    def covered_files(data: dict) -> set[str]:
        files: set[str] = set()
        for f in data.get("functions") or []:
            for w in loc_list(f.get("where")):
                p, _, _ = parse_loc(w)
                if p:
                    files.add(p)
        for s in data.get("workflow") or []:
            for w in loc_list(s.get("where")):
                p, _, _ = parse_loc(w)
                if p:
                    files.add(p)
        return files

    missing_files = sorted(set(sources) - covered_files(merged))
    # normalize
    fns = []
    for f in merged["functions"]:
        fns.append({
            "id": str(f["id"]).strip(),
            "name": str(f.get("name") or "").strip(),
            "purpose": str(f.get("purpose") or "").strip(),
            "where": loc_list(f.get("where")),
        })
    steps = []
    for i, s in enumerate(merged["workflow"], 1):
        steps.append({
            "step": as_int(s.get("step"), i),
            "when": str(s.get("when") or "").strip(),
            "what": str(s.get("what") or "").strip(),
            "where": "; ".join(loc_list(s.get("where"))),
            "functions": text_list(s.get("functions")),
        })
    rels = []
    for r in merged.get("relations", []):
        rels.append({
            "from": str(r.get("from")),
            "to": str(r.get("to")),
            "kind": str(r.get("kind") or "calls"),
            "note": str(r.get("note") or ""),
        })
    return {
        "system_summary": str(merged.get("system_summary") or "").strip(),
        "functions": fns,
        "workflow": steps,
        "relations": rels,
        "chunks": [
            {"chunk": p["chunk"], "files": p["files"], "chunk_summary": p["chunk_summary"]}
            for p in parts
        ],
        "uncovered_files": missing_files,
    }


def markdown(data: dict) -> str:
    lines = ["# S0 harness 功能地图与工作流", "", "## 系统概述", data.get("system_summary", ""), ""]
    lines.append("## 功能清单")
    for f in data.get("functions", []):
        lines.append(f"- **{f['id']} {f['name']}**：{f['purpose']}（位置：{'; '.join(f.get('where', []))}）")
    lines.append("\n## 工作流（按执行时间顺序）")
    for s in data.get("workflow", []):
        fids = ", ".join(s.get("functions", [])) or "-"
        lines.append(f"{s.get('step', '')}. [{s.get('when', '')}] {s.get('what', '')} — `{s.get('where', '')}`（功能：{fids}）")
    lines.append("\n## 功能关系")
    for r in data.get("relations", []):
        lines.append(f"- {r['from']} --{r.get('kind', '')}--> {r['to']}: {r.get('note', '')}")
    if data.get("chunks"):
        lines.append("\n## 分块摘要")
        for c in data["chunks"]:
            lines.append(f"- {c['chunk']}（{', '.join(c.get('files', []))}）：{c.get('chunk_summary', '')}")
    return "\n".join(lines) + "\n"
