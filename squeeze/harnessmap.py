"""S0 LLM step: read every source chunk and build the harness function map + workflow.

Program validates ids, locations and references; unwrap in markdown for reading.
Anchors: squeeze-v3-design.md §3.1.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from squeeze import llm, prep
from squeeze.v3util import as_int, ask_valid, is_int_like, parse_loc

_LOC_SPLIT_RE = re.compile(r"[,;，；\n]+")


def loc_list(value) -> list[str]:
    """Normalize a location field that may be a string, comma-joined string, or list of strings."""
    items = value if isinstance(value, (list, tuple)) else [value]
    out: list[str] = []
    for item in items:
        for part in _LOC_SPLIT_RE.split(str(item or "")):
            part = part.strip()
            if part:
                out.append(part)
    return out

_SYSTEM_CHUNK = """你在读一个 Python 项目的源码（带真实行号）。请还原它被调用一次时的主要过程，只依据给出的代码事实：
1. chunk_summary：本块整体负责什么（1-3 句）。
2. functions：本块承载的功能，每项 name（简短功能名）、purpose（为什么需要它）、where（本块内 path:起始行-结束行 列表）。
3. workflow：按运行顺序，本块参与的步骤，每项 when（何时触发）、what（做什么）、where（path:行）、functions（相关功能 name，可空）。
4. relations：与其它功能的调用或数据关系（简短字符串列表）。
只输出一个 JSON 对象：
{"chunk_summary":"...","functions":[{"name":"...","purpose":"...","where":["path.py:10-40"]}],"workflow":[{"when":"...","what":"...","where":"path.py:12","functions":["..."]}],"relations":["..."]}"""

_SYSTEM_MERGE = """下面是同一个 Python 项目按源码分块阅读后得到的局部记录。请合并成一份完整的结构与流程说明：
- system_summary：这个项目完整运行一次时做什么。
- functions：功能清单，每项含唯一 id（F1、F2、...）、name、purpose（存在的理由）、where（path:起始行-结束行 列表，必须来自给定文件与行号）。
- workflow：按真实执行顺序排列的步骤，每项 step（从 1 递增）、when、what、where（path:行）、functions（功能 id 列表）。
- relations：功能间关系，每项 from、to（功能 id）、kind（calls|data|prompt|tool 之一）、note。
合并重复功能；只保留能从给定材料确认的内容，不要编造；每个源码文件必须至少出现在一个 functions[].where 或 workflow[].where 中。只输出 JSON：
{"system_summary":"...","functions":[{"id":"F1","name":"...","purpose":"...","where":["path.py:10-40"]}],"workflow":[{"step":1,"when":"...","what":"...","where":"path.py:12","functions":["F1"]}],"relations":[{"from":"F1","to":"F2","kind":"calls","note":"..."}]}"""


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
            if not isinstance(f.get("where"), list) or not f.get("where"):
                errs.append(f"functions[{i}] 缺 where 数组")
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
        for fid in s.get("functions") or []:
            if str(fid) not in ids:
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


def build(client: llm.Client, sources: dict[str, str], index: dict, chunks: list[dict], raw_dir: Path) -> dict:
    """Run S0: per-chunk reading then one merge call. Raises StageError on failure."""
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
            "functions": data.get("functions", []),
            "workflow": data.get("workflow", []),
            "relations": data.get("relations", []),
        })

    merge_user = (
        brief
        + "\n\n各分块的阅读结果（JSON）：\n"
        + json.dumps(parts, ensure_ascii=False, indent=1)
        + "\n\n请合并成完整的结构与流程说明，输出 JSON。"
    )
    allowed_files = set(sources)

    def validate_map(data: dict) -> list[str]:
        return _validate_map(data, allowed_files)

    merged = ask_valid(
        client, _SYSTEM_MERGE, merge_user, tag="merge", raw_dir=raw_dir,
        stage="s0", validate=validate_map, max_tokens=10000,
    )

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
    if missing_files:
        retry_user = (
            merge_user
            + f"\n\n上次合并结果没有覆盖这些源码文件：{missing_files}。"
            + "请重新输出完整 JSON，确保每个源码文件至少出现在一个 functions[].where 或 workflow[].where 中。"
        )
        retry = ask_valid(
            client, _SYSTEM_MERGE, retry_user, tag="merge-cover", raw_dir=raw_dir,
            stage="s0", validate=validate_map, max_tokens=10000,
        )
        retry_missing = sorted(set(sources) - covered_files(retry))
        if len(retry_missing) <= len(missing_files):
            merged = retry
            missing_files = retry_missing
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
            "functions": [str(x) for x in (s.get("functions") or [])],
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
