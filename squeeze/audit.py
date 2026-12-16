"""S1 LLM step: confirm what each code block does and find functions that lost their purpose.

One call per chunk sees S0 function list + that chunk's full source; the model may confirm
existing functions or add functions missed by S0 (revising the S0 partition). Missing
confirmations get one follow-up ask; still missing are recorded as uncovered and cannot
be edit targets later. Anchors: squeeze-v3-design.md §3.2.
"""

from __future__ import annotations

import json
from pathlib import Path

from squeeze import k as kmod, llm, prep, probe
from squeeze.v3util import ask_valid, parse_loc, snippet

_SYSTEM = """你在审计一个 AI coding agent 的 harness。第一阶段已经得到整个系统的功能清单与工作流；现在给你其中一个源码分块（带真实行号）。
请完成两件事：
1. 确认功能：对本块涉及的每个已有功能 id，说明每个代码块负责什么（responsibility）、目的是什么（purpose）、功能之间的联系（relations）。
   如果你发现 S0 功能清单漏掉或需要拆分出来的功能，可以新增条目：id 留空，必须给出 name、responsibility、purpose、code_blocks（where 指向本块真实代码）。
2. 发现「不需要的功能」：有的功能在一次次更新后失去存在意义（被新机制取代、依赖的流程已删除、只服务已废弃路径、从未真正接入、只剩历史残留等）。
   对每个这样的功能，写清：name、where（path:行）、former_purpose（原本存在意义）、why_obsolete（为什么现在不需要，依据代码事实/行号）、replaced_by（替代它的代码 file:line，没有就写 none）、keep_risk（继续保留会带来什么不可预测风险）、action（delete）。
如果输入末尾附了【程序侧静态候选】（程序扫描出的零引用/纯转发函数或整文件），它只是线索：可能被 getattr、注册表或动态导入调用，必须结合调用关系自行确认；确认确已失去意义才写进 useless，不确定就不要报。
判断「不需要」之前，先讲清它原本在一次任务里做什么（former_purpose）、谁依赖它；零引用只是线索，只有能确认它已被现有机制完整取代（replaced_by 写清接管它的代码）或从未接入/流程已删除，才算 useless。说不清用途、只是「没搜到调用」的，不要报。
还要注意：给模型看的提示词、工具输出、对话历史等是 agent 做题所依赖的信息，不是冗余，不能判为无用。
只依据给定代码，不要猜。没有无用功能就返回空数组，不要凑数。
输出 JSON：
{"functions":[{"id":"F1","name":"","responsibility":"...","purpose":"...","code_blocks":[{"where":"path:10-40","does":"..."}],"relations":["与 F2：调用 ..."],"status":"active|suspect_useless"}],
 "useless":[{"name":"...","where":"path:70-98","former_purpose":"...","why_obsolete":"...","replaced_by":"file.py:120 或 none","keep_risk":"...","action":"delete"}]}"""

_MISSING_SYSTEM = """你在补充确认上一轮遗漏的功能。下面给出遗漏的功能清单（含 S0 的目的与位置）以及对应源码摘录。
请对每个功能 id 返回一条确认：responsibility（这个代码块负责什么）、purpose（为什么存在）、code_blocks（where/does）、relations、status（active|suspect_useless）。
只使用给定功能 id，只依据给定材料，不要编造。只输出 JSON：
{"functions":[{"id":"F1","responsibility":"...","purpose":"...","code_blocks":[{"where":"path:10-40","does":"..."}],"relations":["..."],"status":"active"}]}"""


def _clean(s: str) -> str:
    return str(s or "").strip()


def _candidate_hint(candidates: list[dict], files: set[str]) -> str:
    """Static zero-reference candidates that touch this chunk; hints only, never a delete list."""
    rows = []
    for c in candidates:
        if c.get("path") not in files:
            continue
        loc = f"{c['path']}:{c['start']}-{c['end']}" if c.get("start") else c["path"]
        rows.append(f"- {loc} {c.get('symbol') or '(整个文件)'} [{c.get('kind')}]")
    if not rows:
        return ""
    return (
        "\n\n【程序侧静态候选】以下符号/文件在静态扫描里没有任何调用点（零引用/纯转发/整文件无人引用）。"
        "只是线索，可能被 getattr、注册表或动态导入调用，必须结合调用关系自行确认；"
        "确认无用就写进 useless，不确定就不要报：\n" + "\n".join(rows[:30])
    )


def _validate_chunk(data: dict, allowed_ids: set[str], sources: dict[str, str]) -> list[str]:
    errs: list[str] = []
    if not isinstance(data, dict):
        return ["顶层不是 JSON 对象"]
    fl = data.get("functions")
    if not isinstance(fl, list):
        errs.append("functions 必须是数组")
        fl = []
    for i, f in enumerate(fl):
        if not isinstance(f, dict):
            errs.append(f"functions[{i}] 不是对象")
            continue
        fid = _clean(f.get("id"))
        if not _clean(f.get("responsibility")):
            errs.append(f"functions[{i}] 缺 responsibility")
        if not _clean(f.get("purpose")):
            errs.append(f"functions[{i}] 缺 purpose")
        cbs = f.get("code_blocks")
        if fid not in allowed_ids:
            if not _clean(f.get("name")):
                errs.append(f"functions[{i}] 新功能必须给 name（未知 id: {fid!r}）")
            if not isinstance(cbs, list) or not cbs:
                errs.append(f"functions[{i}] 新功能必须给非空 code_blocks")
        if isinstance(cbs, list):
            for j, cb in enumerate(cbs):
                if not isinstance(cb, dict) or not _clean(cb.get("where")):
                    continue
                p, _, _ = parse_loc(_clean(cb.get("where")))
                if p and p not in sources:
                    errs.append(f"functions[{i}].code_blocks[{j}] 指向不存在的文件: {cb.get('where')}")
    ul = data.get("useless")
    if not isinstance(ul, list):
        errs.append("useless 必须是数组")
        ul = []
    for i, u in enumerate(ul):
        if not isinstance(u, dict):
            errs.append(f"useless[{i}] 不是对象")
            continue
        for key in ("name", "where", "former_purpose", "why_obsolete", "replaced_by", "keep_risk"):
            if not _clean(u.get(key)):
                errs.append(f"useless[{i}] 缺 {key}")
        if _clean(u.get("action")).lower() != "delete":
            errs.append(f"useless[{i}].action 必须是 delete")
        where = _clean(u.get("where"))
        if where:
            p, _, _ = parse_loc(where)
            if p not in sources:
                errs.append(f"useless[{i}].where 指向不存在的文件: {where}")
    return errs


def _merge_fields(entry: dict, f: dict) -> None:
    resp = _clean(f.get("responsibility"))
    if resp:
        entry["responsibility"] = resp
    purpose = _clean(f.get("purpose"))
    if purpose:
        entry["purpose"] = purpose
    cbs = f.get("code_blocks")
    if isinstance(cbs, list):
        for cb in cbs:
            if isinstance(cb, dict) and _clean(cb.get("where")):
                entry["code_blocks"].append({
                    "where": _clean(cb.get("where")),
                    "does": _clean(cb.get("does")),
                })
    rels = f.get("relations")
    if isinstance(rels, list):
        entry["relations"].extend(str(x) for x in rels if str(x).strip())
    if str(f.get("status") or "").lower() == "suspect_useless":
        entry["status"] = "suspect_useless"


def build(
    client: llm.Client,
    harness_map: dict,
    chunks: list[dict],
    sources: dict[str, str],
    raw_dir: Path,
    entries: list[str] | None = None,
) -> dict:
    """Run S1 over all chunks, allow new functions, confirm missing ones once, merge."""
    funcs = [dict(f) for f in harness_map.get("functions", [])]
    allowed_ids = {f["id"] for f in funcs}
    func_table = [
        {"id": f["id"], "name": f["name"], "purpose": f["purpose"], "where": f["where"]}
        for f in funcs
    ]
    entries = [e for e in (entries or ["coding_agent.py"]) if e in sources]
    candidates: list[dict] = []
    if entries:
        try:
            k_of = {p: kmod.measure({p: t})["k_lines_nb"] for p, t in sources.items()}
            candidates = [c.as_dict() for c in probe.scan(sources, entries, k_of)]
        except Exception:  # noqa: BLE001 - static hints are optional; never block S1
            candidates = []

    confirmed: dict[str, dict] = {}
    new_names: dict[str, str] = {}
    new_order: list[str] = []
    useless_raw: list[dict] = []

    def slot(key: str) -> dict:
        return confirmed.setdefault(key, {
            "responsibility": "", "purpose": "", "code_blocks": [],
            "relations": [], "status": "active",
        })

    for ch in chunks:
        user = (
            "功能清单（JSON）：\n"
            + json.dumps(func_table, ensure_ascii=False, indent=1)
            + "\n\n请审计下面这个源码分块，输出 JSON。\n\n"
            + prep.render_chunk(ch, sources)
            + _candidate_hint(candidates, set(ch.get("files") or []))
        )
        data = ask_valid(
            client, _SYSTEM, user, tag=f"chunk-{ch['id']}", raw_dir=raw_dir,
            stage="s1", validate=lambda d: _validate_chunk(d, allowed_ids, sources), max_tokens=9000,
        )
        for f in data.get("functions", []):
            if not isinstance(f, dict):
                continue
            fid = _clean(f.get("id"))
            if fid in allowed_ids:
                key = fid
            else:
                name = _clean(f.get("name"))
                key = f"new:{name}"
                new_names[key] = name
                if key not in new_order:
                    new_order.append(key)
            _merge_fields(slot(key), f)
        for u in data.get("useless", []):
            if not isinstance(u, dict):
                continue
            useless_raw.append({
                "name": _clean(u.get("name")),
                "where": _clean(u.get("where")),
                "former_purpose": _clean(u.get("former_purpose")),
                "why_obsolete": _clean(u.get("why_obsolete")),
                "replaced_by": _clean(u.get("replaced_by")),
                "keep_risk": _clean(u.get("keep_risk")),
                "action": "delete",
                "source_chunk": ch["id"],
            })

    # Give functions newly discovered by S1 stable ids so S2/S3 can reference them.
    next_num = len(funcs) + 1
    id_to_key: dict[str, str] = {}
    for key in new_order:
        while f"F{next_num}" in allowed_ids:
            next_num += 1
        nid = f"F{next_num}"
        next_num += 1
        allowed_ids.add(nid)
        id_to_key[nid] = key
        entry = confirmed.get(key, {})
        where = [cb["where"] for cb in entry.get("code_blocks", [])]
        funcs.append({
            "id": nid,
            "name": new_names.get(key, ""),
            "purpose": entry.get("purpose", ""),
            "where": where,
        })

    for f in funcs:
        if f["id"] not in id_to_key:
            id_to_key[f["id"]] = f["id"]

    # One follow-up confirmation for any function that no chunk confirmed.
    missing_ids = [
        f["id"] for f in funcs
        if not (confirmed.get(id_to_key[f["id"]], {}).get("responsibility") or "").strip()
    ]
    if missing_ids:
        items = []
        by_id = {f["id"]: f for f in funcs}
        for fid in missing_ids:
            f = by_id[fid]
            locs = list(f.get("where") or [])
            src = "\n".join(filter(None, [snippet(sources, w, 60) for w in locs[:2]]))
            items.append({
                "id": fid, "name": f.get("name", ""), "purpose": f.get("purpose", ""),
                "where": locs, "source": src,
            })

        def validate_missing(data: dict, allowed=set(missing_ids)) -> list[str]:
            errs: list[str] = []
            if not isinstance(data, dict) or not isinstance(data.get("functions"), list):
                return ["functions 必须是数组"]
            for i, f in enumerate(data["functions"]):
                if not isinstance(f, dict):
                    errs.append(f"functions[{i}] 不是对象")
                    continue
                fid = _clean(f.get("id"))
                if fid not in allowed:
                    errs.append(f"functions[{i}].id 不在遗漏清单中: {fid}")
                if not _clean(f.get("responsibility")) or not _clean(f.get("purpose")):
                    errs.append(f"functions[{i}] 缺 responsibility/purpose")
            return errs

        data = ask_valid(
            client, _MISSING_SYSTEM, "遗漏功能清单（JSON）：\n" + json.dumps(items, ensure_ascii=False, indent=1),
            tag="missing-confirm", raw_dir=raw_dir, stage="s1",
            validate=validate_missing, max_tokens=8000,
        )
        for f in data.get("functions", []):
            if isinstance(f, dict) and _clean(f.get("id")) in missing_ids:
                _merge_fields(slot(id_to_key[_clean(f["id"])]), f)

    uncovered_functions = [
        f["id"] for f in funcs
        if not (confirmed.get(id_to_key[f["id"]], {}).get("responsibility") or "").strip()
    ]
    uncovered_files: set[str] = set()
    for f in funcs:
        if f["id"] in uncovered_functions:
            for w in f.get("where", []):
                p, _, _ = parse_loc(w)
                if p:
                    uncovered_files.add(p)
            for cb in confirmed.get(id_to_key[f["id"]], {}).get("code_blocks", []):
                p, _, _ = parse_loc(cb.get("where", ""))
                if p:
                    uncovered_files.add(p)

    merged_functions: list[dict] = []
    for f in funcs:
        fid = f["id"]
        conf = confirmed.get(id_to_key[fid], {})
        blocks = conf.get("code_blocks") or [
            {"where": w, "does": f.get("purpose", "")} for w in f.get("where", [])
        ]
        where = [w for w in f.get("where", []) if w]
        if not where:
            where = [cb["where"] for cb in blocks if cb.get("where")]
        status = "uncovered" if fid in uncovered_functions else conf.get("status", "active")
        merged_functions.append({
            "id": fid,
            "name": f["name"],
            "where": where,
            "responsibility": conf.get("responsibility") or f.get("purpose", ""),
            "purpose": conf.get("purpose") or f.get("purpose", ""),
            "code_blocks": blocks,
            "relations": conf.get("relations", []),
            "status": status,
        })

    seen: set[tuple[str, str]] = set()
    useless: list[dict] = []
    for u in useless_raw:
        key = (u["name"].lower(), u["where"])
        if key in seen:
            continue
        seen.add(key)
        item = dict(u)
        item["id"] = f"U{len(useless) + 1}"
        useless.append(item)

    return {
        "functions": merged_functions,
        "useless": useless,
        "uncovered_functions": uncovered_functions,
        "uncovered_files": sorted(uncovered_files),
        "static_candidates": candidates,
    }


def markdown(data: dict) -> str:
    lines = ["# S1 功能理解与无用功能清单", "", "## 功能确认"]
    for f in data.get("functions", []):
        lines.append(f"- **{f['id']} {f['name']}** [{f.get('status', 'active')}]：{f.get('responsibility', '')}")
        lines.append(f"  - 目的：{f.get('purpose', '')}")
        for cb in f.get("code_blocks", []):
            lines.append(f"  - 代码块 `{cb.get('where', '')}`：{cb.get('does', '')}")
        if f.get("relations"):
            lines.append("  - 联系：" + "；".join(f["relations"]))
    if data.get("uncovered_functions"):
        lines.append("\n## 未覆盖功能（禁止作为修改目标）")
        lines.append(", ".join(data["uncovered_functions"]))
    lines.append("\n## 无用功能（待 S3 给删除方案）")
    if not data.get("useless"):
        lines.append("（无）")
    for u in data.get("useless", []):
        lines.append(f"- **{u['id']} {u['name']}** @ `{u['where']}`")
        lines.append(f"  - 原来意义：{u['former_purpose']}")
        lines.append(f"  - 为什么失效：{u['why_obsolete']}")
        lines.append(f"  - 替代：{u['replaced_by']}")
        lines.append(f"  - 保留风险：{u['keep_risk']}")
    return "\n".join(lines) + "\n"
