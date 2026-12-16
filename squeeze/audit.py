"""S1 LLM step: for each mapped function, write its contract and call path, then verdict.

One call per chunk sees the S0 function list + that chunk's source; the model may add
functions missed by S0. Verdicts are active / superseded / unwired; only the latter two may
be listed as useless. Missing confirmations get one follow-up ask; still missing are
recorded as uncovered. Anchors: squeeze-v3-design.md §3.2.
"""

from __future__ import annotations

import json
from pathlib import Path

from squeeze import k as kmod, llm, prep, probe
from squeeze.v3util import REVIEW_METHOD, ask_valid, parse_loc, snippet

_VERDICTS = {"active", "superseded", "unwired"}

_SYSTEM = """你在核对一个 Python 项目的功能清单：清单里列出的每一项，是否真的在一次完整运行里被执行、起作用。下面给你其中一个源码分块（真实行号）。
对每个功能 id 给出：
- contract：它应尽的职责（触发时机、输入、产出、消费方）。
- call_path：从程序入口到它的调用路径（file:line），产出由谁使用；找不到写 none 并说明原因。
- verdict：active | superseded | unwired（定义见审查方法）；superseded 时填 replaced_by（接管者 file:line）。
- code_blocks：本块内它的位置与作用（where、does）。
- relations：与其他功能的联系。
分块里有清单遗漏的功能可新增（id 留空，给 name、purpose、contract、call_path、verdict、code_blocks）。
useless：只收 verdict 为 superseded 或 unwired 的功能：name、where、contract、verdict、replaced_by（没有写 none）、evidence（file:line）。
如果输入末尾附了【程序静态候选】，它只是线索：可能通过动态入口、注册表或字符串被调用，必须在调用链上确认；确认已失效才写进 useless。
只依据给定代码，不猜。没有就给空数组。只输出 JSON：
{"functions":[{"id":"F1","name":"","contract":"","call_path":"","verdict":"active","replaced_by":"","code_blocks":[{"where":"path:10-40","does":"..."}],"relations":["..."]}],
 "useless":[{"name":"...","where":"path:70-98","contract":"...","verdict":"superseded","replaced_by":"file.py:120 或 none","evidence":"file.py:118"}]}
""" + "\n" + REVIEW_METHOD

_MISSING_SYSTEM = """下面列出上一轮未确认的功能（含名称、purpose 与源码摘录）。请对每个功能 id 返回一条确认：
contract（应尽的职责：触发时机、输入、产出、消费方）、call_path（入口到它的调用路径，找不到写 none 并说明）、verdict（active | superseded | unwired）、replaced_by（没有写 none）、code_blocks（where、does）、relations。
只使用给定功能 id，只依据给定材料。只输出 JSON：
{"functions":[{"id":"F1","contract":"...","call_path":"...","verdict":"active","replaced_by":"none","code_blocks":[{"where":"path:10-40","does":"..."}],"relations":["..."]}]}"""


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
        "\n\n【程序静态候选】以下符号/文件在静态扫描里没有任何调用点（零引用/纯转发/整文件无人引用）。"
        "只是线索，可能被动态入口、注册表或字符串调用，必须结合调用关系自行确认；"
        "确认已失效就写进 useless，不确定就不要报：\n" + "\n".join(rows[:30])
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
        if not _clean(f.get("contract")):
            errs.append(f"functions[{i}] 缺 contract")
        if not _clean(f.get("call_path")):
            errs.append(f"functions[{i}] 缺 call_path")
        if _clean(f.get("verdict")).lower() not in _VERDICTS:
            errs.append(f"functions[{i}].verdict 必须是 active|superseded|unwired")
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
        for key in ("name", "where", "contract", "replaced_by", "evidence"):
            if not _clean(u.get(key)):
                errs.append(f"useless[{i}] 缺 {key}")
        if _clean(u.get("verdict")).lower() not in ("superseded", "unwired"):
            errs.append(f"useless[{i}].verdict 必须是 superseded 或 unwired")
        where = _clean(u.get("where"))
        if where:
            p, _, _ = parse_loc(where)
            if p not in sources:
                errs.append(f"useless[{i}].where 指向不存在的文件: {where}")
    return errs


def _merge_fields(entry: dict, f: dict) -> None:
    for key in ("contract", "call_path", "replaced_by", "purpose"):
        val = _clean(f.get(key))
        if val:
            entry[key] = val
    verdict = _clean(f.get("verdict")).lower()
    if verdict in _VERDICTS:
        entry["verdict"] = verdict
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
            "contract": "", "call_path": "", "verdict": "active", "replaced_by": "",
            "purpose": "", "code_blocks": [], "relations": [],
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
                "contract": _clean(u.get("contract")),
                "verdict": _clean(u.get("verdict")).lower(),
                "replaced_by": _clean(u.get("replaced_by")),
                "evidence": _clean(u.get("evidence")),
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
        if not (confirmed.get(id_to_key[f["id"]], {}).get("contract") or "").strip()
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
                if not _clean(f.get("contract")) or not _clean(f.get("call_path")):
                    errs.append(f"functions[{i}] 缺 contract/call_path")
                if _clean(f.get("verdict")).lower() not in _VERDICTS:
                    errs.append(f"functions[{i}].verdict 必须是 active|superseded|unwired")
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
        if not (confirmed.get(id_to_key[f["id"]], {}).get("contract") or "").strip()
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
        verdict = conf.get("verdict", "active")
        status = "uncovered" if fid in uncovered_functions else verdict
        merged_functions.append({
            "id": fid,
            "name": f["name"],
            "where": where,
            "purpose": f.get("purpose") or conf.get("purpose", ""),
            "contract": conf.get("contract", ""),
            "call_path": conf.get("call_path", ""),
            "verdict": verdict,
            "replaced_by": conf.get("replaced_by", ""),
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
    lines = ["# S1 功能核对与无用功能清单", "", "## 功能核对"]
    for f in data.get("functions", []):
        lines.append(f"- **{f['id']} {f['name']}** [{f.get('status', 'active')}]：{f.get('contract', '')}")
        lines.append(f"  - 用途：{f.get('purpose', '')}")
        lines.append(f"  - 调用路径：{f.get('call_path', '')}")
        if f.get("replaced_by") and str(f["replaced_by"]).strip().lower() != "none":
            lines.append(f"  - 接管者：{f['replaced_by']}")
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
        lines.append(f"- **{u['id']} {u['name']}** @ `{u['where']}` [{u.get('verdict', '')}]")
        lines.append(f"  - 原本职责：{u.get('contract', '')}")
        lines.append(f"  - 接管者：{u.get('replaced_by', '')}")
        lines.append(f"  - 证据：{u.get('evidence', '')}")
    return "\n".join(lines) + "\n"
