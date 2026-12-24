"""S1 LLM step: for each mapped function, write its contract and call path, then verdict.

One call per chunk sees the S0 function list + that chunk's source; the model may add
functions missed by S0. Verdicts are active / superseded / unwired; superseded/unwired go
to `useless`; active-but-low-value functions go to `low_value` with a delete/rewrite/merge
advice. After the chunk pass, symbols no function claims get one follow-up ask; leftovers
are recorded as uncovered. Anchors: squeeze-v3-design.md §3.2.
"""

from __future__ import annotations

import json
from pathlib import Path

from squeeze import k as kmod, llm, prep, probe
from squeeze.v3util import REVIEW_METHOD, ask_valid, first_loc, loc_list, num_lines, parse_loc, snippet

_VERDICTS = {"active", "superseded", "unwired"}
_LOW_ACTIONS = {"delete", "rewrite", "merge"}
_ACTION_ALIASES = {
    "delete": "delete", "删除": "delete", "删": "delete",
    "rewrite": "rewrite", "改写": "rewrite", "重写": "rewrite", "修改": "rewrite",
    "merge": "merge", "合并": "merge",
}
_VERDICT_ALIASES = {
    "active": "active", "在用": "active", "启用": "active", "有效": "active",
    "superseded": "superseded", "被取代": "superseded", "已取代": "superseded",
    "unwired": "unwired", "未接线": "unwired", "未使用": "unwired", "不可达": "unwired", "闲置": "unwired",
}


def _clean(s: str) -> str:
    return str(s or "").strip()


def _norm_action(value) -> str:
    s = _clean(value).lower()
    if s in _ACTION_ALIASES:
        return _ACTION_ALIASES[s]
    for key, val in _ACTION_ALIASES.items():
        if key and key in s:
            return val
    return "rewrite"


def _norm_verdict(value) -> str:
    s = _clean(value).lower()
    if s in _VERDICT_ALIASES:
        return _VERDICT_ALIASES[s]
    for key, val in _VERDICT_ALIASES.items():
        if key and key in s:
            return val
    return s


def _norm_id(value, allowed_ids: set[str]) -> str:
    s = _clean(value)
    if s in allowed_ids:
        return s
    if s.upper() in allowed_ids:
        return s.upper()
    return s

_SYSTEM = """你在核对一个 Python 项目的功能清单：清单里列出的每一项，是否真的在一次完整运行里被执行、起作用。下面给你其中一个源码分块（真实行号）。
对每个功能 id 给出：
- contract：它应尽的职责（触发时机、输入、产出、消费方）。
- call_path：从程序入口到它的调用路径（file:line），产出由谁使用；找不到写 none 并说明原因。
- verdict：active | superseded | unwired（定义见审查方法）；superseded 时填 replaced_by（接管者 file:line）。
- code_blocks：本块内它的位置与作用（where、does）。
- relations：与其他功能的联系。
分块里有清单遗漏的功能可新增（id 留空，给 name、purpose、contract、call_path、verdict、code_blocks）。
useless：只收 verdict 为 superseded 或 unwired 的功能：name、where、contract、verdict、replaced_by（没有写 none）、evidence（file:line）。
low_value：在用但意义不大的功能（职责重复、仅做简单转发或格式转换、只为遗留路径服务、执行结果无人使用或判定恒真/与最终结果无关），每条：name、where、contract、why_low_value（事实依据）、action（delete | rewrite | merge 之一）、evidence（file:line）。拿不准或有独立对外作用的功能不要放进来。
如果输入末尾附了【程序静态候选】，它只是线索：可能通过动态入口、注册表或字符串被调用，必须在调用链上确认；确认已失效才写进 useless。
只依据给定代码，不猜。没有就给空数组。只输出 JSON：
{"functions":[{"id":"F1","name":"","contract":"","call_path":"","verdict":"active","replaced_by":"","code_blocks":[{"where":"path:10-40","does":"..."}],"relations":["..."]}],
 "useless":[{"name":"...","where":"path:70-98","contract":"...","verdict":"superseded","replaced_by":"file.py:120 或 none","evidence":"file.py:118"}],
 "low_value":[{"name":"...","where":"path:70-98","contract":"...","why_low_value":"...","action":"delete","evidence":"file.py:96"}]}
""" + "\n" + REVIEW_METHOD

_MISSING_SYSTEM = """下面列出上一轮未确认的功能（含名称、purpose 与源码摘录）。请对每个功能 id 返回一条确认：
contract（应尽的职责：触发时机、输入、产出、消费方）、call_path（入口到它的调用路径，找不到写 none 并说明）、verdict（active | superseded | unwired）、replaced_by（没有写 none）、code_blocks（where、does）、relations。
只使用给定功能 id，只依据给定材料。只输出 JSON：
{"functions":[{"id":"F1","contract":"...","call_path":"...","verdict":"active","replaced_by":"none","code_blocks":[{"where":"path:10-40","does":"..."}],"relations":["..."]}]}"""

_UNCLAIMED_SYSTEM = """下面列出功能清单没有覆盖到的代码符号（函数/方法，含位置与源码摘录，真实行号）。请把它们认领到已有功能，或新增功能：
- 已有功能能容纳它：返回该功能 id、code_blocks（where、does），并更新 contract、call_path、verdict、replaced_by（没有写 none）、relations。
- 都不能容纳：新增功能，id 留空，给 name、purpose、contract、call_path、verdict、code_blocks（覆盖该符号）。
- verdict：active | superseded | unwired（定义见审查方法）。
- 不要只为了清空清单而勉强归类；按代码事实给出职责与调用路径。
只依据给定材料，只输出 JSON：
{"functions":[{"id":"F1 或留空","name":"新增时必填","purpose":"","contract":"","call_path":"","verdict":"active","replaced_by":"none","code_blocks":[{"where":"path.py:10-20","does":"..."}],"relations":["..."]}]}
""" + "\n" + REVIEW_METHOD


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
        fid = _norm_id(f.get("id"), allowed_ids)
        if not _clean(f.get("contract")):
            errs.append(f"functions[{i}] 缺 contract")
        if not _clean(f.get("call_path")):
            errs.append(f"functions[{i}] 缺 call_path")
        if _norm_verdict(f.get("verdict")) not in _VERDICTS:
            errs.append(f"functions[{i}].verdict 必须是 active|superseded|unwired")
        cbs = f.get("code_blocks")
        if fid not in allowed_ids:
            if not _clean(f.get("name")):
                errs.append(f"functions[{i}] 新功能必须给 name（未知 id: {fid!r}）")
            if not isinstance(cbs, list) or not cbs:
                errs.append(f"functions[{i}] 新功能必须给非空 code_blocks")
        if isinstance(cbs, list):
            for j, cb in enumerate(cbs):
                if not isinstance(cb, dict):
                    continue
                for w in loc_list(cb.get("where")):
                    p, _, _ = parse_loc(w)
                    if p and p not in sources:
                        errs.append(f"functions[{i}].code_blocks[{j}] 指向不存在的文件: {w}")
    ul = data.get("useless")
    if not isinstance(ul, list):
        errs.append("useless 必须是数组")
        ul = []
    for i, u in enumerate(ul):
        if not isinstance(u, dict):
            errs.append(f"useless[{i}] 不是对象")
            continue
        for key in ("name", "where", "contract", "evidence"):
            if not _clean(u.get(key)):
                errs.append(f"useless[{i}] 缺 {key}")
        if _norm_verdict(u.get("verdict")) not in ("superseded", "unwired"):
            errs.append(f"useless[{i}].verdict 必须是 superseded 或 unwired")
        for where in loc_list(u.get("where")):
            p, _, _ = parse_loc(where)
            if p not in sources:
                errs.append(f"useless[{i}].where 指向不存在的文件: {where}")
    lv = data.get("low_value", [])
    if not isinstance(lv, list):
        errs.append("low_value 必须是数组")
        lv = []
    for i, u in enumerate(lv):
        if not isinstance(u, dict):
            errs.append(f"low_value[{i}] 不是对象")
            continue
        for key in ("name", "where", "contract", "why_low_value"):
            if not _clean(u.get(key)):
                errs.append(f"low_value[{i}] 缺 {key}")
        for where in loc_list(u.get("where")):
            p, _, _ = parse_loc(where)
            if p not in sources:
                errs.append(f"low_value[{i}].where 指向不存在的文件: {where}")
    return errs


def _merge_fields(entry: dict, f: dict) -> None:
    for key in ("contract", "call_path", "replaced_by", "purpose"):
        val = _clean(f.get(key))
        if val:
            entry[key] = val
    verdict = _norm_verdict(f.get("verdict"))
    if verdict in _VERDICTS:
        entry["verdict"] = verdict
    cbs = f.get("code_blocks")
    if isinstance(cbs, list):
        for cb in cbs:
            if not isinstance(cb, dict):
                continue
            for w in loc_list(cb.get("where")):
                entry["code_blocks"].append({"where": w, "does": _clean(cb.get("does"))})
    rels = f.get("relations")
    if isinstance(rels, str):
        rels = [rels]
    if isinstance(rels, list):
        entry["relations"].extend(str(x) for x in rels if str(x).strip())


def symbol_spans(sources: dict[str, str]) -> list[dict]:
    """Every top-level function and class method with its line span (program truth for coverage)."""
    out: list[dict] = []
    for path in sorted(sources):
        for s in prep._symbols(sources[path]):
            if s.get("kind") == "class":
                continue
            out.append({
                "path": path, "symbol": s["name"], "kind": s["kind"],
                "start": s["start"], "end": s["end"],
            })
    return out


def _covered_spans(entries: list[dict]) -> list[tuple[str, int, int]]:
    spans: list[tuple[str, int, int]] = []
    for f in entries:
        locs = loc_list(f.get("where"))
        for cb in f.get("code_blocks") or []:
            if isinstance(cb, dict):
                locs.extend(loc_list(cb.get("where")))
        for loc in locs:
            p, a, b = parse_loc(loc)
            if p and a > 0:
                spans.append((p, a, max(a, b)))
    return spans


def unclaimed_symbols(sources: dict[str, str], entries: list[dict]) -> list[dict]:
    """Symbols whose span does not overlap any function location or code block."""
    spans = _covered_spans(entries)
    return [
        s for s in symbol_spans(sources)
        if not any(p == s["path"] and a <= s["end"] and b >= s["start"] for p, a, b in spans)
    ]


def _unclaimed_items(symbols: list[dict], sources: dict[str, str], budget: int = 24000) -> list[dict]:
    items: list[dict] = []
    used = 0
    for s in symbols:
        lines = sources.get(s["path"], "").splitlines()
        seg = lines[s["start"] - 1 : min(s["end"], s["start"] + 29)]
        src = num_lines("\n".join(seg), s["start"])
        if s["end"] > s["start"] + 29:
            src += "\n...（符号较长，已截断）"
        if len(src) > 2200:
            src = src[:2200] + "\n...（已截断）"
        item = {
            "symbol": s["symbol"], "path": s["path"], "kind": s["kind"],
            "where": f"{s['path']}:{s['start']}-{s['end']}", "source": src,
        }
        size = len(json.dumps(item, ensure_ascii=False))
        if items and used + size > budget:
            break
        items.append(item)
        used += size
    return items


def _validate_unclaimed(data: dict, allowed_ids: set[str], sources: dict[str, str]) -> list[str]:
    errs: list[str] = []
    if not isinstance(data, dict):
        return ["顶层不是 JSON 对象"]
    fl = data.get("functions")
    if not isinstance(fl, list) or not fl:
        return ["functions 必须是非空数组"]
    for i, f in enumerate(fl):
        if not isinstance(f, dict):
            errs.append(f"functions[{i}] 不是对象")
            continue
        fid = _norm_id(f.get("id"), allowed_ids)
        if not fid and not _clean(f.get("name")):
            errs.append(f"functions[{i}] 必须给已有功能 id 或新功能 name")
        for key in ("contract", "call_path"):
            if not _clean(f.get(key)):
                errs.append(f"functions[{i}] 缺 {key}")
        if _norm_verdict(f.get("verdict")) not in _VERDICTS:
            errs.append(f"functions[{i}].verdict 必须是 active|superseded|unwired")
        cbs = f.get("code_blocks")
        if not isinstance(cbs, list) or not cbs:
            errs.append(f"functions[{i}] 必须给非空 code_blocks（覆盖认领的符号）")
            continue
        for j, cb in enumerate(cbs):
            if not isinstance(cb, dict) or not loc_list(cb.get("where")):
                errs.append(f"functions[{i}].code_blocks[{j}] 缺 where")
                continue
            for w in loc_list(cb.get("where")):
                p, _, _ = parse_loc(w)
                if p and p not in sources:
                    errs.append(f"functions[{i}].code_blocks[{j}] 指向不存在的文件: {w}")
    return errs


def build(
    client: llm.Client,
    harness_map: dict,
    chunks: list[dict],
    sources: dict[str, str],
    raw_dir: Path,
    entries: list[str] | None = None,
) -> dict:
    """Run S1 over all chunks, claim uncovered symbols, allow new functions, confirm missing ones once."""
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
    low_value_raw: list[dict] = []

    def slot(key: str) -> dict:
        return confirmed.setdefault(key, {
            "contract": "", "call_path": "", "verdict": "active", "replaced_by": "",
            "purpose": "", "code_blocks": [], "relations": [],
        })

    def absorb(f: dict) -> None:
        fid = _norm_id(f.get("id"), allowed_ids)
        if fid in allowed_ids:
            key = fid
        else:
            name = _clean(f.get("name"))
            if not name:
                return
            key = f"new:{name}"
            new_names[key] = name
            if key not in new_order:
                new_order.append(key)
        _merge_fields(slot(key), f)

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
            stage="s1", validate=lambda d: _validate_chunk(d, allowed_ids, sources), max_tokens=14000,
        )
        for f in data.get("functions", []):
            if isinstance(f, dict):
                absorb(f)
        for u in data.get("useless", []):
            if not isinstance(u, dict):
                continue
            useless_raw.append({
                "name": _clean(u.get("name")),
                "where": first_loc(u.get("where")),
                "contract": _clean(u.get("contract")),
                "verdict": _norm_verdict(u.get("verdict")),
                "replaced_by": _clean(u.get("replaced_by")) or "none",
                "evidence": _clean(u.get("evidence")) or first_loc(u.get("where")),
                "source_chunk": ch["id"],
            })
        for u in data.get("low_value", []):
            if not isinstance(u, dict):
                continue
            low_value_raw.append({
                "name": _clean(u.get("name")),
                "where": first_loc(u.get("where")),
                "contract": _clean(u.get("contract")),
                "why_low_value": _clean(u.get("why_low_value")),
                "action": _norm_action(u.get("action")),
                "evidence": _clean(u.get("evidence")) or first_loc(u.get("where")),
                "source_chunk": ch["id"],
            })

    # Program check: every function/method in the sources must be claimed by some function card.
    def provisional_entries() -> list[dict]:
        rows: list[dict] = []
        for f in funcs:
            conf = confirmed.get(f["id"], {})
            locs = loc_list(f.get("where")) + [
                w for cb in conf.get("code_blocks", []) for w in loc_list(cb.get("where"))
            ]
            rows.append({"where": locs})
        for key in new_order:
            rows.append({
                "where": [
                    w for cb in confirmed.get(key, {}).get("code_blocks", []) for w in loc_list(cb.get("where"))
                ]
            })
        rows.extend({"where": loc_list(u.get("where"))} for u in low_value_raw)
        return rows

    unclaimed = unclaimed_symbols(sources, provisional_entries())
    if unclaimed:
        items = _unclaimed_items(unclaimed, sources)
        if items:
            user = (
                "未覆盖符号清单（JSON）：\n"
                + json.dumps(items, ensure_ascii=False, indent=1)
                + "\n\n请逐个认领：已有功能能容纳就返回其 id，否则新增功能（id 留空），并给出覆盖该符号的 code_blocks。只输出 JSON。"
            )
            try:
                data = ask_valid(
                    client, _UNCLAIMED_SYSTEM, user, tag="unclaimed-claim", raw_dir=raw_dir,
                    stage="s1", validate=lambda d: _validate_unclaimed(d, allowed_ids, sources),
                    max_tokens=12000,
                )
                for f in data.get("functions", []):
                    if isinstance(f, dict):
                        absorb(f)
            except Exception:  # noqa: BLE001 - a coverage gap is recorded, never fatal
                pass
        unclaimed = unclaimed_symbols(sources, provisional_entries())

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
            locs = loc_list(f.get("where"))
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
            for w in loc_list(f.get("where")):
                p, _, _ = parse_loc(w)
                if p:
                    uncovered_files.add(p)
            for cb in confirmed.get(id_to_key[f["id"]], {}).get("code_blocks", []):
                p, _, _ = parse_loc(cb.get("where", ""))
                if p:
                    uncovered_files.add(p)

    seen_lv: set[tuple[str, str]] = set()
    low_value: list[dict] = []
    useless_places = {_clean(u["where"]) for u in useless_raw}
    for u in low_value_raw:
        key = (u["name"].lower(), u["where"])
        if key in seen_lv or u["where"] in useless_places:
            continue
        seen_lv.add(key)
        low_value.append(u)

    merged_functions: list[dict] = []
    for f in funcs:
        fid = f["id"]
        conf = confirmed.get(id_to_key[fid], {})
        where = loc_list(f.get("where"))
        blocks = conf.get("code_blocks") or [
            {"where": w, "does": f.get("purpose", "")} for w in where
        ]
        if not where:
            where = [w for cb in blocks for w in loc_list(cb.get("where"))]
        verdict = _norm_verdict(conf.get("verdict")) or "active"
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

    # Mark function cards that overlap a low-value entry so S2 skips them (handled once in S3).
    lv_spans = []
    for u in low_value:
        p, a, b = parse_loc(u["where"])
        if p and a > 0:
            lv_spans.append((p, a, max(a, b), u["action"]))
    for f in merged_functions:
        hit_action = None
        for p, a, b in _covered_spans([f]):
            for lp, la, lb, action in lv_spans:
                if lp == p and a <= lb and b >= la:
                    hit_action = action
                    break
            if hit_action:
                break
        if hit_action:
            f["low_value"] = True
            f["low_value_action"] = hit_action

    seen: set[tuple[str, str]] = set()
    useless: list[dict] = []
    for u in useless_raw:
        key = (u["name"].lower(), u["where"])
        if key in seen:
            continue
        seen.add(key)
        item = dict(u)
        item["kind"] = "useless_function"
        item["id"] = f"U{len(useless) + 1}"
        useless.append(item)
    low_items: list[dict] = []
    for i, u in enumerate(low_value):
        item = dict(u)
        item["kind"] = "low_value"
        item["verdict"] = "low_value"
        item["replaced_by"] = "none"
        item["id"] = f"U{len(useless) + i + 1}"
        low_items.append(item)

    return {
        "functions": merged_functions,
        "useless": useless,
        "low_value": low_items,
        "uncovered_functions": uncovered_functions,
        "uncovered_symbols": [
            {k: s[k] for k in ("path", "symbol", "kind", "start", "end")} for s in unclaimed
        ],
        "uncovered_files": sorted(uncovered_files),
        "static_candidates": candidates,
    }


def markdown(data: dict) -> str:
    lines = ["# S1 功能核对与无用功能清单", "", "## 功能核对"]
    for f in data.get("functions", []):
        tag = "low_value" if f.get("low_value") else f.get("status", "active")
        lines.append(f"- **{f['id']} {f['name']}** [{tag}]：{f.get('contract', '')}")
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
    if data.get("uncovered_symbols"):
        lines.append("\n## 未被功能认领的代码符号（禁止作为修改目标）")
        for s in data["uncovered_symbols"]:
            lines.append(f"- {s['path']}:{s['start']}-{s['end']} {s['symbol']} [{s['kind']}]")
    lines.append("\n## 无用功能（待 S3 给删除/改写方案）")
    if not data.get("useless"):
        lines.append("（无）")
    for u in data.get("useless", []):
        lines.append(f"- **{u['id']} {u['name']}** @ `{u['where']}` [{u.get('verdict', '')}]")
        lines.append(f"  - 原本职责：{u.get('contract', '')}")
        lines.append(f"  - 接管者：{u.get('replaced_by', '')}")
        lines.append(f"  - 证据：{u.get('evidence', '')}")
    lines.append("\n## 低价值功能（待 S3 按建议修改或删除）")
    if not data.get("low_value"):
        lines.append("（无）")
    for u in data.get("low_value", []):
        lines.append(f"- **{u['id']} {u['name']}** @ `{u['where']}` [建议 {u.get('action', '')}]")
        lines.append(f"  - 原本职责：{u.get('contract', '')}")
        lines.append(f"  - 为什么意义不大：{u.get('why_low_value', '')}")
        lines.append(f"  - 证据：{u.get('evidence', '')}")
    return "\n".join(lines) + "\n"
