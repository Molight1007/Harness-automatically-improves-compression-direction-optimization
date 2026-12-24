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
from squeeze.v3util import NOOP_KINDS, REVIEW_METHOD, StageError, as_int, ask_valid, context_for, is_int_like, loc_list, parse_loc, truthy

_SOL_TYPES = {"delete", "rewrite", "merge", "tool_or_flow"}
_TYPE_RULES = {
    "useless_function": {"delete", "rewrite"},
    "low_value": {"delete", "rewrite", "merge"},
    "inefficiency": {"rewrite", "merge", "tool_or_flow"},
    "noop": {"delete", "rewrite"},
}
_TYPE_ALIASES = {
    "delete": "delete", "删除": "delete", "删": "delete",
    "rewrite": "rewrite", "重写": "rewrite", "改写": "rewrite", "修改": "rewrite",
    "merge": "merge", "合并": "merge",
    "tool_or_flow": "tool_or_flow", "tool": "tool_or_flow", "flow": "tool_or_flow",
    "工具": "tool_or_flow", "流程": "tool_or_flow",
}
_GAIN_KINDS = {"code", "token", "time", "resource", "none"}
_GAIN_KIND_ALIASES = {
    "code": "code", "line": "code", "lines": "code", "代码": "code", "行数": "code",
    "token": "token", "tokens": "token", "tok": "token", "上下文": "token",
    "time": "time", "latency": "time", "cpu": "time", "wall": "time", "时间": "time",
    "resource": "resource", "memory": "resource", "mem": "resource", "io": "resource",
    "process": "resource", "resource_save": "resource", "资源": "resource", "内存": "resource",
    "none": "none", "na": "none", "无": "none", "未知": "none",
}


def _norm_gain_kind(value) -> str:
    s = str(value or "").strip().lower()
    if s in _GAIN_KINDS:
        return s
    if s in _GAIN_KIND_ALIASES:
        return _GAIN_KIND_ALIASES[s]
    for key, val in _GAIN_KIND_ALIASES.items():
        if key and key in s:
            return val
    return ""


def _norm_sol_type(value) -> str:
    s = str(value or "").strip().lower()
    if s in _TYPE_ALIASES:
        return _TYPE_ALIASES[s]
    for key, val in _TYPE_ALIASES.items():
        if key and key in s:
            return val
    return s

_SYSTEM = """你在为一个 Python 项目出修改方案。下面给出全部问题索引（只用于避免跨问题冲突）和本批要处理的问题（U*：无用或低价值功能；I*：空耗或浪费；R*：S1/S2 未报问题、留作第二段高强度压缩的整块，规则见末尾专门说明）及所在函数全文与调用点源码。
每个问题二选一：
1. 能改：写进 solutions：
   - problem_id、type（delete | rewrite | merge | tool_or_flow）
   - targets：要改的位置数组，每项 {"path":"...","symbol":"...","start":0,"end":0}；新建文件加 "new":true（symbol 可空，start/end 为 0）
   - change：改什么、怎么改；流程改动写清改哪个函数、改动前后的执行差异
   - contract：改动前后该功能对调用方提供的信息与产出保持一致，写明依据
   - why_it_works：为什么能解决问题、为什么不破坏功能
   - generalization：为什么这是通用机制、与具体仓库/题目/语言无关
   - risk：风险；revert_if：什么情况下回退
2. 确实无法在当前仓库内通过改代码解决：写进 design_flaws：problem_id、where、symptom、root_cause、consequence、evidence（file:line）、suggestion、why_not_auto（缺什么：外部接口/数据/设施）。
规则：
- 每条问题只能出现在 solutions 或 design_flaws 之一；能在当前仓库内改代码解决，就必须写 solutions。
- type 须与问题类型对应：无用功能（useless_function）只能 delete|rewrite；若问题带 card_disposition（这是 S2 对整张功能卡的处置：delete=整卡无用可整体删除，rewrite=卡片其余部分仍在使用或仍有价值、整卡保留并改写），它只说明卡片去留，不约束本条问题的方案类型；本条无用函数自身若没有调用点，方案应为 delete。低价值（low_value）只能 delete|rewrite|merge（按其 action 建议优先）；空耗或浪费（inefficiency）只能 rewrite|merge|tool_or_flow；判定恒真或结果无关（noop）只能 delete|rewrite；第二段剩余块（residual，R*）delete|rewrite|merge|tool_or_flow 均可用。
- 删除仍被调用的代码时，把调用点一并列入 targets（先替换、后删除）。
- 改写提示词文字时：保留原提示词里的 `<标签>`、`{占位符}`、全大写常量词和“必须 / 不得 / 确保 / 验证”类约束句，只压冗余描述。
- 新实现取代旧实现时在原位替换，不并存两套等价实现。
- 每个 solution 额外给 gain_est：gain_kind 必填（code | token | time | resource | none），再填 k_save（预计净省代码行，正数=代码变少；改写变短填正数、变长填负数）、t_save_frac（每任务 token 节省比例，−1 到 1；负数表示更费）、l_save_frac（每任务时间节省比例，−1 到 1；负数表示更慢）、basis（一句话说明怎么估的）。按改动实际省下的东西选 gain_kind：少代码行→code；少发请求或少传上下文→token；少等待或少计算→time；省内存、少复制、少读写磁盘、少起子进程、少重复初始化等折算不成前三样的→resource；确实只有可读性或正确性、没有任何可测节省→none。除 none 外必须给出正数估计：resource 类要折算成等效的 l_save_frac 或 t_save_frac（例如“每轮少一次全量字符串构造，约占单步 CPU 的 0.2%，填 0.002”），不能因为“不是行/token/时间”就填 0；估计可以保守，但不能用 0 代替没把握。
- 新工具放 tools/<name>.py，提供 tool_info()（返回含 name/description/input_schema 的 dict）和 tool_function(...)；tools/__init__.py 自动发现模块，不要改注册表；不引入新依赖。
- 不得改变计算与判定的结果，不得减少对外返回的信息。
只输出 JSON：
{"solutions":[{"problem_id":"U1","type":"delete","targets":[{"path":"path.py","symbol":"fn","start":70,"end":98}],"change":"...","contract":"...","why_it_works":"...","generalization":"...","risk":"...","revert_if":"...","gain_est":{"gain_kind":"code","k_save":28,"t_save_frac":0.0,"l_save_frac":0.0,"basis":"该函数零调用，删除不影响执行"}}],
 "design_flaws":[{"problem_id":"I7","where":"path.py:120","symptom":"...","root_cause":"...","consequence":"...","evidence":"path.py:120","suggestion":"...","why_not_auto":"..."}]}
""" + "\n" + REVIEW_METHOD

_CONVERT_ADDON = """这一批问题上一轮被记为 design_flaw，但已经给出可执行的 suggestion。
只要能在当前仓库内通过改代码解决，就必须给出 solutions；不要因为改动跨函数、需要看多处代码或缺少运行时数据就退回 design_flaw。
确实需要仓库外部接口/协议、新数据或新基础设施时，才保留 design_flaw 并填写 why_not_auto。"""

_RESIDUAL_ADDON = """本批包含第二段问题 R*：S1/S2 没有在这些功能块里发现问题，但为了达到更高的总压缩率，需要在这些块内做高强度压缩（预期可能压坏，压坏的数据也要）。
- 从整块全部代码出发，尽量压缩代码量：合并重复逻辑、删多余分支与中间层、用更短写法、删去不必要或不可达的实现；可以较激进，但要在 risk / revert_if 写清什么情况下必须回退。
- targets 必须是块内具体的文件与行区间（symbol 可写函数/类名）；类型 rewrite / merge / tool_or_flow / delete 均可用（整块可删时给 delete）。
- change/contract/why_it_works/generalization 仍要写；contract 写清改动前后对外接口与行为是否一致，若故意改变行为也写明。
- gain_est 规则不变（gain_kind 必填，除 none 外给正数估计）。
- 目标是压缩代码量，不是找 bug；不要因为“没发现具体缺陷”就留空或写 design_flaw，必须给出一个具体的压缩方案。"""


def _card_for_where(where: str, cards: list[dict]) -> dict:
    """Function card whose own where/code_blocks overlaps the given location (best overlap)."""
    path, a, b = parse_loc(where)
    if not path:
        return {}
    best, best_n = {}, 0
    for f in cards:
        if not isinstance(f, dict):
            continue
        locs = list(loc_list(f.get("where")))
        for cb in f.get("code_blocks") or []:
            if isinstance(cb, dict):
                locs.extend(loc_list(cb.get("where")))
        n = 0
        for loc in locs:
            p, s, e = parse_loc(loc)
            if p == path and a > 0:
                n += max(0, min(b, max(s, e)) - max(a, s) + 1)
        if n > best_n:
            best, best_n = f, n
    return best


def _problem_scores(findings: dict | None) -> dict[str, dict]:
    out: dict[str, dict] = {}
    fs = (findings or {}).get("function_scores")
    if isinstance(fs, dict):
        for fid, v in fs.items():
            if isinstance(v, dict) and v.get("impl_score") is not None:
                out[str(fid)] = v
    for it in (findings or {}).get("implementations") or []:
        if isinstance(it, dict) and it.get("function_id") and it.get("impl_score") is not None:
            out.setdefault(str(it["function_id"]), it)
    return out


def _problems(audit_data: dict, findings: dict, residuals: list[dict] | None = None) -> list[dict]:
    out: list[dict] = []
    cards_list = [f for f in audit_data.get("functions", []) if isinstance(f, dict)]
    cards = {
        str(f.get("id", "")): {
            "name": f.get("name", ""),
            "purpose": f.get("purpose", ""),
            "contract": f.get("contract", ""),
            "where": f.get("where", []),
        }
        for f in cards_list
    }
    scores = _problem_scores(findings)

    def card_score(card: dict) -> tuple[object, str]:
        s = scores.get(str(card.get("id") or ""), {})
        return s.get("impl_score"), str(s.get("disposition") or "").strip().lower()

    for u in audit_data.get("useless", []):
        card = _card_for_where(str(u.get("where") or ""), cards_list)
        sc, disp = card_score(card)
        item = {
            "problem_id": u["id"],
            "source": "S1",
            "kind": "useless_function",
            "name": u.get("name", ""),
            "where": u.get("where", ""),
            "contract": u.get("contract", ""),
            "verdict": u.get("verdict", ""),
            "replaced_by": u.get("replaced_by", ""),
            "evidence": u.get("evidence", ""),
        }
        if sc is not None:
            item["impl_score"] = sc
        if disp in ("delete", "rewrite"):
            item["card_disposition"] = disp
        out.append(item)
    for u in audit_data.get("low_value", []):
        out.append({
            "problem_id": u["id"],
            "source": "S1",
            "kind": "low_value",
            "name": u.get("name", ""),
            "where": u.get("where", ""),
            "contract": u.get("contract", ""),
            "verdict": "low_value",
            "why_low_value": u.get("why_low_value", ""),
            "action": u.get("action", ""),
            "evidence": u.get("evidence", ""),
        })
    for it in findings.get("inefficiencies", []):
        kind = str(it.get("kind") or "").lower()
        fid = str(it.get("function_id") or "")
        sc = scores.get(fid, {})
        out.append({
            "problem_id": it["id"],
            "source": "S2",
            "kind": "noop" if kind in NOOP_KINDS else "inefficiency",
            "function_id": fid,
            "function_card": cards.get(fid, {}),
            "impl_score": sc.get("impl_score"),
            "where": it.get("where", ""),
            "what": it.get("what", ""),
            "why": it.get("why", ""),
            "better": it.get("better", ""),
            "severity": it.get("severity", ""),
            "gain": it.get("gain", "unknown"),
        })
    for i, r in enumerate(residuals or [], 1):
        out.append({
            "problem_id": str(r.get("problem_id") or f"R{i}"),
            "source": "residual",
            "kind": "residual",
            "name": r.get("name", ""),
            "block_id": r.get("block_id", ""),
            "layer": r.get("layer", ""),
            "where": r.get("where", ""),
            "locs": list(r.get("locs") or []),
            "k_lines_nb": r.get("k_lines_nb", 0),
            "visible_tokens_est": r.get("visible_tokens_est", 0),
            "what": "无 S1/S2 问题记录的剩余块（第二段高强度压缩候选）",
            "evidence": "无 S1/S2 证据",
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
        targets.append({
            "path": raw_path,
            "symbol": str(t.get("symbol") or "").strip(),
            "start": as_int(t.get("start"), 0),
            "end": as_int(t.get("end"), 0),
            "new": truthy(t.get("new")),
        })
    return {
        "problem_id": str(s.get("problem_id") or "").strip(),
        "type": _norm_sol_type(s.get("type")),
        "targets": targets,
        "change": str(s.get("change") or "").strip(),
        "contract": str(s.get("contract") or "").strip(),
        "why_it_works": str(s.get("why_it_works") or "").strip(),
        "generalization": str(s.get("generalization") or "").strip(),
        "replaces": str(s.get("replaces") or "").strip(),
        "risk": str(s.get("risk") or "").strip(),
        "revert_if": str(s.get("revert_if") or "").strip(),
        "gain_est": _norm_gain(s.get("gain_est")),
    }


def _norm_gain(g) -> dict | None:
    """Normalize optional LLM gain estimate; missing fields are 0; fractions clamp to [-1, 1].

    gain_kind is kept as declared or derived (code/token/time/resource/none); negative
    t_save_frac/l_save_frac mean the rewrite costs more token/time (negative gain).
    """
    if not isinstance(g, dict):
        return None
    out = {"gain_kind": "", "k_save": as_int(g.get("k_save"), 0), "t_save_frac": 0.0,
           "l_save_frac": 0.0, "basis": str(g.get("basis") or "").strip(), "source": "llm_est"}
    for key in ("t_save_frac", "l_save_frac"):
        try:
            out[key] = max(-1.0, min(1.0, float(g.get(key) or 0)))
        except (TypeError, ValueError):
            out[key] = 0.0
    kind = _norm_gain_kind(g.get("gain_kind"))
    if not kind:
        if out["k_save"] > 0:
            kind = "code"
        elif max(out["t_save_frac"], out["l_save_frac"]) > 0:
            kind = "time" if out["l_save_frac"] >= out["t_save_frac"] else "token"
        else:
            kind = "none"
    out["gain_kind"] = kind
    return out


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


def _batch_validate(allowed, convert_flaws: bool = False):
    meta: dict[str, dict] = {}
    if isinstance(allowed, dict):
        for pid, v in allowed.items():
            meta[str(pid)] = v if isinstance(v, dict) else {"kind": str(v or "")}
    else:
        meta = {str(pid): {"kind": ""} for pid in (allowed or [])}
    allowed_ids = set(meta)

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
            if pid not in allowed_ids:
                errs.append(f"solutions[{i}].problem_id 不在本批问题中: {pid}")
            if pid in seen:
                errs.append(f"问题重复处理: {pid}")
            seen.add(pid)
            sol_type = _norm_sol_type(s.get("type"))
            info = meta.get(pid, {})
            kind = str(info.get("kind") or "")
            if sol_type not in _SOL_TYPES:
                errs.append(f"solutions[{i}].type 必须是 {'|'.join(sorted(_SOL_TYPES))}")
            elif kind in _TYPE_RULES and sol_type not in _TYPE_RULES[kind]:
                errs.append(
                    f"solutions[{i}]: {kind} 只能使用 "
                    f"{'|'.join(sorted(_TYPE_RULES[kind]))}，收到 {sol_type}"
                )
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
            for key in ("change", "contract", "why_it_works", "generalization"):
                if not str(s.get(key) or "").strip():
                    errs.append(f"solutions[{i}] 缺 {key}")
            ge = s.get("gain_est")
            if ge is not None:
                if not isinstance(ge, dict):
                    errs.append(f"solutions[{i}].gain_est 必须是对象")
                else:
                    if "k_save" in ge and not is_int_like(ge.get("k_save")):
                        errs.append(f"solutions[{i}].gain_est.k_save 必须是整数")
                    for fk in ("t_save_frac", "l_save_frac"):
                        if fk in ge:
                            try:
                                fv = float(ge.get(fk))
                            except (TypeError, ValueError):
                                errs.append(f"solutions[{i}].gain_est.{fk} 必须是 -1 到 1 的数")
                                continue
                            if not -1.0 <= fv <= 1.0:
                                errs.append(f"solutions[{i}].gain_est.{fk} 必须在 -1 到 1 之间")
                    gk_declared = str(ge.get("gain_kind") or "").strip()
                    if gk_declared and not _norm_gain_kind(gk_declared):
                        errs.append(
                            f"solutions[{i}].gain_est.gain_kind 必须是 code|token|time|resource|none"
                        )
                    else:
                        ng = _norm_gain(ge)
                        positive = (
                            ng["k_save"] > 0 or ng["t_save_frac"] > 0 or ng["l_save_frac"] > 0
                        )
                        if ng["gain_kind"] == "none" and positive:
                            errs.append(
                                f"solutions[{i}].gain_est: gain_kind=none 时收益数字必须为 0"
                            )
                        elif ng["gain_kind"] != "none" and not positive:
                            errs.append(
                                f"solutions[{i}].gain_est: gain_kind={ng['gain_kind']} 时必须给出正收益，"
                                "确无收益请填 none"
                            )
                        elif ng["gain_kind"] == "resource" and max(
                            ng["t_save_frac"], ng["l_save_frac"]
                        ) <= 0:
                            errs.append(
                                f"solutions[{i}].gain_est: resource 类须折算成等效的 t_save_frac 或 l_save_frac"
                            )
        for i, f in enumerate(flaws):
            if not isinstance(f, dict):
                errs.append(f"design_flaws[{i}] 不是对象")
                continue
            pid = str(f.get("problem_id") or "").strip()
            if pid not in allowed_ids:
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
    allowed = {
        p["problem_id"]: {"kind": str(p.get("kind") or "")}
        for p in problems
    }
    snippets = []
    for p in problems:
        where = p.get("where", "")
        locs = loc_list(p.get("locs") or where)
        seen: set[str] = set()
        ctx: list[str] = []
        total = 0
        for loc in locs[:10]:
            if loc in seen:
                continue
            seen.add(loc)
            sn = context_for(sources, loc, radius=60)
            if not sn or total + len(sn) > 18000:
                continue
            ctx.append(sn)
            total += len(sn)
        snippets.append(
            f"【问题 {p['problem_id']}】\n" + json.dumps(p, ensure_ascii=False, indent=1)
            + ("\n" + "\n".join(ctx) if ctx else "")
        )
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
    system = _SYSTEM
    if convert_flaws:
        system += "\n\n" + _CONVERT_ADDON
    if any(str(p.get("kind") or "") == "residual" for p in problems):
        system += "\n\n" + _RESIDUAL_ADDON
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
    residuals: list[dict] | None = None,
) -> dict:
    """Run S3 batches until every problem has a solution or a recorded design flaw.

    residuals (stage-two blocks without any issue) are appended after S1/S2 problems and
    answered under the high-compression addon; every problem still needs a solution or flaw.
    """
    problems = _problems(audit_data, findings, residuals)
    if not problems:
        return {"solutions": [], "design_flaws": []}
    all_brief = "\n".join(
        f"- {p['problem_id']} | {p.get('where', '')} | "
        + str(p.get("what") or p.get("name") or "")[:120]
        for p in problems
    )

    solutions: dict[str, dict] = {}
    flaws: dict[str, dict] = {}

    def auto_flaw(p: dict, symptom: str, detail: str = "") -> dict:
        return {
            "problem_id": p["problem_id"],
            "where": p.get("where", ""),
            "symptom": symptom,
            "root_cause": detail or "模型未返回可用方案",
            "consequence": "该问题没有被处理，仍然留在当前代码中",
            "evidence": p.get("evidence", p.get("where", "")),
            "suggestion": "",
            "why_not_auto": "自动补记（非模型判定）",
            "auto": True,
        }

    for bi in range(0, len(problems), batch_size):
        batch = problems[bi : bi + batch_size]
        try:
            sols, fls = _ask_batch(
                client, batch, sources, raw_dir, tag=f"b{bi // batch_size + 1}",
                hints=hints, all_brief=all_brief,
            )
        except StageError as exc:
            for p in batch:
                flaws[p["problem_id"]] = auto_flaw(p, "S3 批次调用失败，未给出方案", str(exc))
            continue
        for s in sols:
            item = _normalize_solution(s)
            solutions.setdefault(item["problem_id"], item)
        for f in fls:
            item = _normalize_flaw(f)
            flaws.setdefault(item["problem_id"], item)

    missing = [p for p in problems if p["problem_id"] not in solutions and p["problem_id"] not in flaws]
    if missing:
        try:
            sols, fls = _ask_batch(
                client, missing, sources, raw_dir, tag="missing", hints=hints, missing_only=True,
                all_brief=all_brief,
            )
        except StageError as exc:
            sols, fls = [], []
            for p in missing:
                flaws[p["problem_id"]] = auto_flaw(p, "S3 补问调用失败，未给出方案", str(exc))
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
        flaws[p["problem_id"]] = auto_flaw(p, "S3 未给出该问题的方案", "模型漏答（补问后仍缺失），程序补记")

    by_id = {p["problem_id"]: p for p in problems}
    convertible = [
        by_id[pid] for pid, f in flaws.items()
        if pid in by_id and str(f.get("suggestion") or "").strip()
    ]
    if convertible:
        try:
            sols, fls = _ask_batch(
                client, convertible, sources, raw_dir, tag="flaw2sol", hints=hints,
                all_brief=all_brief, convert_flaws=True,
            )
        except StageError:
            sols, fls = [], []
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


_PHASE = {"rewrite": 0, "merge": 0, "tool_or_flow": 0, "delete": 1}


def targets_overlap(a: dict, b: dict) -> bool:
    """True when two targets share a file and overlap by symbol name or line range."""
    if a.get("path") != b.get("path"):
        return False
    if a.get("new") or b.get("new"):
        return True
    sa, sb = str(a.get("symbol") or "").strip(), str(b.get("symbol") or "").strip()
    if sa and sb and sa == sb:
        return True
    try:
        a1, a2 = int(a.get("start") or 0), int(a.get("end") or 0)
        b1, b2 = int(b.get("start") or 0), int(b.get("end") or 0)
    except (TypeError, ValueError):
        return True
    if (not a1 and not a2) or (not b1 and not b2):
        return True
    a1 = a1 or a2
    b1 = b1 or b2
    return a1 <= max(b1, b2) and b1 <= max(a1, a2)


def plan_apply_order(solutions: list[dict]) -> list[dict]:
    """Rewrite/merge/flow first, delete last; a solution overlapping an earlier target is skipped."""
    indexed = list(enumerate(solutions))
    ordered = sorted(indexed, key=lambda x: (_PHASE.get(str(x[1].get("type") or "").lower(), 0), x[0]))
    accepted: list[dict] = []
    out: list[dict] = []
    for _, sol in ordered:
        item = dict(sol)
        conflict = ""
        for prev in accepted:
            if any(
                targets_overlap(ta, tb)
                for ta in (prev.get("targets") or [])
                for tb in (item.get("targets") or [])
            ):
                conflict = str(prev.get("problem_id") or "")
                break
        if conflict:
            item["_skip_reason"] = f"方案冲突：目标与 {conflict} 重叠"
        else:
            accepted.append(item)
        out.append(item)
    return out


def solutions_markdown(data: dict) -> str:
    lines = ["# S3 优化方案", ""]
    if not data.get("solutions"):
        lines.append("（没有可自动应用的方案）")
    for s in data.get("solutions", []):
        lines.append(f"## {s.get('problem_id', '')} [{s.get('type', '')}]")
        lines.append(f"- 改动：{s.get('change', '')}")
        if s.get("contract"):
            lines.append(f"- 职责与对外契约：{s['contract']}")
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
        ge = s.get("gain_est")
        if isinstance(ge, dict):
            lines.append(
                f"- 收益估计（{ge.get('gain_kind') or 'llm_est'}）：净省代码 {ge.get('k_save', 0)} 行，"
                f"token 节省 {float(ge.get('t_save_frac') or 0):+.0%}，"
                f"时间节省 {float(ge.get('l_save_frac') or 0):+.0%}"
                + (f"（{ge.get('basis', '')}）" if ge.get("basis") else "")
            )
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
