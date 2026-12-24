"""Issue-level evidence ranking for a v3 harness map (pure program, no model calls).

Priority is set by the LLM judgments (S1 verdict, S2 severity and impl_score):
score = tau * E * impl_weight / (1 + rho) + 0.05 * benefit, ranked tier-first by E.
Stage one covers S1/S2 issues; stage two adds candidate blocks without any issue as
residual items (E = 0.05, effect = max(block K share, block token share)), always ranked
after every stage-one issue. Anchors: docs/工具运行说明与伪代码_20261224.md §3.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

from squeeze import elements, k as kcount
from squeeze.v3util import NOOP_KINDS, loc_list, parse_loc

LAMBDA = 1.0
ACTION_WEIGHTS: dict[str, float] = {
    "delete": 1.0, "rewrite": 0.85, "merge": 1.0, "tool_or_flow": 1.0, "compress": 1.0,
}
BENEFIT_WEIGHT = 0.05   # coefficient of the effect score added to every item
RESIDUAL_E = 0.05       # no-evidence tier for stage-two residual blocks
GOALS = ("k", "cost", "mix")

RISK_WEIGHTS: dict[str, dict[str, float]] = {
    "L1": {"test": 0.20, "critical": 0.35, "contract": 0.15, "exposure": 0.10, "couple": 0.15, "nocover": 0.05},
    "L2": {"test": 0.10, "critical": 0.20, "contract": 0.30, "exposure": 0.20, "couple": 0.05, "nocover": 0.15},
    "L3": {"test": 0.10, "critical": 0.15, "contract": 0.35, "exposure": 0.25, "couple": 0.05, "nocover": 0.10},
    "L4": {"test": 0.20, "critical": 0.15, "contract": 0.25, "exposure": 0.15, "couple": 0.10, "nocover": 0.15},
    "L5": {"test": 0.25, "critical": 0.15, "contract": 0.10, "exposure": 0.15, "couple": 0.15, "nocover": 0.20},
    "L6": {"test": 0.30, "critical": 0.05, "contract": 0.05, "exposure": 0.05, "couple": 0.20, "nocover": 0.35},
}

EVIDENCE_WEIGHTS: dict[str, float] = {
    "hard": 1.00, "superseded": 0.90, "unreachable": 0.90, "unwired": 0.80, "low_value": 0.55,
}
SEVERITY_WEIGHTS: dict[str, float] = {"high": 1.00, "medium": 0.60, "low": 0.30}


def _clip(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def _read_tests_text(root: Path | None) -> str:
    if root is None:
        return ""
    out: list[str] = []
    for p in sorted(Path(root).rglob("*.py")):
        rel = p.relative_to(root).as_posix()
        if rel.startswith("tests/") or "/tests/" in rel:
            try:
                out.append(p.read_text(encoding="utf-8"))
            except (OSError, UnicodeDecodeError):
                continue
    return "\n".join(out)


def _atom_ranges(block: dict, by_id: dict[str, dict]) -> list[tuple[str, int, int]]:
    spans: list[tuple[str, int, int]] = []
    for x in block.get("atom_ids", []):
        a = by_id.get(x)
        if not a:
            continue
        for s, e in a.get("ranges", []):
            spans.append((a["path"], int(s), int(e)))
    return spans


def _overlap_lines(loc: str, spans: list[tuple[str, int, int]]) -> int:
    path, a, b = parse_loc(loc)
    if not path:
        return 0
    total = 0
    for p, s, e in spans:
        if p != path:
            continue
        if a <= 0:
            total += max(0, e - s + 1)
        else:
            total += max(0, min(b, e) - max(a, s) + 1)
    return total


def _leaf_names(block: dict, by_id: dict[str, dict]) -> set[str]:
    names: set[str] = set()
    for x in block.get("atom_ids", []):
        a = by_id.get(x)
        if not a:
            continue
        leaf = a["symbol"].rsplit(".", 1)[-1]
        if len(leaf) >= 3 and not leaf.startswith("<"):
            names.add(leaf)
    return names


def _risk(
    layer: str, features: dict, tests_text: str, names: set[str], max_mentions: int, max_refs: int
) -> tuple[float, dict]:
    r_test = 1.0 if any(re.search(rf"\b{re.escape(n)}\b", tests_text) for n in names) else 0.0
    r_critical = 1.0 if layer == "L1" else 0.0
    r_contract = 1.0 if layer == "L3" else 0.0
    m = int(features.get("static_mentions") or 0)
    r_exposure = min(1.0, math.log2(1 + m) / math.log2(1 + max_mentions)) if max_mentions > 0 else 0.0
    b = int(features.get("static_ref_blocks") or 0)
    r_couple = min(1.0, b / max_refs) if max_refs > 0 else 0.0
    r_nocover = 0.0 if r_test else 1.0
    parts = {"test": r_test, "critical": r_critical, "contract": r_contract,
             "exposure": r_exposure, "couple": r_couple, "nocover": r_nocover}
    ws = RISK_WEIGHTS.get(layer, RISK_WEIGHTS["L6"])
    rho = 0.05 + sum(ws[k] * parts[k] for k in ws)
    return round(min(1.0, max(0.0, rho)), 6), parts


def _dedent_block(lines: list[str]) -> str:
    """Strip the first code line's indentation so a class-method slice parses on its own."""
    first = next((ln for ln in lines if ln.strip()), "")
    prefix = first[: len(first) - len(first.lstrip(" \t"))]
    if not prefix:
        return "\n".join(lines)
    return "\n".join(ln[len(prefix):] if ln.startswith(prefix) else ln for ln in lines)


def _measure_locs_k(root: Path | None, locs: list[str]) -> tuple[int, bool]:
    """Sum net code lines (K_lines_nb) over locations; exact only when every loc is measurable.

    Overlapping ranges on the same file are merged so one line is never counted twice.
    """
    if root is None or not locs:
        return 0, False
    spans: dict[str, list[tuple[int, int]]] = {}
    missed = False
    for loc in locs:
        path, a, b = parse_loc(loc)
        if not path:
            continue
        f = Path(root) / path
        try:
            lines = f.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeDecodeError):
            missed = True
            continue
        if a <= 0 or a > len(lines):
            missed = True
            continue
        b = min(b or len(lines), len(lines))
        spans.setdefault(path, []).append((a, b))
    total = 0
    measured = False
    for path, ranges in spans.items():
        try:
            lines = (Path(root) / path).read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeDecodeError):
            missed = True
            continue
        lo, hi = 0, 0
        for a, b in sorted(ranges):
            if a <= hi:
                hi = max(hi, b)
                continue
            if hi:
                k, ok = _segment_k(lines, lo, hi)
                total += k
                measured = measured or ok
                missed = missed or not ok
            lo, hi = a, b
        if hi:
            k, ok = _segment_k(lines, lo, hi)
            total += k
            measured = measured or ok
            missed = missed or not ok
    return total, measured and not missed


def _segment_k(lines: list[str], a: int, b: int) -> tuple[int, bool]:
    """Net code lines of the 1-based inclusive line slice; ok=False when it does not parse alone."""
    try:
        return kcount.count_lines_nb(_dedent_block(lines[a - 1:b])), True
    except kcount.MeasureError:
        return 0, False


def _norm_action(value, default: str) -> str:
    s = str(value or "").strip().lower()
    return s if s in ACTION_WEIGHTS else default


def _evidence(kind: str, verdict: str, severity: str, hard: bool) -> tuple[float, str]:
    """LLM evidence weight E: S1 verdict for useless items, S2 severity otherwise (hard = 1.0).

    Missing/unknown severity defaults to medium; ``verdict`` defaults to unwired.
    """
    if hard:
        return EVIDENCE_WEIGHTS["hard"], "程序硬证据(整块不可达)"
    if kind == "useless_function":
        v = (verdict or "unwired").strip().lower()
        return EVIDENCE_WEIGHTS.get(v, EVIDENCE_WEIGHTS["unwired"]), f"S1 {v}"
    if kind == "low_value":
        return EVIDENCE_WEIGHTS["low_value"], "S1 low_value"
    s = (severity or "").strip().lower()
    if s not in SEVERITY_WEIGHTS:
        s = "medium"
    return SEVERITY_WEIGHTS[s], f"S2 severity={s}"


def _load_scores(findings: dict | None) -> dict[str, dict]:
    """Function id -> {score, disposition} from S2 function_scores (fallback: implementations)."""
    out: dict[str, dict] = {}

    def add(fid, value: dict) -> None:
        raw = value.get("impl_score")
        if isinstance(raw, bool):
            return
        try:
            sc = int(float(raw))
        except (TypeError, ValueError):
            return
        if fid in out:
            return
        out[fid] = {
            "score": max(0, min(10, sc)),
            "disposition": str(value.get("disposition") or "").strip().lower(),
            "score_basis": str(value.get("score_basis") or ""),
        }

    fs = (findings or {}).get("function_scores")
    if isinstance(fs, dict):
        for fid, v in fs.items():
            if isinstance(v, dict):
                add(str(fid), v)
    for it in (findings or {}).get("implementations") or []:
        if isinstance(it, dict) and it.get("function_id"):
            add(str(it["function_id"]), it)
    return out


def _audit_card_spans(audit: dict | None) -> dict[str, list[tuple[str, int, int]]]:
    cards: dict[str, list[tuple[str, int, int]]] = {}
    for f in (audit or {}).get("functions", []) or []:
        if not isinstance(f, dict) or not f.get("id"):
            continue
        spans: list[tuple[str, int, int]] = []
        locs = list(loc_list(f.get("where")))
        for cb in f.get("code_blocks") or []:
            if isinstance(cb, dict):
                locs.extend(loc_list(cb.get("where")))
        for loc in locs:
            p, a, b = parse_loc(loc)
            if p and a > 0:
                spans.append((p, a, max(a, b)))
        cards[str(f["id"])] = spans
    return cards


def _card_for_where(where: str, cards: dict[str, list[tuple[str, int, int]]]) -> str:
    path, a, b = parse_loc(where)
    if not path:
        return ""
    best, best_n = "", 0
    for fid, spans in cards.items():
        n = 0
        for p, s, e in spans:
            if p != path:
                continue
            if a <= 0:
                n += 1
            else:
                n += max(0, min(b, e) - max(a, s) + 1)
        if n > best_n:
            best, best_n = fid, n
    return best


def _impl_weight(score: int | None) -> float:
    """Rewrite weight: 1.0 at score 10 (good) up to 1.5 at score 0 (bad); unscored = 1.0."""
    if score is None:
        return 1.0
    return round(1.0 + 0.5 * (10 - int(score)) / 10.0, 4)


def _score_entry(r: dict, scores: dict[str, dict], cards: dict[str, list[tuple[str, int, int]]]) -> dict | None:
    fid = str(r.get("function_id") or "")
    if fid:
        hits = [scores[x.strip()] for x in fid.split(",") if x.strip() in scores]
        if hits:
            return min(hits, key=lambda z: z["score"])
    if r.get("source") == "S1":
        cid = _card_for_where(str(r.get("where") or ""), cards)
        if cid and cid in scores:
            return scores[cid]
    return None


def _collect_raw(audit: dict | None, findings: dict | None) -> list[dict]:
    """Flatten S1 useless/low_value and S2 inefficiencies into issue records."""
    raw: list[dict] = []
    for i, u in enumerate((audit or {}).get("useless", []) or []):
        if not isinstance(u, dict):
            continue
        raw.append({
            "issue_id": str(u.get("id") or f"U{i + 1}"), "kind": "useless_function",
            "verdict": str(u.get("verdict") or "unwired").lower(), "where": str(u.get("where") or ""),
            "name": str(u.get("name") or ""), "action": "delete", "source": "S1",
            "evidence": str(u.get("evidence") or ""), "why": "",
            "replaced_by": str(u.get("replaced_by") or ""),
        })
    for i, u in enumerate((audit or {}).get("low_value", []) or []):
        if not isinstance(u, dict):
            continue
        raw.append({
            "issue_id": str(u.get("id") or f"L{i + 1}"), "kind": "low_value",
            "verdict": "low_value", "where": str(u.get("where") or ""),
            "name": str(u.get("name") or ""), "action": _norm_action(u.get("action"), "rewrite"),
            "source": "S1", "evidence": str(u.get("evidence") or ""),
            "why": str(u.get("why_low_value") or ""), "replaced_by": "",
        })
    for i, it in enumerate((findings or {}).get("inefficiencies", []) or []):
        if not isinstance(it, dict):
            continue
        kind = str(it.get("kind") or "inefficiency").lower()
        default_action = "delete" if kind in NOOP_KINDS else "rewrite"
        raw.append({
            "issue_id": str(it.get("id") or f"I{i + 1}"), "kind": kind, "verdict": kind,
            "where": str(it.get("where") or ""), "name": str(it.get("name") or ""),
            "action": _norm_action(it.get("action"), default_action), "source": "S2",
            "evidence": str(it.get("what") or ""), "why": str(it.get("why") or ""),
            "replaced_by": "", "function_id": str(it.get("function_id") or ""),
            "severity": str(it.get("severity") or "").strip().lower(),
        })
    return raw


def _match_block(locs: list[str], blocks: list[dict], spans_by_block: dict[str, list[tuple[str, int, int]]]) -> dict | None:
    best: dict | None = None
    best_n = 0
    for b in blocks:
        n = sum(_overlap_lines(loc, spans_by_block.get(str(b.get("id")), [])) for loc in locs)
        if n > best_n:
            best, best_n = b, n
    return best


def _candidate_blocks(
    map_data: dict,
) -> tuple[list[dict], list[dict], dict[str, dict], dict[str, list[tuple[str, int, int]]]]:
    """Split map blocks into candidate blocks (scored), excluded blocks and atom spans per block."""
    by_id = {a["id"]: a for a in map_data.get("atoms", [])}
    blocks = map_data.get("blocks", [])
    spans_by_block = {str(b.get("id")): _atom_ranges(b, by_id) for b in blocks}
    cand_blocks: list[dict] = []
    excluded: list[dict] = []
    skipped_blocks: dict[str, dict] = {}
    for b in blocks:
        layer = str(b.get("layer") or "")
        if b.get("status") != "candidate":
            entry = {"block_id": b.get("id"), "name": b.get("name"), "layer": layer,
                     "reason": f"状态 {b.get('status')}：保护块不参与打分"}
            excluded.append(entry)
            skipped_blocks[str(b.get("id"))] = entry
            continue
        if layer not in elements.SCORE_LAYERS:
            entry = {"block_id": b.get("id"), "name": b.get("name"), "layer": layer,
                     "reason": "L0 入口与配置为保护层，不参与打分"}
            excluded.append(entry)
            skipped_blocks[str(b.get("id"))] = entry
            continue
        cand_blocks.append(b)
    return cand_blocks, excluded, skipped_blocks, spans_by_block


def _block_locs(block: dict, by_id: dict[str, dict]) -> list[str]:
    """Location strings of a block's atoms (sorted, capped at 12)."""
    locs: list[str] = []
    for aid in block.get("atom_ids", []):
        atom = by_id.get(aid)
        if not isinstance(atom, dict):
            continue
        path = str(atom.get("path") or "")
        for rng in atom.get("ranges") or []:
            try:
                s, e = int(rng[0]), int(rng[1])
            except (TypeError, ValueError, IndexError):
                continue
            loc = f"{path}:{s}-{max(s, e)}"
            if loc not in locs:
                locs.append(loc)
    locs.sort()
    return locs[:12]


def residual_blocks(map_data: dict, audit: dict | None = None, findings: dict | None = None) -> list[dict]:
    """Candidate blocks with no S1/S2 issue and positive size: stage-two high-compression items.

    Block order is the map order; ids are R1..Rn. Blocks with K=0 and no visible token are skipped.
    """
    by_id = {a["id"]: a for a in map_data.get("atoms", [])}
    cand_blocks, _excluded, _skipped, spans = _candidate_blocks(map_data)
    covered: set[str] = set()
    for r in _collect_raw(audit, findings):
        mb = _match_block(loc_list(r["where"]), cand_blocks, spans)
        if mb is not None:
            covered.add(str(mb.get("id")))
    out: list[dict] = []
    for b in cand_blocks:
        bid = str(b.get("id"))
        if bid in covered:
            continue
        feat = b.get("features", {}) or {}
        k = int(feat.get("k_lines_nb") or 0)
        tok = int(feat.get("visible_tokens_est") or 0)
        if k <= 0 and tok <= 0:
            continue
        locs = _block_locs(b, by_id)
        out.append({
            "problem_id": f"R{len(out) + 1}", "block_id": bid, "name": b.get("name", ""),
            "layer": b.get("layer", ""), "where": locs[0] if locs else "",
            "locs": locs, "k_lines_nb": k, "visible_tokens_est": tok,
        })
    return out


def build_priority(
    map_data: dict,
    root: Path | None = None,
    baselines: dict | None = None,
    audit: dict | None = None,
    findings: dict | None = None,
    goal: str = "mix",
    alpha: float = 0.5,
    gains: dict | None = None,
    hard_ids: set[str] | list[str] | None = None,
    costs: dict | None = None,
    metrics: dict | None = None,
    residuals: list[dict] | None = None,
) -> dict:
    """Rank S1/S2 issues first, then residual blocks without any issue (stage two).

    Stage one: tier by LLM evidence E (S1 verdict / S2 severity, hard unreachable blocks = 1.0);
    within a tier score = tau * E * impl_weight / (1 + rho) + 0.05 * benefit. Rewrite weight is
    1 + 0.5*(10-impl_score)/10; deletes stay at 1.0; benefit is the report/stage effect score
    (delete = measured K share, rewrite = measured waste or S3 estimate).
    Stage two: candidate blocks with no S1/S2 issue and K or visible tokens > 0 become residual
    issues (E = 0.05, action compress, tau = 1, impl_weight = 1, benefit = max(K share, token
    share)); their score is always below every stage-one issue. S1 useless items always stay in
    the delete queue; S2's card-level disposition is only recorded. Issues inside protected
    blocks or outside every block are listed in excluded_issues.
    """
    goal = str(goal or "mix").lower()
    goal = goal if goal in GOALS else "mix"
    baselines = dict(baselines or {})
    gain_map = {str(k): v for k, v in (gains or {}).items() if isinstance(v, dict)}
    metric_map = {str(k): v for k, v in (metrics or {}).items() if isinstance(v, dict)}
    hard_set = {str(x) for x in (hard_ids or set())}
    by_id = {a["id"]: a for a in map_data.get("atoms", [])}
    tests_text = _read_tests_text(root)

    cand_blocks, excluded, skipped_blocks, spans_by_block = _candidate_blocks(map_data)
    skip_blocks = [b for b in map_data.get("blocks", []) if str(b.get("id")) in skipped_blocks]

    total_k = sum(int(b.get("features", {}).get("k_lines_nb") or 0) for b in cand_blocks)
    total_t = sum(int(b.get("features", {}).get("visible_tokens_est") or 0) for b in cand_blocks)
    k_base = float(baselines.get("k") or map_data.get("audit", {}).get("k_total") or total_k or 0)
    max_mentions = max((int(b.get("features", {}).get("static_mentions") or 0) for b in cand_blocks), default=0)
    max_refs = max((int(b.get("features", {}).get("static_ref_blocks") or 0) for b in cand_blocks), default=0)

    risk_by_block: dict[str, tuple[float, dict]] = {}
    for b in cand_blocks:
        risk_by_block[str(b.get("id"))] = _risk(
            str(b.get("layer") or ""), dict(b.get("features", {})), tests_text,
            _leaf_names(b, by_id), max_mentions, max_refs,
        )

    raw = _collect_raw(audit, findings)
    fn_scores = _load_scores(findings)
    card_spans = _audit_card_spans(audit)
    rewrite_count: dict[str, int] = {}
    for r in raw:
        sc = _score_entry(r, fn_scores, card_spans)
        r["_score"] = sc
        locs = loc_list(r["where"])
        mb = _match_block(locs, cand_blocks, spans_by_block)
        r["_block"] = mb
        r["_skip_block"] = None if mb is not None else _match_block(locs, skip_blocks, spans_by_block)
        if r["action"] != "delete" and mb is not None:
            bid = str(mb.get("id"))
            rewrite_count[bid] = rewrite_count.get(bid, 0) + 1

    issues: list[dict] = []
    excluded_issues: list[dict] = []
    for idx, r in enumerate(raw):
        locs = loc_list(r["where"])
        mb = r["_block"]
        action = r["action"]
        sc = r.get("_score") or {}
        if mb is None:
            sb = r.get("_skip_block")
            if sb is not None:
                se = skipped_blocks[str(sb.get("id"))]
                reason = f"位于保护/排除块 {se['block_id']}（{se['reason']}）"
            else:
                reason = "未定位到任何功能块：不参与排序"
            excluded_issues.append({
                "issue_id": r["issue_id"], "kind": r["kind"], "action": action,
                "where": r["where"], "evidence": r["evidence"], "reason": reason,
            })
            continue
        bid = str(mb.get("id"))
        layer = str(mb.get("layer") or "")
        rho, risk_parts = risk_by_block.get(bid, (0.05, {}))
        hard = bool(bid and bid in hard_set)
        ev, ev_basis = _evidence(r["kind"], r["verdict"], str(r.get("severity") or ""), hard)
        severity = str(r.get("severity") or "").strip().lower()
        if r["source"] == "S2" and severity not in SEVERITY_WEIGHTS:
            severity = "medium"
        impl_score = sc.get("score")
        impl_weight = 1.0 if action == "delete" else _impl_weight(impl_score)
        card_disposition = str(sc.get("disposition") or "")
        target_k, k_ok = _measure_locs_k(root, locs)
        benefit = 0.0
        benefit_source = "unmeasured"
        if action == "delete":
            if k_ok and k_base > 0:
                benefit = _clip(target_k / k_base)
                benefit_source = "program_k"
        else:
            m = metric_map.get(r["issue_id"]) or (metric_map.get(bid) if bid else None) or {}
            wf = float(m.get("waste_frac") or 0.0)
            if wf > 0:
                benefit = _clip(wf)
                benefit_source = "measured_waste"
            else:
                g = gain_map.get(r["issue_id"])
                div = 1
                if not isinstance(g, dict):
                    g = gain_map.get(bid) or {}
                    div = max(1, rewrite_count.get(bid, 1))
                share = max(0.0, float(g.get("t_save_frac") or 0.0), float(g.get("l_save_frac") or 0.0))
                k_share = max(0.0, float(g.get("k_save") or 0.0)) / k_base if k_base > 0 else 0.0
                if share > 0 or k_share > 0:
                    benefit = _clip(max(share, k_share) / div)
                    if str(g.get("gain_kind") or "") == "resource":
                        benefit_source = "llm_resource"
                    else:
                        benefit_source = "llm_est" if share >= k_share else "llm_k"
        tau = ACTION_WEIGHTS.get(action, 1.0)
        score_base = ev * impl_weight / (1.0 + LAMBDA * rho)
        issues.append({
            "issue_id": r["issue_id"], "kind": r["kind"], "verdict": r["verdict"], "source": r["source"],
            "severity": severity,
            "where": r["where"], "name": r["name"], "evidence": r["evidence"],
            "evidence_weight": ev, "evidence_basis": ev_basis, "action": action, "tau": tau,
            "queue": "delete" if action == "delete" else "modify",
            "block_id": bid, "layer": layer,
            "rho": rho, "risk_parts": risk_parts, "target_k": target_k,
            "k_measured": bool(k_ok), "benefit": round(benefit, 6), "benefit_source": benefit_source,
            "impl_score": impl_score, "impl_weight": impl_weight,
            "card_disposition": card_disposition,
            "score_base": round(score_base, 6),
            "score": round(tau * score_base + BENEFIT_WEIGHT * benefit, 6),
            "residual": False,
            "_arrival": idx,
        })

    res_list = residuals if residuals is not None else residual_blocks(map_data, audit, findings)
    by_block_id = {str(b.get("id")): b for b in cand_blocks}
    for rb in res_list:
        bid = str(rb.get("block_id") or "")
        if bid not in by_block_id:
            continue
        feat = by_block_id[bid].get("features", {}) or {}
        k = int(rb.get("k_lines_nb") or feat.get("k_lines_nb") or 0)
        tok = int(rb.get("visible_tokens_est") or feat.get("visible_tokens_est") or 0)
        rho, risk_parts = risk_by_block.get(bid, (0.05, {}))
        benefit = _clip(max(
            k / k_base if k_base > 0 else 0.0,
            tok / total_t if total_t > 0 else 0.0,
        ))
        ev = RESIDUAL_E
        tau = ACTION_WEIGHTS["compress"]
        base = ev / (1.0 + LAMBDA * rho)
        issues.append({
            "issue_id": str(rb.get("problem_id") or f"R{len(issues) + 1}"),
            "kind": "no_evidence", "verdict": "residual", "source": "residual", "severity": "",
            "where": str(rb.get("where") or ""), "name": str(rb.get("name") or ""),
            "evidence": "无 S1/S2 问题记录：第二段高强度压缩候选",
            "evidence_weight": ev, "evidence_basis": "无 S1/S2 证据（第二段）",
            "action": "compress", "tau": tau, "queue": "residual",
            "block_id": bid, "layer": str(by_block_id[bid].get("layer") or ""),
            "rho": rho, "risk_parts": risk_parts, "target_k": k,
            "visible_tokens_est": tok,
            "k_measured": False, "benefit": round(benefit, 6), "benefit_source": "block_share",
            "impl_score": None, "impl_weight": 1.0, "card_disposition": "",
            "score_base": round(base, 6),
            "score": round(tau * base + BENEFIT_WEIGHT * benefit, 6),
            "residual": True,
            "_arrival": len(raw) + len(issues),
        })

    def _queue_key(x: dict) -> tuple:
        return (-x["evidence_weight"], -x["score"], x["rho"], x["_arrival"])

    for q in ("delete", "modify", "residual"):
        qrows = sorted((x for x in issues if x["queue"] == q), key=_queue_key)
        for i, x in enumerate(qrows, 1):
            x["queue_rank"] = i
    q_order = {"delete": 0, "modify": 1, "residual": 2}
    issues.sort(key=lambda x: (q_order.get(x["queue"], 3), x["queue_rank"]))
    for i, x in enumerate(issues, 1):
        x["rank"] = i
    a_order = {"modify": 0, "delete": 1, "residual": 2}
    apply_seq = sorted(
        issues, key=lambda x: (a_order.get(x["queue"], 3), x["queue_rank"], x["_arrival"]),
    )
    for i, x in enumerate(apply_seq, 1):
        x["apply_order"] = i

    issue_by_block: dict[str, list[dict]] = {}
    for x in issues:
        if x["block_id"]:
            issue_by_block.setdefault(x["block_id"], []).append(x)

    ranked_blocks: list[dict] = []
    unassessed: list[dict] = []
    for b in cand_blocks:
        bid = str(b.get("id"))
        bid_issues = sorted(issue_by_block.get(bid, []), key=lambda x: x["rank"])
        base = {
            "block_id": bid, "name": b.get("name"), "layer": b.get("layer"),
            "k_lines_nb": int(b.get("features", {}).get("k_lines_nb") or 0),
            "visible_tokens_est": int(b.get("features", {}).get("visible_tokens_est") or 0),
            "rho": risk_by_block.get(bid, (0.05, {}))[0],
        }
        if not bid_issues:
            unassessed.append({**base, "status": "unassessed",
                               "reason": "无 S1/S2 证据且无 K/可见 token 可压：不参与排序"})
            continue
        best = bid_issues[0]
        ranked_blocks.append({
            **base, "status": "ranked", "issue_ids": [x["issue_id"] for x in bid_issues],
            "issue_count": len(bid_issues), "best_issue": best["issue_id"],
            "best_queue": best["queue"], "best_queue_rank": best["queue_rank"],
            "evidence_weight": best["evidence_weight"], "score": best["score"],
        })
    ranked_blocks.sort(key=lambda x: min(x_i["rank"] for x_i in issue_by_block[x["block_id"]]))
    for i, b in enumerate(ranked_blocks, 1):
        b["rank"] = i

    measured_t = any(x["benefit_source"] == "measured_waste" for x in issues)
    gain_t = any(x["benefit_source"] in ("llm_est", "llm_k", "llm_resource") for x in issues)
    modes = {
        "k": "program_measured" if any(x["k_measured"] for x in issues) else "unmeasured",
        "tokens": "metrics" if measured_t else ("gain_est" if gain_t else "missing"),
        "time": "metrics" if measured_t else ("gain_est" if gain_t else "missing"),
    }
    params = {
        "goal": goal,
        "alpha": round(float(alpha), 6),
        "alpha_note": "兼容保留；无证据块不参与排序，alpha 不再给无证据块分数",
        "lambda": LAMBDA,
        "action_weights": ACTION_WEIGHTS,
        "evidence_weights": {
            "hard": EVIDENCE_WEIGHTS["hard"], "superseded": EVIDENCE_WEIGHTS["superseded"],
            "unreachable": EVIDENCE_WEIGHTS["unreachable"], "unwired": EVIDENCE_WEIGHTS["unwired"],
            "low_value": EVIDENCE_WEIGHTS["low_value"], "severity": SEVERITY_WEIGHTS,
        },
        "risk_weights": RISK_WEIGHTS,
        "normalization": modes,
        "benefit_weight": BENEFIT_WEIGHT,
        "residual_tier": RESIDUAL_E,
        "queue_policy": "排序：删除队列 → 改写队列 → 第二段无证据块（各自队列内先按证据档位 E 再按分数）；应用：改写先于删除，第二段最后（先替换后删除）",
        "notes": "第一段优先级由大模型判定主导——先按证据档位 E 分档（S1 verdict：superseded/unreachable 0.90、unwired 0.80、low_value 0.55；S2 严重度：high 1.00、medium 0.60、low 0.30；整块硬证据 1.00），档内按 score=tau*E*impl_weight/(1+rho)+0.05*效果分（改写队 impl_weight=1+0.5*(10-impl_score)/10，删除队恒 1；效果分：删除=实测K/基线K，改写=实测浪费或S3估计）；第二段是无任何 S1/S2 问题的剩余块（K>0 或可见 token>0），档位 0.05、动作 compress(tau=1)、impl_weight=1、效果分=max(块K/基线K, 块可见token/总token)，与第一段共用同一公式且分数必低于第一段最低分；S1 无用条目恒进删除队，S2 卡片级 disposition 只记为 card_disposition；无内容的无证据块列 unassessed；保护块/块外问题进 excluded_issues",
    }
    ranking = [[x["issue_id"], x["queue"], x["score"], x["rank"], x["apply_order"]] for x in issues]
    freeze_src = json.dumps(
        {"map_hash": map_data.get("map_hash", ""), "params": params, "ranking": ranking,
         "unassessed": [b["block_id"] for b in unassessed],
         "excluded_issues": [x["issue_id"] for x in excluded_issues]},
        ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    )
    priority_hash = hashlib.sha256(freeze_src.encode("utf-8")).hexdigest()
    for x in issues:
        x.pop("_arrival", None)
    return {
        "schema": "priority_v7",
        "formula": "score = tau * E * impl_weight / (1+rho) + 0.05 * benefit; stage one tiers by LLM evidence E (S1 verdict: hard 1.0, superseded/unreachable 0.9, unwired 0.8, low_value 0.55; S2 severity: high 1.0, medium 0.6, low 0.3), delete impl_weight=1, rewrite impl_weight=1+0.5*(10-impl_score)/10, benefit = measured K share (delete) or measured waste/S3 gain (rewrite); stage two (blocks with no issue, K>0 or tokens>0, queue=residual): E=0.05, tau=1, impl_weight=1, benefit=max(block K share, block token share), always below stage one",
        "harness": {
            "map_hash": map_data.get("map_hash", ""),
            "k_before": map_data.get("audit", {}).get("k_total", 0),
            "candidate_k_total": total_k,
            "candidate_tokens_est_total": total_t,
        },
        "params": params,
        "issues": issues,
        "candidates": ranked_blocks,
        "unassessed": unassessed,
        "excluded": excluded,
        "excluded_issues": excluded_issues,
        "freeze": {"priority_hash": priority_hash},
    }


def markdown(data: dict) -> str:
    h = data.get("harness", {})
    p = data.get("params", {})
    lines = [
        "# 压缩问题排序（v7：大模型判定主导 + 低权效果分 + 第二段无证据块）", "",
        f"- 规则：`{data.get('formula', '')}`",
        f"- map_hash：`{h.get('map_hash', '')}`　priority_hash：`{data.get('freeze', {}).get('priority_hash', '')}`",
        f"- 目标：{p.get('goal', 'mix')}　λ={p.get('lambda', LAMBDA)}　效果分系数={p.get('benefit_weight', BENEFIT_WEIGHT)}　{p.get('queue_policy', '')}",
        f"- 证据档位 E：S1 verdict（superseded/unreachable {EVIDENCE_WEIGHTS['superseded']}，"
        f"unwired {EVIDENCE_WEIGHTS['unwired']}，low_value {EVIDENCE_WEIGHTS['low_value']}）；"
        f"S2 严重度（high {SEVERITY_WEIGHTS['high']}，medium {SEVERITY_WEIGHTS['medium']}，"
        f"low {SEVERITY_WEIGHTS['low']}）；整块硬证据 {EVIDENCE_WEIGHTS['hard']}；"
        f"第二段无证据档 {p.get('residual_tier', RESIDUAL_E)}",
        f"- k_before={h.get('k_before')}，候选块 K 合计={h.get('candidate_k_total')}，"
        f"候选可见 token 估算合计={h.get('candidate_tokens_est_total')}",
        f"- 已排序问题 {len(data.get('issues', []))} 条（其中第二段无证据块 "
        f"{sum(1 for x in data.get('issues', []) if x.get('queue') == 'residual')} 条）；"
        f"未参与排序问题 {len(data.get('excluded_issues', []))} 条；"
        f"未评估块 {len(data.get('unassessed', []))} 个；保护/排除块 {len(data.get('excluded', []))} 个",
        "- 第一段先按证据档位 E 分档，档内按分数 = τ×E×质量权重÷(1+ρ) + 0.05×效果分；"
        "第二段为无 S1/S2 问题的剩余块，只用于把压缩延伸到 S1/S2 之外，分数必低于第一段",
        "",
    ]
    for q, title in (("delete", "删除队列（无用/被取代/判定无效）"), ("modify", "改写队列（低效/重复/空耗）")):
        rows = [x for x in data.get("issues", []) if x.get("queue") == q]
        if not rows:
            continue
        lines += [
            f"## {title}", "",
            "| 队列名次 | 问题 | 动作 | 类型/判定 | 位置 | 块 | 严重度 | 证据E | 质量分 | 权重 | ρ | 分数 | 实测K | 效果分 | 卡处置 | 依据 |",
            "|---:|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
        ]
        for x in sorted(rows, key=lambda y: y.get("queue_rank", 0)):
            impl = x.get("impl_score")
            lines.append(
                f"| {x.get('queue_rank')} | {x.get('issue_id')} | {x.get('action')} | "
                f"{x.get('kind')}/{x.get('verdict')} | {x.get('where')} | {x.get('block_id')} | "
                f"{x.get('severity') or '-'} | {x.get('evidence_weight')} | "
                f"{impl if impl is not None else '-'} | {x.get('impl_weight')} | {x.get('rho')} | "
                f"{x.get('score')} | {x.get('target_k')} | "
                f"{x.get('benefit')}（{x.get('benefit_source')}） | "
                f"{x.get('card_disposition') or '-'} | {x.get('evidence_basis')} |"
            )
        lines.append("")
    residual_rows = [x for x in data.get("issues", []) if x.get("queue") == "residual"]
    if residual_rows:
        lines += [
            "## 第二段：无 S1/S2 证据的剩余块（高强度压缩候选，按效果分排序）", "",
            "| 队列名次 | 问题 | 块 | 层 | 范围 | K | 可见token | 效果分 | ρ | 分数 |",
            "|---:|---|---|---|---|---:|---:|---:|---:|---:|",
        ]
        for x in sorted(residual_rows, key=lambda y: y.get("queue_rank", 0)):
            lines.append(
                f"| {x.get('queue_rank')} | {x.get('issue_id')} | {x.get('block_id')} {x.get('name', '')} | "
                f"{x.get('layer')} | {x.get('where')} | {x.get('target_k')} | "
                f"{x.get('visible_tokens_est', '-')} | {x.get('benefit')} | {x.get('rho')} | {x.get('score')} |"
            )
        lines.append("")
    if data.get("unassessed"):
        lines += ["## 未评估块（不参与排序）", ""]
        for b in data["unassessed"]:
            lines.append(f"- {b['block_id']} {b['name']}（{b['layer']}，K={b['k_lines_nb']}）：{b['reason']}")
        lines.append("")
    if data.get("excluded"):
        lines += ["## 保护/排除块", ""]
        for e in data["excluded"]:
            lines.append(f"- {e['block_id']} {e['name']}（{e['layer']}）：{e['reason']}")
    if data.get("excluded_issues"):
        lines += ["", "## 未参与排序的问题（位于保护/排除块或块外）", ""]
        for e in data["excluded_issues"]:
            lines.append(f"- {e['issue_id']}（{e['action']}/{e['kind']}，{e['where']}）：{e['reason']}")
    return "\n".join(lines) + "\n"
