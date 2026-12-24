"""Budget-driven ordering of S3 solutions by block priority (pure program, no model call).

Maps each solution target to a block (path+symbol or line overlap), aggregates LLM gain
estimates per block, orders solutions by block pi, and derives program hard-evidence block
ids from the dependency index (unreachable files that no entry imports).
Anchors: docs/架构v4_术语_公式_待验证_20261221.md §3.6-§3.7, §5.
"""

from __future__ import annotations

from squeeze import score as scoring
from squeeze import solve


def _target_matches(t: dict, atom: dict) -> bool:
    if t.get("new") or not t.get("path") or t.get("path") != atom.get("path"):
        return False
    tsym = str(t.get("symbol") or "").strip()
    asym = str(atom.get("symbol") or "").strip()
    if tsym and asym and (tsym == asym or tsym.rsplit(".", 1)[-1] == asym.rsplit(".", 1)[-1]):
        return True
    try:
        s1 = int(t.get("start") or 0)
        e1 = int(t.get("end") or 0)
    except (TypeError, ValueError):
        return False
    if s1 <= 0 and e1 <= 0:
        return False
    hi = max(e1, s1)
    for r in atom.get("ranges") or []:
        try:
            s2, e2 = int(r[0]), int(r[1])
        except (TypeError, ValueError, IndexError):
            continue
        if s1 <= e2 and s2 <= hi:
            return True
    return False


def block_of_solution(sol: dict, map_data: dict, scores: dict | None = None) -> str | None:
    """Highest-scoring block touched by any solution target, or None (e.g. new files)."""
    by_id = {a["id"]: a for a in map_data.get("atoms", [])}
    scores = scores or {}
    best: str | None = None
    best_s = 0.0
    for b in map_data.get("blocks", []):
        atoms = [by_id[x] for x in b.get("atom_ids", []) if x in by_id]
        if not any(_target_matches(t, a) for t in (sol.get("targets") or []) for a in atoms):
            continue
        s = float(scores.get(b.get("id"), 0.0))
        if best is None or s > best_s:
            best, best_s = b.get("id"), s
    return best


def gains_from_solutions(map_data: dict, solutions: list[dict]) -> dict[str, dict]:
    """LLM gain estimates from S3 solutions, keyed by problem_id and by block id.

    Each non-delete solution yields its own problem_id entry (zeros when gain_est is absent,
    so a zero-gain issue never inherits a block share); block entries sum the same estimates
    as a fallback for callers that pass block-level gains. Delete solutions are skipped.
    """
    out: dict[str, dict] = {}
    for sol in solutions:
        if str(sol.get("type") or "").lower() == "delete":
            continue
        raw = sol.get("gain_est")
        g = raw if isinstance(raw, dict) else {}
        est = {
            "k_save": int(g.get("k_save") or 0),
            "t_save_frac": max(-1.0, min(1.0, float(g.get("t_save_frac") or 0))),
            "l_save_frac": max(-1.0, min(1.0, float(g.get("l_save_frac") or 0))),
            "gain_kind": str(g.get("gain_kind") or ""),
            "basis": str(g.get("basis") or "")[:400],
            "source": "llm_est",
        }
        pid = str(sol.get("problem_id") or "").strip()
        if pid:
            out[pid] = dict(est)
        if not isinstance(raw, dict):
            continue
        bid = block_of_solution(sol, map_data)
        if not bid:
            continue
        agg = out.setdefault(bid, {"k_save": 0, "t_save_frac": 0.0, "l_save_frac": 0.0,
                                   "basis": [], "source": "llm_est"})
        agg["k_save"] += est["k_save"]
        agg["t_save_frac"] = max(-1.0, min(1.0, agg["t_save_frac"] + est["t_save_frac"]))
        agg["l_save_frac"] = max(-1.0, min(1.0, agg["l_save_frac"] + est["l_save_frac"]))
        if est["basis"]:
            agg["basis"].append(est["basis"][:120])
    for v in out.values():
        if isinstance(v.get("basis"), list):
            v["basis"] = "；".join(v["basis"][:4])[:400]
    return out


def hard_evidence(map_data: dict, index: dict) -> list[str]:
    """Block ids whose atoms sit entirely in files unreachable from entry points."""
    orphans = set(index.get("orphan_files") or [])
    by_id = {a["id"]: a for a in map_data.get("atoms", [])}
    out: list[str] = []
    for b in map_data.get("blocks", []):
        if b.get("status") != "candidate":
            continue
        atoms = [by_id[x] for x in b.get("atom_ids", []) if x in by_id]
        if atoms and all(a.get("path") in orphans for a in atoms):
            out.append(str(b.get("id")))
    return sorted(out)


def order_solutions(solutions: list[dict], priority: dict, map_data: dict) -> list[dict]:
    """Order solutions by their issue priority: rewrite/modify queue, then delete, then residual.

    Matched solutions follow the issue's queue_rank (LLM evidence tier first, then score);
    residual issues (stage two, no S1/S2 evidence) always run last; unmatched ones go after
    everything and rank by tau*block score. Attaches _issue_id, _queue, _block_id, _tau,
    _prio, _qrank; arrival breaks ties.
    """
    issues = {str(x.get("issue_id")): x for x in priority.get("issues", []) if isinstance(x, dict)}
    blocks = {str(c.get("block_id")): c for c in priority.get("candidates", []) if isinstance(c, dict)}
    bases = {k: float(v.get("score") or 0.0) for k, v in blocks.items()}
    out: list[dict] = []
    for i, sol in enumerate(solutions):
        item = dict(sol)
        pid = str(sol.get("problem_id") or "")
        issue = issues.get(pid)
        tau = scoring.ACTION_WEIGHTS.get(str(sol.get("type") or "").lower(), 1.0)
        if issue:
            bid = str(issue.get("block_id") or "")
            # Queue follows what the solution actually does: a rewrite for a delete-issue must
            # still run before deletes (replacement before deletion); residual issues keep
            # their own queue so stage two always runs after stage one.
            if str(issue.get("queue") or "") == "residual":
                queue = "residual"
            else:
                queue = "delete" if str(sol.get("type") or "").lower() == "delete" else "modify"
            base = float(issue.get("score_base") or 0.0)
            prio = tau * base
            qrank = int(issue.get("queue_rank") or 0)
        else:
            bid = str(block_of_solution(sol, map_data, bases) or "")
            queue = "other"
            base = bases.get(bid, 0.0) if bid else 0.0
            prio = tau * base if base > 0 else -1.0
            qrank = 0
        item["_issue_id"] = pid if issue else ""
        item["_queue"] = queue
        item["_block_id"] = bid
        item["_tau"] = tau
        item["_prio"] = round(prio, 6)
        item["_qrank"] = qrank
        item["_arrival"] = i
        out.append(item)
    qorder = {"modify": 0, "delete": 1, "residual": 2, "other": 3}
    out.sort(key=lambda x: (qorder.get(str(x.get("_queue")), 2),
                            0 if x.get("_issue_id") else 1,
                            int(x.get("_qrank") or 0),
                            -float(x.get("_prio") or 0.0),
                            int(x.get("_arrival") or 0)))
    return out


def conflicts_with_applied(sol: dict, applied: list[dict]) -> str:
    """Return the problem_id of an already-applied solution whose targets overlap sol, else ''."""
    for prev in applied:
        if any(
            solve.targets_overlap(ta, tb)
            for ta in (prev.get("targets") or [])
            for tb in (sol.get("targets") or [])
        ):
            return str(prev.get("problem_id") or "")
    return ""
