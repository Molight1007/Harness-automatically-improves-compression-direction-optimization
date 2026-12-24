"""Offline tests for budget ordering and hard-evidence helpers (server run only)."""

from __future__ import annotations

from squeeze import budget, score


def _map():
    atoms = [
        {"id": "a1", "path": "prompts/p.py", "symbol": "system_prompt", "kind": "prompt",
         "ranges": [[1, 3]], "k_lines_nb": 5, "protected": False},
        {"id": "a2", "path": "tools/t.py", "symbol": "t", "kind": "tool",
         "ranges": [[10, 30]], "k_lines_nb": 30, "protected": False},
        {"id": "a3", "path": "coding_agent.py", "symbol": "loop", "kind": "function",
         "ranges": [[5, 10]], "k_lines_nb": 25, "protected": False},
    ]
    blocks = [
        {"id": "B01", "name": "system prompt", "layer": "L2", "status": "candidate",
         "atom_ids": ["a1"], "features": {"k_lines_nb": 5, "visible_tokens_est": 1000,
                                          "static_ref_blocks": 0, "static_mentions": 0}},
        {"id": "B02", "name": "bash tool", "layer": "L3", "status": "candidate",
         "atom_ids": ["a2"], "features": {"k_lines_nb": 30, "visible_tokens_est": 2000,
                                          "static_ref_blocks": 0, "static_mentions": 0}},
        {"id": "B03", "name": "loop", "layer": "L1", "status": "candidate",
         "atom_ids": ["a3"], "features": {"k_lines_nb": 25, "visible_tokens_est": 0,
                                          "static_ref_blocks": 0, "static_mentions": 0}},
    ]
    return {"schema": "harness_map_v3", "map_hash": "m", "atoms": atoms, "blocks": blocks,
            "audit": {"k_total": 60}}


def test_order_solutions_uses_issue_queue_and_matches_issue():
    m = _map()
    audit = {"useless": [{"id": "U1", "name": "system_prompt", "where": "prompts/p.py:1-3",
                          "verdict": "unwired"}]}
    findings = {"inefficiencies": [{"id": "I1", "kind": "costly", "where": "coding_agent.py:5-10",
                                    "what": "x", "why": "y"}]}
    pri = score.build_priority(m, audit=audit, findings=findings,
                               metrics={"I1": {"waste_frac": 0.4}})
    sols = [
        {"problem_id": "U1", "type": "delete",
         "targets": [{"path": "prompts/p.py", "symbol": "system_prompt", "start": 1, "end": 3}]},
        {"problem_id": "I1", "type": "rewrite",
         "targets": [{"path": "coding_agent.py", "symbol": "loop", "start": 5, "end": 10}]},
    ]
    ordered = budget.order_solutions(sols, pri, m)
    assert [x["problem_id"] for x in ordered] == ["I1", "U1"]  # replacement before deletion
    rw = ordered[0]
    assert rw["_queue"] == "modify" and rw["_issue_id"] == "I1" and rw["_block_id"] == "B03"
    issue = next(x for x in pri["issues"] if x["issue_id"] == "I1")
    assert abs(rw["_prio"] - 0.85 * issue["score_base"]) < 1e-6


def test_unmatched_solution_goes_last():
    m = _map()
    audit = {"useless": [{"id": "U1", "name": "system_prompt", "where": "prompts/p.py:1-3",
                          "verdict": "unwired"}]}
    pri = score.build_priority(m, audit=audit)
    sols = [
        {"problem_id": "X9", "type": "rewrite",
         "targets": [{"path": "coding_agent.py", "symbol": "loop", "start": 5, "end": 10}]},
        {"problem_id": "U1", "type": "delete",
         "targets": [{"path": "prompts/p.py", "symbol": "system_prompt", "start": 1, "end": 3}]},
    ]
    ordered = budget.order_solutions(sols, pri, m)
    assert [x["problem_id"] for x in ordered] == ["U1", "X9"]
    assert ordered[-1]["_queue"] == "other"


def test_gain_estimates_aggregate_per_block():
    m = _map()
    sols = [
        {"problem_id": "U1", "type": "rewrite",
         "targets": [{"path": "coding_agent.py", "symbol": "loop", "start": 5, "end": 10}],
         "gain_est": {"k_save": -4, "t_save_frac": 0.1, "l_save_frac": 0.2, "basis": "少一次重试"}},
        {"problem_id": "U2", "type": "rewrite",
         "targets": [{"path": "coding_agent.py", "symbol": "loop", "start": 5, "end": 10}],
         "gain_est": {"k_save": 6, "t_save_frac": 0.05, "l_save_frac": 0.0, "basis": "去掉空转"}},
    ]
    gains = budget.gains_from_solutions(m, sols)
    assert gains["B03"]["k_save"] == 2
    assert abs(gains["B03"]["t_save_frac"] - 0.15) < 1e-9
    assert "少一次重试" in gains["B03"]["basis"] and gains["B03"]["source"] == "llm_est"


def test_solution_tau_applied_once_not_squared():
    """Issue score_base excludes tau; ordering multiplies by the solution's own action tau once."""
    m = _map()
    findings = {"inefficiencies": [{"id": "I1", "kind": "duplicate",
                                    "where": "coding_agent.py:5-10", "what": "x", "why": "y"}]}
    pri = score.build_priority(m, findings=findings, metrics={"I1": {"waste_frac": 0.4}})
    issue = next(x for x in pri["issues"] if x["issue_id"] == "I1")
    assert issue["action"] == "rewrite" and issue["tau"] == 0.85
    assert abs(issue["score"] - (0.85 * issue["score_base"] + 0.05 * issue["benefit"])) < 1e-6
    sols = [
        {"problem_id": "I1", "type": "rewrite",
         "targets": [{"path": "coding_agent.py", "symbol": "loop", "start": 5, "end": 10}]},
        {"problem_id": "I1", "type": "delete",
         "targets": [{"path": "coding_agent.py", "symbol": "loop", "start": 5, "end": 10}]},
    ]
    ordered = budget.order_solutions(sols, pri, m)
    rw = next(x for x in ordered if x["type"] == "rewrite")
    dl = next(x for x in ordered if x["type"] == "delete")
    assert abs(rw["_prio"] - 0.85 * issue["score_base"]) < 1e-6
    assert abs(dl["_prio"] - 1.0 * issue["score_base"]) < 1e-6
    assert rw["_queue"] == "modify" and dl["_queue"] == "delete"
    assert [x["type"] for x in ordered] == ["rewrite", "delete"]


def test_rewrite_solution_for_delete_issue_still_runs_before_deletes():
    m = _map()
    audit = {"useless": [{"id": "U1", "name": "system_prompt", "where": "prompts/p.py:1-3",
                          "verdict": "unwired"}]}
    findings = {"inefficiencies": [{"id": "I1", "kind": "costly", "where": "coding_agent.py:5-10",
                                    "what": "x", "why": "y"}]}
    pri = score.build_priority(m, audit=audit, findings=findings,
                               metrics={"I1": {"waste_frac": 0.4}})
    sols = [
        {"problem_id": "U1", "type": "delete",
         "targets": [{"path": "prompts/p.py", "symbol": "system_prompt", "start": 1, "end": 3}]},
        {"problem_id": "U1", "type": "rewrite",
         "targets": [{"path": "prompts/p.py", "symbol": "system_prompt", "start": 1, "end": 3}]},
    ]
    ordered = budget.order_solutions(sols, pri, m)
    assert [x["type"] for x in ordered] == ["rewrite", "delete"]
    assert ordered[0]["_queue"] == "modify" and ordered[1]["_queue"] == "delete"


def test_residual_stage_two_solutions_run_after_stage_one():
    m = _map()
    audit = {"useless": [{"id": "U1", "name": "system_prompt", "where": "prompts/p.py:1-3",
                          "verdict": "unwired"}]}
    findings = {"inefficiencies": [{"id": "I1", "kind": "costly", "where": "coding_agent.py:5-10",
                                    "what": "x", "why": "y"}]}
    pri = score.build_priority(m, audit=audit, findings=findings,
                               metrics={"I1": {"waste_frac": 0.4}})
    r_issue = next(x for x in pri["issues"] if x["queue"] == "residual")
    sols = [
        {"problem_id": r_issue["issue_id"], "type": "rewrite",
         "targets": [{"path": "tools/t.py", "symbol": "t", "start": 10, "end": 30}]},
        {"problem_id": "U1", "type": "delete",
         "targets": [{"path": "prompts/p.py", "symbol": "system_prompt", "start": 1, "end": 3}]},
        {"problem_id": "I1", "type": "rewrite",
         "targets": [{"path": "coding_agent.py", "symbol": "loop", "start": 5, "end": 10}]},
    ]
    ordered = budget.order_solutions(sols, pri, m)
    assert [x["problem_id"] for x in ordered] == ["I1", "U1", r_issue["issue_id"]]
    assert [x["_queue"] for x in ordered] == ["modify", "delete", "residual"]


def test_hard_evidence_from_orphan_files_and_conflict_check():
    m = _map()
    hard = budget.hard_evidence(m, {"orphan_files": ["prompts/p.py"]})
    assert hard == ["B01"]
    applied = [{"problem_id": "U1",
                "targets": [{"path": "tools/t.py", "symbol": "t", "start": 10, "end": 30}]}]
    other = {"problem_id": "U2",
             "targets": [{"path": "tools/t.py", "symbol": "t", "start": 12, "end": 20}]}
    assert budget.conflicts_with_applied(other, applied) == "U1"


def test_gain_estimates_have_per_issue_entries():
    m = _map()
    sols = [
        {"problem_id": "I1", "type": "rewrite",
         "targets": [{"path": "coding_agent.py", "symbol": "loop", "start": 5, "end": 10}],
         "gain_est": {"k_save": 4, "t_save_frac": 0.05, "l_save_frac": 0.0, "basis": "少重试"}},
        {"problem_id": "I3", "type": "rewrite",
         "targets": [{"path": "coding_agent.py", "symbol": "loop", "start": 5, "end": 10}],
         "gain_est": {"gain_kind": "resource", "k_save": 0, "t_save_frac": 0.0, "l_save_frac": 0.002}},
        {"problem_id": "I2", "type": "rewrite",
         "targets": [{"path": "coding_agent.py", "symbol": "loop", "start": 5, "end": 10}],
         "gain_est": None},
    ]
    gains = budget.gains_from_solutions(m, sols)
    assert abs(gains["I1"]["t_save_frac"] - 0.05) < 1e-9 and gains["I1"]["source"] == "llm_est"
    assert gains["I2"]["t_save_frac"] == 0.0 and gains["I2"]["l_save_frac"] == 0.0
    assert gains["I3"]["gain_kind"] == "resource" and gains["I3"]["l_save_frac"] == 0.002
    assert abs(gains["B03"]["t_save_frac"] - 0.05) < 1e-9
