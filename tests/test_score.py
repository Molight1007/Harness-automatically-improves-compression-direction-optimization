"""Offline tests for issue-level priority scoring and block-map validators (server run only)."""

from __future__ import annotations

from squeeze import blockmap, k as kcount, score


def _map():
    atoms = [
        {"id": "a1", "path": "prompts/p.py", "symbol": "system_prompt", "kind": "prompt",
         "ranges": [[1, 3]], "k_lines_nb": 3, "protected": False},
        {"id": "a2", "path": "tools/t.py", "symbol": "t", "kind": "tool",
         "ranges": [[10, 30]], "k_lines_nb": 21, "protected": False},
        {"id": "a3", "path": "coding_agent.py", "symbol": "main", "kind": "function",
         "ranges": [[1, 3]], "k_lines_nb": 3, "protected": True},
        {"id": "a4", "path": "coding_agent.py", "symbol": "loop", "kind": "function",
         "ranges": [[5, 10]], "k_lines_nb": 5, "protected": False},
    ]
    blocks = [
        {"id": "B01", "name": "system prompt", "layer": "L2", "status": "candidate",
         "atom_ids": ["a1"], "features": {"k_lines_nb": 3, "visible_tokens_est": 1000,
                                          "static_ref_blocks": 1, "static_mentions": 10}},
        {"id": "B02", "name": "bash tool", "layer": "L3", "status": "candidate",
         "atom_ids": ["a2"], "features": {"k_lines_nb": 21, "visible_tokens_est": 2000,
                                          "static_ref_blocks": 0, "static_mentions": 5}},
        {"id": "B03", "name": "main", "layer": "L1", "status": "protected",
         "atom_ids": ["a3"], "features": {"k_lines_nb": 3, "visible_tokens_est": 0,
                                          "static_ref_blocks": 0, "static_mentions": 0}},
        {"id": "B04", "name": "loop", "layer": "L1", "status": "candidate",
         "atom_ids": ["a4"], "features": {"k_lines_nb": 5, "visible_tokens_est": 0,
                                          "static_ref_blocks": 0, "static_mentions": 0}},
    ]
    return {
        "schema": "harness_map_v3", "map_hash": "test-map-hash",
        "atoms": atoms, "blocks": blocks, "audit": {"k_total": 32},
    }


def _root(tmp_path):
    root = tmp_path / "agent"
    (root / "tests").mkdir(parents=True)
    (root / "prompts").mkdir()
    (root / "tools").mkdir()
    (root / "prompts" / "p.py").write_text("A = 1\nB = 2\nC = 3\n", encoding="utf-8")
    (root / "tools" / "t.py").write_text(
        "".join(f"v{i} = {i}\n" for i in range(1, 31)), encoding="utf-8"
    )
    (root / "coding_agent.py").write_text(
        "def main():\n    x = 1\n    return x\n\ndef loop():\n    a = 1\n    b = 2\n"
        "    c = 3\n    d = 4\n    return a + b + c + d\n",
        encoding="utf-8",
    )
    (root / "tests" / "test_loop.py").write_text(
        "from coding_agent import loop\n\ndef test_loop():\n    loop()\n", encoding="utf-8"
    )
    return root


def _loop_k():
    seg = "def loop():\n    a = 1\n    b = 2\n    c = 3\n    d = 4\n    return a + b + c + d"
    return kcount.count_lines_nb(seg)


def test_no_evidence_blocks_are_unassessed_not_scored(tmp_path):
    data = score.build_priority(_map(), root=_root(tmp_path))
    assert data["issues"] == [] and data["candidates"] == []
    assert {b["block_id"] for b in data["unassessed"]} == {"B01", "B02", "B04"}
    assert all("score" not in b for b in data["unassessed"])
    assert any(e["block_id"] == "B03" for e in data["excluded"])
    assert data["params"]["normalization"]["k"] == "unmeasured"
    assert data["params"]["queue_policy"].startswith("排序：删除队列在前")


def test_useless_delete_uses_program_measured_k(tmp_path):
    audit = {"useless": [{"id": "U1", "name": "loop", "where": "coding_agent.py:5-10",
                          "verdict": "superseded", "replaced_by": "coding_agent.py:9"}]}
    data = score.build_priority(_map(), root=_root(tmp_path), audit=audit)
    x = data["issues"][0]
    assert x["issue_id"] == "U1" and x["action"] == "delete" and x["queue"] == "delete"
    assert x["confidence"] == 0.75 and x["block_id"] == "B04"
    assert x["target_k"] == _loop_k() and x["benefit_source"] == "program_k"
    assert abs(x["benefit"] - _loop_k() / 32) < 1e-6 and x["score"] > 0
    assert x["rank"] == 1 and x["queue_rank"] == 1
    assert data["candidates"][0]["block_id"] == "B04" and data["candidates"][0]["best_issue"] == "U1"


def test_rewrite_without_measure_is_zero_not_size_based(tmp_path):
    findings = {"inefficiencies": [{"id": "I1", "kind": "costly", "where": "tools/t.py:10-30",
                                   "what": "x", "why": "y"}]}
    data = score.build_priority(_map(), root=_root(tmp_path), findings=findings)
    x = data["issues"][0]
    assert x["action"] == "rewrite" and x["queue"] == "modify" and x["confidence"] == 0.60
    assert x["benefit"] == 0.0 and x["benefit_source"] == "unmeasured" and x["score"] == 0.0
    assert x["target_k"] > 0  # measured for information, never used as rewrite benefit
    assert {b["block_id"] for b in data["unassessed"]} == {"B01", "B04"}


def test_rewrite_benefit_prefers_measured_waste_and_shares_gain(tmp_path):
    findings = {"inefficiencies": [
        {"id": "I1", "kind": "costly", "where": "tools/t.py:10-20", "what": "x", "why": "y"},
        {"id": "I2", "kind": "duplicate", "where": "tools/t.py:21-30", "what": "x", "why": "y"},
    ]}
    root = _root(tmp_path)
    est = score.build_priority(_map(), root=root, findings=findings,
                               gains={"B02": {"t_save_frac": 0.2, "l_save_frac": 0.1}})
    i1, i2 = sorted(est["issues"], key=lambda z: z["issue_id"])
    assert i1["benefit_source"] == "llm_est" and abs(i1["benefit"] - 0.1) < 1e-6
    assert abs(i2["benefit"] - 0.1) < 1e-6 and i1["score"] > 0
    meas = score.build_priority(_map(), root=root, findings=findings,
                                metrics={"I1": {"waste_frac": 0.5}})
    m1 = next(z for z in meas["issues"] if z["issue_id"] == "I1")
    assert m1["benefit_source"] == "measured_waste" and m1["benefit"] == 0.5
    assert m1["score"] > i1["score"]


def test_always_true_kind_defaults_to_delete_with_strong_confidence(tmp_path):
    findings = {"inefficiencies": [{"id": "I9", "kind": "always_true", "where": "prompts/p.py:1-3",
                                   "what": "恒真判定", "why": "与结果无关"}]}
    data = score.build_priority(_map(), root=_root(tmp_path), findings=findings)
    x = data["issues"][0]
    assert x["action"] == "delete" and x["confidence"] == 0.75
    assert "恒真或与结果无关" in x["confidence_basis"]


def test_hard_evidence_tier_and_deterministic_freeze(tmp_path):
    root = _root(tmp_path)
    audit = {"useless": [{"id": "U1", "name": "loop", "where": "coding_agent.py:5-10",
                          "verdict": "unwired"}]}
    a = score.build_priority(_map(), root=root, audit=audit, hard_ids={"B04"})
    b = score.build_priority(_map(), root=root, audit=audit, hard_ids={"B04"})
    assert a["issues"][0]["confidence"] == 0.90
    assert a["params"]["evidence_tiers"]["hard"] == 0.90
    assert a["freeze"]["priority_hash"] == b["freeze"]["priority_hash"]
    c = score.build_priority(_map(), root=root, audit=audit, baselines={"k": 100})
    assert a["issues"][0]["score"] != c["issues"][0]["score"]
    assert a["freeze"]["priority_hash"] != c["freeze"]["priority_hash"]


def test_delete_queue_listed_before_modify_and_apply_order_is_modify_first(tmp_path):
    audit = {"useless": [{"id": "U1", "where": "coding_agent.py:5-10", "verdict": "unwired"}]}
    findings = {"inefficiencies": [{"id": "I1", "kind": "costly", "where": "tools/t.py:10-30",
                                   "what": "x", "why": "y"}]}
    data = score.build_priority(_map(), root=_root(tmp_path), audit=audit, findings=findings)
    assert [x["issue_id"] for x in data["issues"]] == ["U1", "I1"]
    assert data["issues"][0]["rank"] == 1 and data["issues"][1]["rank"] == 2
    i1 = next(x for x in data["issues"] if x["issue_id"] == "I1")
    u1 = next(x for x in data["issues"] if x["issue_id"] == "U1")
    assert i1["apply_order"] == 1 and u1["apply_order"] == 2
    md = score.markdown(data)
    assert "删除队列" in md and "改写队列" in md


def test_indented_method_where_is_measurable(tmp_path):
    root = _root(tmp_path)
    (root / "cls.py").write_text(
        "class C:\n    def m(self):\n        a = 1\n        b = 2\n        return a + b\n",
        encoding="utf-8",
    )
    m = _map()
    m["atoms"].append({"id": "a5", "path": "cls.py", "symbol": "C.m", "kind": "method",
                       "ranges": [[2, 5]], "k_lines_nb": 4, "protected": False})
    m["blocks"].append({"id": "B05", "name": "method", "layer": "L4", "status": "candidate",
                        "atom_ids": ["a5"], "features": {"k_lines_nb": 4, "visible_tokens_est": 0,
                                                         "static_ref_blocks": 0, "static_mentions": 0}})
    audit = {"useless": [{"id": "U2", "where": "cls.py:2-5", "verdict": "unwired"}]}
    data = score.build_priority(m, root=root, audit=audit)
    x = data["issues"][0]
    expected = kcount.count_lines_nb("def m(self):\n    a = 1\n    b = 2\n    return a + b")
    assert x["k_measured"] is True and x["target_k"] == expected and x["score"] > 0


def test_overlapping_locations_are_merged_and_incomplete_measure_is_flagged(tmp_path):
    root = _root(tmp_path)
    k, ok = score._measure_locs_k(root, ["tools/t.py:10-20", "tools/t.py:15-30"])
    alone, _ = score._measure_locs_k(root, ["tools/t.py:10-30"])
    assert ok is True and k == alone
    k2, ok2 = score._measure_locs_k(root, ["tools/t.py:10-30", "missing.py:1-5"])
    assert ok2 is False and k2 == alone
    _, ok3 = score._measure_locs_k(root, ["tools/t.py:999-1000"])
    assert ok3 is False


def test_s2_noop_kind_from_pipeline_is_strong_and_delete(tmp_path):
    # kind after impl._norm_kind (e.g. always_true -> noop) must stay on the strong/delete path.
    findings = {"inefficiencies": [{"id": "I3", "kind": "noop", "where": "prompts/p.py:1-3",
                                    "what": "恒真", "why": "无人使用"}]}
    data = score.build_priority(_map(), root=_root(tmp_path), findings=findings)
    x = data["issues"][0]
    assert x["action"] == "delete" and x["queue"] == "delete" and x["confidence"] == 0.75


def test_chunk_validator_blocks_missing_split_and_mixed_protection():
    validate = blockmap._chunk_validate({"a1", "a2", "a3"}, {"a3"}, [["a1", "a2"]])
    ok = {"blocks": [
        {"name": "g", "layer": "L2", "atoms": ["a1", "a2"]},
        {"name": "p", "layer": "L0", "atoms": ["a3"]},
    ]}
    assert validate(ok) == []
    split = {"blocks": [
        {"name": "x", "layer": "L2", "atoms": ["a1"]},
        {"name": "y", "layer": "L2", "atoms": ["a2"]},
        {"name": "p", "layer": "L0", "atoms": ["a3"]},
    ]}
    assert any("硬耦合" in e for e in validate(split))
    mixed = {"blocks": [{"name": "m", "layer": "L2", "atoms": ["a1", "a2", "a3"]}]}
    assert any("保护" in e for e in validate(mixed))
    missing = {"blocks": [{"name": "g", "layer": "L2", "atoms": ["a1", "a2"]}]}
    assert any("未被任何块覆盖" in e for e in validate(missing))


def test_rewrite_uses_own_issue_gain_and_zero_stays_zero(tmp_path):
    findings = {"inefficiencies": [
        {"id": "I1", "kind": "costly", "where": "tools/t.py:10-20", "what": "x", "why": "y"},
        {"id": "I2", "kind": "costly", "where": "tools/t.py:21-30", "what": "x", "why": "y"},
    ]}
    est = score.build_priority(_map(), root=_root(tmp_path), findings=findings,
                               gains={"I1": {"t_save_frac": 0.05, "l_save_frac": 0.0},
                                      "I2": {"t_save_frac": 0.0, "l_save_frac": 0.0},
                                      "B02": {"t_save_frac": 0.3}})
    i1, i2 = sorted(est["issues"], key=lambda z: z["issue_id"])
    assert abs(i1["benefit"] - 0.05) < 1e-6 and i1["benefit_source"] == "llm_est"
    assert i2["benefit"] == 0.0 and i2["benefit_source"] == "unmeasured"
    assert i1["queue_rank"] == 1 and i2["queue_rank"] == 2


def test_score_cli_reads_gains_from_solutions_by_default(tmp_path):
    import json
    from types import SimpleNamespace
    from squeeze import cli

    root = _root(tmp_path)
    out = tmp_path / "run"
    out.mkdir()
    (out / "00_block_map.json").write_text(json.dumps(_map(), ensure_ascii=False), encoding="utf-8")
    (out / "02_impl_findings.json").write_text(json.dumps({"inefficiencies": [
        {"id": "I1", "kind": "costly", "where": "tools/t.py:10-30", "what": "x", "why": "y"},
    ]}, ensure_ascii=False), encoding="utf-8")
    (out / "03_solutions.json").write_text(json.dumps({"solutions": [
        {"problem_id": "I1", "type": "rewrite",
         "targets": [{"path": "tools/t.py", "symbol": "t", "start": 10, "end": 30}],
         "gain_est": {"k_save": 1, "t_save_frac": 0.05, "l_save_frac": 0.0, "basis": "b"}},
    ]}, ensure_ascii=False), encoding="utf-8")
    args = SimpleNamespace(
        agent_dir=str(root), out=str(out), map=None, goal="mix", alpha=0.5,
        gains=None, costs=None, entry=None, audit=None, findings=None, metrics=None,
        baseline_k=32, baseline_tokens=None, baseline_seconds=None,
    )
    assert cli.cmd_score(args) == 0
    data = json.loads((out / "05_priority.json").read_text(encoding="utf-8"))
    x = data["issues"][0]
    assert abs(x["benefit"] - 0.05) < 1e-6 and x["benefit_source"] == "llm_est"


def test_rewrite_uses_k_save_share_when_larger_than_time_share(tmp_path):
    findings = {"inefficiencies": [
        {"id": "I1", "kind": "duplicate", "where": "tools/t.py:10-30", "what": "x", "why": "y"},
    ]}
    root = _root(tmp_path)
    est = score.build_priority(_map(), root=root, findings=findings,
                               gains={"I1": {"k_save": 8, "t_save_frac": 0.0, "l_save_frac": 0.0}})
    x = est["issues"][0]
    assert abs(x["benefit"] - 8 / 32) < 1e-6 and x["benefit_source"] == "llm_k" and x["score"] > 0
    neg = score.build_priority(_map(), root=root, findings=findings,
                               gains={"I1": {"k_save": -8, "t_save_frac": 0.0, "l_save_frac": 0.0}})
    assert neg["issues"][0]["benefit"] == 0.0 and neg["issues"][0]["benefit_source"] == "unmeasured"


def test_issues_in_protected_blocks_or_unmapped_are_excluded_not_scored(tmp_path):
    audit = {"useless": [{"id": "U1", "where": "coding_agent.py:1-3", "verdict": "unwired"}]}
    findings = {"inefficiencies": [
        {"id": "I1", "kind": "costly", "where": "tools/t.py:10-20", "what": "x", "why": "y"},
        {"id": "I2", "kind": "costly", "where": "missing.py:1-2", "what": "x", "why": "y"},
    ]}
    root = _root(tmp_path)
    data = score.build_priority(_map(), root=root, audit=audit, findings=findings)
    assert [x["issue_id"] for x in data["issues"]] == ["I1"]
    dropped = {x["issue_id"]: x for x in data["excluded_issues"]}
    assert set(dropped) == {"U1", "I2"}
    assert "B03" in dropped["U1"]["reason"] and "保护" in dropped["U1"]["reason"]
    assert "未定位" in dropped["I2"]["reason"]
    again = score.build_priority(_map(), root=root, audit=audit, findings=findings)
    assert data["freeze"]["priority_hash"] == again["freeze"]["priority_hash"]
    md = score.markdown(data)
    assert "未参与排序的问题" in md and "U1" in md and "I2" in md


def test_resource_gain_uses_equivalent_time_share_and_labels_it(tmp_path):
    findings = {"inefficiencies": [
        {"id": "I1", "kind": "costly", "where": "tools/t.py:10-20", "what": "x", "why": "y"},
    ]}
    est = score.build_priority(
        _map(), root=_root(tmp_path), findings=findings,
        gains={"I1": {"gain_kind": "resource", "k_save": 0, "t_save_frac": 0.0, "l_save_frac": 0.004}},
    )
    x = est["issues"][0]
    assert abs(x["benefit"] - 0.004) < 1e-6 and x["benefit_source"] == "llm_resource"
    plain = score.build_priority(
        _map(), root=_root(tmp_path / "plain"), findings=findings,
        gains={"I1": {"k_save": 0, "t_save_frac": 0.0, "l_save_frac": 0.004}},
    )
    assert plain["issues"][0]["benefit_source"] == "llm_est"


def test_rewrite_weight_and_floor_follow_impl_score_but_delete_stays_one(tmp_path):
    findings = {
        "function_scores": {
            "F1": {"impl_score": 2, "score_basis": "差"},
            "F2": {"impl_score": 9, "score_basis": "好"},
        },
        "inefficiencies": [
            {"id": "I1", "function_id": "F1", "kind": "costly", "where": "tools/t.py:10-20", "what": "x", "why": "y"},
            {"id": "I2", "function_id": "F2", "kind": "costly", "where": "tools/t.py:21-30", "what": "x", "why": "y"},
        ],
    }
    root = _root(tmp_path)
    data = score.build_priority(_map(), root=root, findings=findings)
    i1 = next(x for x in data["issues"] if x["issue_id"] == "I1")
    i2 = next(x for x in data["issues"] if x["issue_id"] == "I2")
    assert i1["impl_score"] == 2 and abs(i1["impl_weight"] - 1.4) < 1e-9
    assert i2["impl_score"] == 9 and abs(i2["impl_weight"] - 1.05) < 1e-9
    assert i1["benefit_source"] == "llm_score_floor" and abs(i1["benefit"] - 0.008) < 1e-9
    assert i2["benefit_source"] == "llm_score_floor" and abs(i2["benefit"] - 0.001) < 1e-9
    assert i1["queue"] == "modify" and i1["queue_rank"] == 1 and i2["queue_rank"] == 2
    expect = round(i1["tau"] * i1["confidence"] * i1["benefit"] * i1["impl_weight"] / (1 + i1["rho"]), 6)
    assert abs(i1["score"] - expect) < 1e-6 and i1["score"] > i2["score"]
    assert score._impl_weight(None) == 1.0 and score._impl_weight(10) == 1.0
    assert score._score_floor(None) == 0.0 and score._score_floor(10) == 0.0
    audit = {
        "functions": [{"id": "F3", "where": ["coding_agent.py:5-10"], "code_blocks": []}],
        "useless": [{"id": "U1", "where": "coding_agent.py:5-10", "verdict": "unwired"}],
    }
    dele = score.build_priority(_map(), root=root, audit=audit, findings={
        "function_scores": {"F3": {"impl_score": 2, "score_basis": "差", "disposition": "delete"}}})
    u = dele["issues"][0]
    assert u["action"] == "delete" and u["impl_score"] == 2 and u["impl_weight"] == 1.0


def test_s1_useless_stays_delete_even_when_card_disposition_is_rewrite(tmp_path):
    audit = {
        "functions": [{"id": "F1", "where": ["coding_agent.py:5-10"], "code_blocks": [{"where": ["coding_agent.py:5-10"]}]}],
        "useless": [{"id": "U1", "name": "loop", "where": "coding_agent.py:5-10", "verdict": "superseded"}],
    }
    findings = {"function_scores": {"F1": {"impl_score": 4, "score_basis": "b", "disposition": "rewrite"}}}
    gains = {"U1": {"k_save": 0, "t_save_frac": 0.03, "l_save_frac": 0.0}}
    root = _root(tmp_path)
    data = score.build_priority(_map(), root=root, audit=audit,
                                findings=findings, gains=gains)
    x = data["issues"][0]
    assert x["action"] == "delete" and x["queue"] == "delete"
    assert x["impl_score"] == 4 and x["impl_weight"] == 1.0
    assert x["card_disposition"] == "rewrite"
    assert x["benefit_source"] == "program_k"
    plain = score.build_priority(_map(), root=root, audit=audit)
    assert plain["issues"][0]["action"] == "delete" and plain["issues"][0]["card_disposition"] == ""
    keep = score.build_priority(_map(), root=root, audit=audit, findings={
        "function_scores": {"F1": {"impl_score": 4, "score_basis": "b", "disposition": "delete"}}})
    assert keep["issues"][0]["action"] == "delete" and keep["issues"][0]["card_disposition"] == "delete"
