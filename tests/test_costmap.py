"""Offline tests for the LLM per-block token cost estimate (run on server only)."""

from __future__ import annotations

from squeeze import costmap


def test_validator_requires_every_candidate_and_nonnegative():
    validate = costmap._validator({"B01", "B02"})
    assert validate({"costs": [
        {"block_id": "B01", "tokens_per_task": 100, "basis": "a"},
        {"block_id": "B02", "tokens_per_task": 0, "basis": "b"},
    ]}) == []
    errs = validate({"costs": [{"block_id": "B01", "tokens_per_task": -1}]})
    assert any("不能为负" in x for x in errs) and any("缺 token 估计" in x for x in errs)
    errs2 = validate({"costs": [{"block_id": "B99", "tokens_per_task": 1}]})
    assert any("不在候选块" in x for x in errs2)


def test_finalize_share_with_and_without_baseline():
    data = {"costs": [
        {"block_id": "B01", "tokens_per_task": 300, "basis": "提示词每次发送"},
        {"block_id": "B02", "tokens_per_task": 100, "basis": "说明"},
    ]}
    base = costmap._finalize(data, 400)
    assert base["normalization"] == "baseline" and base["total_tokens_per_task"] == 400.0
    assert base["costs"]["B01"]["share"] == 0.75 and base["costs"]["B02"]["share"] == 0.25
    pool = costmap._finalize(data, None)
    assert pool["normalization"] == "pool_share"
    assert pool["costs"]["B01"]["share"] == 0.75 and pool["costs"]["B02"]["share"] == 0.25
