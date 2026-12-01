from __future__ import annotations

from pathlib import Path

import pytest

from evo.application.candidate import create_candidate
from evo.application.envelopes import EnvelopeError, build_candidate, build_evidence
from evo.contracts.types import KVector


def _candidate(tmp_path: Path):
    subject = tmp_path / "subject"
    subject.mkdir()
    (subject / "a.py").write_text("x = 1\n", encoding="utf-8")
    return create_candidate(subject, tmp_path / "work", "c1")


def test_build_candidate_carries_snapshot(tmp_path: Path):
    workspace = _candidate(tmp_path)

    envelope = build_candidate(
        workspace,
        diff="--- a\n+++ b\n",
        predicted_affected=("t1",),
        mode="F",
        model="deepseek-chat",
        prompt_hash="p",
        mcp_call_ids=("mcp-1",),
        source_refs=("monitor.json",),
        spec_hash="s",
        k_before=KVector(k_lines_nb=10),
        k_after=KVector(k_lines_nb=9),
    )

    assert envelope.snapshot_id == workspace.snapshot_id
    assert envelope.status == "ready_for_r"
    assert envelope.predicted_affected == ("t1",)


def test_build_candidate_rejects_empty_diff(tmp_path: Path):
    with pytest.raises(EnvelopeError, match="diff"):
        build_candidate(
            _candidate(tmp_path),
            diff="",
            predicted_affected=(),
            mode="F",
            model=None,
            prompt_hash=None,
            mcp_call_ids=(),
            source_refs=(),
            spec_hash="s",
            k_before=KVector(),
            k_after=KVector(),
        )


def test_build_evidence_requires_gate_and_hashes():
    envelope = build_evidence(
        "c1",
        protocol_hash="p",
        freeze_hash="f",
        gate_result={"verdict": "accept"},
        replay_status="frozen",
        parallel=None,
        holdout=None,
        k_before=KVector(k_lines_nb=10),
        k_after=KVector(k_lines_nb=9),
        version="v1",
        status="accepted",
    )

    assert envelope.status == "accepted"
    assert envelope.gate_result["verdict"] == "accept"
