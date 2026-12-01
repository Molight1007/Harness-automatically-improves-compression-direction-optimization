from __future__ import annotations

import pytest

from evo.application.parallel import ParallelError, summarize_parallel


def test_parallel_candidate_beats_baseline_floor():
    result = summarize_parallel(
        ("t1", "t2"),
        k=3,
        baseline_s=(0, 0, 0, 0, 0, 0),
        candidate_s=(1, 1, 1, 1, 1, 1),
        n_boot=200,
    )

    assert result.candidate_exceeds_p95 is True
    assert result.ci["estimate"] > 0


def test_parallel_candidate_does_not_beat_baseline_floor():
    result = summarize_parallel(
        ("t1", "t2"),
        k=3,
        baseline_s=(1, 1, 1, 1, 1, 1),
        candidate_s=(0, 0, 0, 0, 0, 0),
        n_boot=200,
    )

    assert result.candidate_exceeds_p95 is False
    assert result.ci["estimate"] < 0


def test_parallel_rejects_wrong_trial_count():
    with pytest.raises(ParallelError, match="expected"):
        summarize_parallel(
            ("t1", "t2"),
            k=3,
            baseline_s=(0, 0, 0),
            candidate_s=(1, 1, 1),
            n_boot=200,
        )


def test_parallel_rejects_duplicate_tasks():
    with pytest.raises(ParallelError, match="duplicate"):
        summarize_parallel(
            ("t1", "t1"),
            k=1,
            baseline_s=(0, 0),
            candidate_s=(1, 1),
            n_boot=200,
        )
