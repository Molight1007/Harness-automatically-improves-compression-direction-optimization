from __future__ import annotations

from pathlib import Path

import pytest

from evo.application.faultcase import (
    FrozenCaseError,
    TrialFailure,
    create_frozen_case,
    read_frozen_case,
    replay_frozen_case,
    write_frozen_case,
)


def _failure() -> TrialFailure:
    return TrialFailure(
        trial_id="trial-1",
        task_id="task-1",
        status="completed",
        reward=0.0,
        trace="step 1 failed\n",
    )


def _case():
    return create_frozen_case(
        "case-1",
        _failure(),
        model="deepseek-chat",
        prompt_hash="p",
        retrieval_hash="r",
        tool_returns_hash="t",
        env_image="ubuntu-24.04",
        expect={"status": "fail"},
    )


def test_frozen_case_roundtrip(tmp_path: Path):
    write_frozen_case(tmp_path, _case())

    loaded = read_frozen_case(tmp_path, "case-1")

    assert loaded.task_id == "task-1"
    assert loaded.expect == {"status": "fail"}
    assert loaded.replay_status == "broken"
    assert loaded.replay_10of10 is False


def test_create_requires_expect():
    with pytest.raises(FrozenCaseError, match="expect"):
        create_frozen_case(
            "case-1",
            _failure(),
            model="m",
            prompt_hash="p",
            retrieval_hash="r",
            tool_returns_hash="t",
            env_image="img",
            expect={},
        )


def test_replay_10_of_10_is_frozen():
    result = replay_frozen_case(_case(), lambda case: True)

    assert result.replay_10of10 is True
    assert result.replay_status == "frozen"


def test_replay_9_of_10_is_drifted():
    calls = iter([True] * 9 + [False])

    result = replay_frozen_case(_case(), lambda case: next(calls))

    assert result.replay_10of10 is False
    assert result.replay_status == "drifted"


def test_replay_runner_error_is_broken():
    def runner(case):
        raise RuntimeError("tool changed")

    result = replay_frozen_case(_case(), runner)

    assert result.replay_status == "broken"
    assert result.replay_10of10 is False
