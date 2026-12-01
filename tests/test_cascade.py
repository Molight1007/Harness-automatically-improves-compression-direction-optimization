from __future__ import annotations

from evo.domain.cascade import summarize_cascade


def test_cascade_full_pass_has_no_error():
    result = summarize_cascade(
        "c1",
        screen_pass=True,
        full_pass=True,
        screen_tasks=("t1",),
        screen_k=1,
        full_k=3,
        prereg_hash="p",
    )

    assert result.false_accept is False
    assert result.false_reject is False


def test_cascade_screen_pass_full_fail_is_false_accept():
    result = summarize_cascade(
        "c1",
        screen_pass=True,
        full_pass=False,
        screen_tasks=("t1",),
        screen_k=1,
        full_k=3,
    )

    assert result.false_accept is True
    assert result.false_reject is False


def test_cascade_screen_fail_full_pass_is_false_reject():
    result = summarize_cascade(
        "c1",
        screen_pass=False,
        full_pass=True,
        screen_tasks=("t1",),
        screen_k=1,
        full_k=3,
    )

    assert result.false_accept is False
    assert result.false_reject is True


def test_cascade_without_full_run_is_not_verdict():
    result = summarize_cascade(
        "c1",
        screen_pass=True,
        full_pass=None,
        screen_tasks=("t1",),
        screen_k=1,
    )

    assert result.false_accept is None
    assert result.false_reject is None
