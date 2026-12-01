from __future__ import annotations

from typing import Sequence

from evo.contracts.v4 import CascadeResult


class CascadeError(ValueError):
    """Cascade input is malformed."""


def summarize_cascade(
    candidate_id: str,
    *,
    screen_pass: bool,
    full_pass: bool | None,
    screen_tasks: Sequence[str],
    screen_k: int,
    full_k: int | None = None,
    prereg_hash: str = "",
) -> CascadeResult:
    """Record cheap-screen vs full-eval decisions without hiding false accepts."""
    if not isinstance(candidate_id, str) or not candidate_id.strip():
        raise CascadeError("candidate_id must be a non-empty string")
    tasks = tuple(screen_tasks)
    if not tasks or any(not isinstance(task, str) or not task for task in tasks):
        raise CascadeError("screen_tasks must contain non-empty strings")
    if len(set(tasks)) != len(tasks):
        raise CascadeError("screen_tasks contain a duplicate")
    for name, value in (("screen_k", screen_k), ("full_k", full_k)):
        if value is None and name == "full_k":
            continue
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise CascadeError(f"{name} must be a positive integer")
    if not isinstance(screen_pass, bool):
        raise CascadeError("screen_pass must be a bool")
    if full_pass is not None and not isinstance(full_pass, bool):
        raise CascadeError("full_pass must be a bool or None")
    if full_pass is None:
        false_accept = None
        false_reject = None
    else:
        false_accept = screen_pass and not full_pass
        false_reject = (not screen_pass) and full_pass
    return CascadeResult(
        candidate_id=candidate_id,
        screen_tasks=tasks,
        screen_k=screen_k,
        screen_result={"pass": screen_pass},
        full_k=full_k,
        full_result=None if full_pass is None else {"pass": full_pass},
        false_accept=false_accept,
        false_reject=false_reject,
        prereg_hash=prereg_hash,
    )
