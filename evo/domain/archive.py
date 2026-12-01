from __future__ import annotations

import statistics
from typing import Mapping, Sequence

from evo.contracts.types import KVector
from evo.contracts.v4 import ArchiveEntry


class ArchiveError(ValueError):
    """Archive entry or archive operation is malformed."""


def make_entry(
    candidate_id: str,
    parent_id: str | None,
    per_task_scores: Mapping[str, float],
    *,
    cost: float,
    k: KVector,
    round: int,
    edits: Sequence[Mapping[str, object]] = (),
) -> ArchiveEntry:
    """Build an archive entry from measured per-task scores and K."""
    if not isinstance(candidate_id, str) or not candidate_id.strip():
        raise ArchiveError("candidate_id must be a non-empty string")
    if parent_id is not None and (not isinstance(parent_id, str) or not parent_id):
        raise ArchiveError("parent_id must be a non-empty string or None")
    if not isinstance(per_task_scores, Mapping) or not per_task_scores:
        raise ArchiveError("per_task_scores must be a non-empty mapping")
    scores: dict[str, float] = {}
    for task, value in per_task_scores.items():
        if not isinstance(task, str) or not task:
            raise ArchiveError(f"invalid task id: {task!r}")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ArchiveError(f"score for {task!r} must be numeric")
        scores[task] = float(value)
    if isinstance(cost, bool) or not isinstance(cost, (int, float)):
        raise ArchiveError("cost must be numeric")
    if not isinstance(k, KVector):
        raise ArchiveError("k must be a KVector")
    if isinstance(round, bool) or not isinstance(round, int) or round < 0:
        raise ArchiveError("round must be a non-negative integer")
    return ArchiveEntry(
        candidate_id=candidate_id,
        parent_id=parent_id,
        per_task_scores=scores,
        s=statistics.fmean(scores.values()),
        c=float(cost),
        k=k,
        round=round,
        edits=tuple(dict(edit) for edit in edits),
    )


def admit(
    entry: ArchiveEntry,
    parent: ArchiveEntry | None,
    *,
    max_k_growth: int = 0,
) -> ArchiveEntry:
    """Apply K pressure; a too-large child cannot enter the frontier."""
    if not isinstance(entry, ArchiveEntry):
        raise ArchiveError("entry must be an ArchiveEntry")
    if parent is not None and not isinstance(parent, ArchiveEntry):
        raise ArchiveError("parent must be an ArchiveEntry or None")
    if isinstance(max_k_growth, bool) or not isinstance(max_k_growth, int) or max_k_growth < 0:
        raise ArchiveError("max_k_growth must be a non-negative integer")
    if parent is not None and entry.k.k_lines_nb > parent.k.k_lines_nb + max_k_growth:
        return ArchiveEntry(
            **{**entry.__dict__, "status": "k_blocked"}
        )
    return entry


def _dominates(first: ArchiveEntry, second: ArchiveEntry) -> bool:
    tasks = set(first.per_task_scores) | set(second.per_task_scores)
    strictly_better = False
    for task in tasks:
        left = first.per_task_scores.get(task, 0.0)
        right = second.per_task_scores.get(task, 0.0)
        if left < right:
            return False
        if left > right:
            strictly_better = True
    return strictly_better


def pareto_front(entries: Sequence[ArchiveEntry]) -> tuple[ArchiveEntry, ...]:
    """Return non-dominated frontier entries, excluding k_blocked entries."""
    if not isinstance(entries, Sequence) or isinstance(entries, (str, bytes)):
        raise ArchiveError("entries must be a sequence")
    eligible = [entry for entry in entries if entry.status == "frontier"]
    front = [
        entry
        for entry in eligible
        if not any(_dominates(other, entry) for other in eligible if other is not entry)
    ]
    return tuple(sorted(front, key=lambda entry: entry.candidate_id))
