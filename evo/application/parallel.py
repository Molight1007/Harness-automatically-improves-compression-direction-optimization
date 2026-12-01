from __future__ import annotations

import math
import statistics
from typing import Sequence

from evo.contracts.v4 import ParallelResult
from evo.domain.stats import paired_bootstrap_diff


class ParallelError(ValueError):
    """Parallel comparison input is malformed."""


def _scores(name: str, values: Sequence[float], expected: int) -> tuple[float, ...]:
    if isinstance(values, (str, bytes)):
        raise ParallelError(f"{name} must be a sequence of numbers")
    numbers = tuple(float(value) for value in values)
    if len(numbers) != expected:
        raise ParallelError(
            f"{name} expected {expected} trials, got {len(numbers)}"
        )
    for value in numbers:
        if not math.isfinite(value):
            raise ParallelError(f"{name} contains a non-finite score")
    return numbers


def _p95(values: Sequence[float]) -> float:
    ordered = sorted(values)
    index = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return ordered[index]


def summarize_parallel(
    tasks: Sequence[str],
    *,
    k: int,
    baseline_s: Sequence[float],
    candidate_s: Sequence[float],
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> ParallelResult:
    """Compare candidate and baseline under the same trial budget."""
    task_ids = tuple(tasks)
    if not task_ids:
        raise ParallelError("tasks must not be empty")
    if any(not isinstance(task, str) or not task for task in task_ids):
        raise ParallelError("tasks must contain non-empty strings")
    if len(set(task_ids)) != len(task_ids):
        raise ParallelError("tasks contain a duplicate")
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ParallelError("k must be a positive integer")
    expected = len(task_ids) * k
    baseline = _scores("baseline_s", baseline_s, expected)
    candidate = _scores("candidate_s", candidate_s, expected)
    baseline_means = tuple(
        statistics.fmean(baseline[index * k : (index + 1) * k])
        for index in range(len(task_ids))
    )
    candidate_means = tuple(
        statistics.fmean(candidate[index * k : (index + 1) * k])
        for index in range(len(task_ids))
    )
    interval = paired_bootstrap_diff(
        baseline_means,
        candidate_means,
        n_boot=n_boot,
        alpha=alpha,
        seed=seed,
    )
    candidate_mean = statistics.fmean(candidate_means)
    return ParallelResult(
        tasks=task_ids,
        k=k,
        baseline_s=baseline_means,
        candidate_s=candidate_means,
        ci={
            "estimate": interval.estimate,
            "low": interval.low,
            "high": interval.high,
        },
        candidate_exceeds_p95=candidate_mean > _p95(baseline_means),
    )
