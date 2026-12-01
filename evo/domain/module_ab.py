from __future__ import annotations

import math
from typing import Mapping

from evo.contracts.v4 import ModuleABResult


class ModuleABError(ValueError):
    """Module AB input is malformed."""


def _number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ModuleABError(f"{name} must be a number: {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ModuleABError(f"{name} must be finite: {value!r}")
    return number


def rank_modules(
    baseline_s: float,
    modules: Mapping[str, float],
    *,
    delta: float,
) -> tuple[ModuleABResult, ...]:
    """Screen each module independently; regressions roll back."""
    baseline = _number("baseline_s", baseline_s)
    margin = _number("delta", delta)
    if margin < 0:
        raise ModuleABError("delta must be non-negative")
    if not isinstance(modules, Mapping) or not modules:
        raise ModuleABError("modules must be a non-empty mapping")
    rows: list[ModuleABResult] = []
    for module, value in modules.items():
        if not isinstance(module, str) or not module:
            raise ModuleABError(f"invalid module name: {module!r}")
        candidate = _number(f"modules[{module!r}]", value)
        non_inferior = candidate >= baseline - margin
        rows.append(
            ModuleABResult(
                module=module,
                baseline_s=baseline,
                candidate_s=candidate,
                non_inferior=non_inferior,
                merged=False,
                merge_retest=None,
                rollback=not non_inferior,
            )
        )
    return tuple(sorted(rows, key=lambda row: row.module))
