from __future__ import annotations

import json
import math
from typing import Callable, Mapping

from evo.contracts.v4 import ReflectionNote


class ReflectionError(ValueError):
    """Reflection input is malformed."""


def _empty(round_no: int) -> ReflectionNote:
    return ReflectionNote(round_no, "", (), "", (), 0.0)


def reflect(
    round_no: int,
    traces: Mapping[str, str],
    per_task: Mapping[str, float],
    *,
    model: Callable[[str, str], str],
) -> ReflectionNote:
    """Ask the model for one failure pattern and an attributable direction."""
    if isinstance(round_no, bool) or not isinstance(round_no, int) or round_no < 0:
        raise ReflectionError("round must be a non-negative integer")
    if not callable(model):
        raise ReflectionError("model must be callable")
    prompt = "\n\n".join(
        [
            "=== FAILURE TRACES ===",
            json.dumps(dict(traces), ensure_ascii=False, indent=1)[:60_000],
            "=== PER-TASK SCORES ===",
            json.dumps(dict(per_task), ensure_ascii=False, indent=1)[:20_000],
            "=== TASK ===",
            "Return one JSON object with failure_pattern, proposed_direction, "
            "predicted_affected, confidence and evidence.",
        ]
    )
    try:
        raw = model(prompt, "You are a failure-reflection analyst.")
    except Exception:  # noqa: BLE001 - reflection is best-effort
        return _empty(round_no)
    text = str(raw)
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            return _empty(round_no)
        try:
            payload = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return _empty(round_no)
    if not isinstance(payload, dict):
        return _empty(round_no)
    pattern = str(payload.get("failure_pattern") or "").strip()
    direction = str(payload.get("proposed_direction") or "").strip()
    affected = payload.get("predicted_affected")
    predicted = tuple(
        str(task) for task in affected if isinstance(task, str) and task
    ) if isinstance(affected, list) else ()
    evidence = payload.get("evidence")
    refs = tuple(
        str(item) for item in evidence if isinstance(item, str) and item
    ) if isinstance(evidence, list) else tuple(sorted(traces))
    confidence = payload.get("confidence")
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        confidence = 0.0
    value = float(confidence)
    if not math.isfinite(value) or not 0 <= value <= 1:
        value = 0.0
    return ReflectionNote(
        round=round_no,
        failure_pattern=pattern,
        evidence=refs,
        proposed_direction=direction,
        predicted_affected=predicted,
        confidence=value,
    )
