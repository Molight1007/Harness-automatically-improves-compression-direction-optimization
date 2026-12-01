from __future__ import annotations

import json

from evo.domain.reflection import reflect


def test_reflect_parses_structured_note():
    def model(prompt: str, system: str) -> str:
        assert "failure" in prompt
        return json.dumps(
            {
                "failure_pattern": "fixed_wait",
                "proposed_direction": "poll the command",
                "predicted_affected": ["t1"],
                "confidence": 0.8,
                "evidence": ["run-1"],
            }
        )

    note = reflect(
        2,
        {"t1": "step 1 timed out"},
        {"t1": 0.0},
        model=model,
    )

    assert note.round == 2
    assert note.failure_pattern == "fixed_wait"
    assert note.proposed_direction == "poll the command"
    assert note.predicted_affected == ("t1",)
    assert note.confidence == 0.8


def test_reflect_returns_empty_note_on_bad_output():
    note = reflect(0, {"t1": "x"}, {"t1": 0.0}, model=lambda prompt, system: "no json")

    assert note.failure_pattern == ""
    assert note.confidence == 0.0
