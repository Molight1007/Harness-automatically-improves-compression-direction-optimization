from __future__ import annotations

import json

from evo.application.tool_loop import run_tool_loop


def test_tool_loop_executes_tool_then_returns_final():
    calls = []
    responses = iter(
        [
            json.dumps({"tool": "repo", "arguments": {"root": "."}}),
            json.dumps({"final": {"summary": "done"}}),
        ]
    )

    def model(prompt: str, system: str) -> str:
        return next(responses)

    def repo(arguments):
        calls.append(arguments)
        return {"files": 3}

    result = run_tool_loop(model, "system", "prompt", {"repo": repo})

    assert calls == [{"root": "."}]
    assert result["final"] == {"summary": "done"}
    assert result["trace"][0]["tool"] == "repo"


def test_tool_loop_rejects_unknown_tool():
    def model(prompt: str, system: str) -> str:
        return json.dumps({"tool": "shell", "arguments": {"cmd": "rm -rf"}})

    result = run_tool_loop(model, "system", "prompt", {})

    assert result["error"] == "tool not allowed"
    assert result["trace"] == []


def test_tool_loop_stops_at_max_steps():
    def model(prompt: str, system: str) -> str:
        return json.dumps({"tool": "repo", "arguments": {}})

    result = run_tool_loop(
        model,
        "system",
        "prompt",
        {"repo": lambda arguments: {"ok": True}},
        max_steps=2,
    )

    assert result["error"] == "max_steps"
    assert len(result["trace"]) == 2
