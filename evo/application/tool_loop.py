from __future__ import annotations

import json
from typing import Callable, Mapping


class ToolLoopError(ValueError):
    """Tool-loop input is malformed."""


def _json_object(text: str) -> dict[str, object] | None:
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            return None
        try:
            payload = json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            return None
    return payload if isinstance(payload, dict) else None


def run_tool_loop(
    model: Callable[[str, str], str],
    system: str,
    prompt: str,
    tools: Mapping[str, Callable[[dict[str, object]], object]],
    *,
    max_steps: int = 4,
) -> dict[str, object]:
    """Let the model call allowlisted tools, then return one final object."""
    if not callable(model):
        raise ToolLoopError("model must be callable")
    if not isinstance(tools, Mapping):
        raise ToolLoopError("tools must be a mapping")
    if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps <= 0:
        raise ToolLoopError("max_steps must be a positive integer")
    trace: list[dict[str, object]] = []
    current = prompt
    for step in range(max_steps):
        try:
            raw = model(current, system)
        except Exception as exc:  # noqa: BLE001 - model failure is not a verdict
            return {"final": None, "trace": trace, "error": f"model: {exc}"}
        payload = _json_object(str(raw))
        if payload is None:
            return {"final": None, "trace": trace, "error": "invalid_output"}
        if "final" in payload:
            return {"final": payload["final"], "trace": trace, "steps": step + 1}
        name = payload.get("tool")
        arguments = payload.get("arguments", {})
        if not isinstance(name, str) or name not in tools:
            return {"final": None, "trace": trace, "error": "tool not allowed"}
        if not isinstance(arguments, dict):
            return {"final": None, "trace": trace, "error": "invalid_arguments"}
        try:
            result = tools[name](arguments)
        except Exception as exc:  # noqa: BLE001 - tool failure is reported to model
            result = {"error": str(exc)}
        trace.append({"tool": name, "arguments": arguments, "result": result})
        current = (
            prompt
            + "\n\nTOOL RESULT\n"
            + json.dumps(
                {"tool": name, "arguments": arguments, "result": result},
                ensure_ascii=False,
                default=str,
            )[:20_000]
        )
    return {"final": None, "trace": trace, "error": "max_steps"}
