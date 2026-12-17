"""Minimal LLM client with per-call token accounting.

Compression costs money, so every call is metered: the report must show
`cost_saved / cost_spent`. A ratio below 1 means the direction is negative and
must be reported as such, not hidden.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field


class LLMError(RuntimeError):
    """Transport or protocol failure; callers must not treat this as a verdict."""


@dataclass
class Meter:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    per_call: list[dict] = field(default_factory=list)

    def add(self, model: str, usage, tag: str) -> None:
        prompt = getattr(usage, "prompt_tokens", 0) or 0
        completion = getattr(usage, "completion_tokens", 0) or 0
        self.calls += 1
        self.prompt_tokens += prompt
        self.completion_tokens += completion
        self.per_call.append(
            {"tag": tag, "model": model, "prompt": prompt, "completion": completion}
        )

    def as_dict(self) -> dict:
        return {
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.prompt_tokens + self.completion_tokens,
        }


class Client:
    """OpenAI-compatible chat client; reads DEEPSEEK_API_KEY / _BASE from env."""

    def __init__(self, model: str | None = None, temperature: float = 0.0):
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover - server has openai
            raise LLMError("openai package required") from exc
        key = os.getenv("DEEPSEEK_API_KEY")
        if not key:
            raise LLMError("DEEPSEEK_API_KEY not set")
        base = os.getenv("DEEPSEEK_API_BASE", "https://ai.ctaigw.cn/v1")
        self._client = OpenAI(base_url=base, api_key=key)
        self.model = model or os.getenv("SQUEEZE_MODEL", "deepseek-v4.1-flash-1214")
        self.temperature = temperature
        self.meter = Meter()

    def ask(self, system: str, user: str, tag: str = "", max_tokens: int | None = None) -> str:
        """Single completion. Returns raw text; JSON parsing is the caller's job."""
        kwargs = {"max_tokens": max_tokens} if max_tokens else {}
        try:
            resp = self._client.chat.completions.create(
                model=self.model,
                temperature=self.temperature,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                **kwargs,
            )
        except Exception as exc:
            raise LLMError(f"request failed: {exc}") from exc
        self.meter.add(self.model, resp.usage, tag)
        if not resp.choices:
            raise LLMError("empty choices")
        content = resp.choices[0].message.content or ""
        if resp.choices[0].finish_reason == "length":
            raise LLMError("response truncated by max_tokens")
        return content

    @staticmethod
    def parse_json(text: str) -> dict:
        """Extract the first JSON object; models sometimes wrap it in prose."""
        start = text.find("{")
        end = text.rfind("}")
        if start < 0 or end <= start:
            raise LLMError("no JSON object in response")
        try:
            return json.loads(text[start : end + 1])
        except json.JSONDecodeError as exc:
            last = exc
        decoder = json.JSONDecoder()
        for i, ch in enumerate(text):
            if ch != "{":
                continue
            try:
                obj, _ = decoder.raw_decode(text, i)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                return obj
        raise LLMError(f"bad JSON: {last}") from last
