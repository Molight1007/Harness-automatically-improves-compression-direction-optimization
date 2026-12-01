from __future__ import annotations

import asyncio
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

READ_ONLY_TOOLS = frozenset(
    {
        "evo_repo_inspect",
        "evo_measure_k",
        "evo_ledger_read",
        "evo_frozen_case_get",
        "evo_gate_eval",
        "evo_office_inspect",
    }
)
WRITE_TOOLS = frozenset({"evo_candidate_write", "evo_candidate_compile"})


class MCPError(RuntimeError):
    """A read-only MCP call failed or was not allowed."""


def _digest(value: object) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _error_text(exc: BaseException) -> str:
    if isinstance(exc, BaseExceptionGroup):
        parts = [_error_text(item) for item in exc.exceptions]
        return "; ".join(part for part in parts if part)
    return str(exc)


def _payload(result: Any) -> dict[str, object]:
    structured = getattr(result, "structuredContent", None)
    if isinstance(structured, dict):
        if set(structured) == {"result"} and isinstance(structured["result"], dict):
            return structured["result"]
        return structured
    texts: list[str] = []
    for item in getattr(result, "content", []) or []:
        text = getattr(item, "text", None)
        if not isinstance(text, str) or not text:
            continue
        if getattr(result, "isError", False):
            texts.append(text)
            continue
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            texts.append(text)
            continue
        if isinstance(parsed, dict):
            return parsed
        texts.append(text)
    if getattr(result, "isError", False):
        raise MCPError("; ".join(texts) or "MCP tool returned an error")
    return {"content": texts}


class MCPClient:
    """Synchronous read-only MCP client over stdio; one server process per call."""

    def __init__(
        self,
        base_root: str | Path,
        *,
        python: str | None = None,
        timeout: float = 30.0,
        log_path: str | Path | None = None,
        candidate_root: str | Path | None = None,
        allow_write: bool = False,
        server_command: Sequence[str] | None = None,
        server_env: Mapping[str, str] | None = None,
    ) -> None:
        self.base_root = Path(base_root).resolve()
        if not self.base_root.is_dir():
            raise MCPError(f"base root is not a directory: {base_root}")
        self.python = python or sys.executable
        if not isinstance(timeout, (int, float)) or isinstance(timeout, bool) or timeout <= 0:
            raise MCPError(f"timeout must be positive: {timeout!r}")
        self.timeout = float(timeout)
        if not isinstance(allow_write, bool):
            raise MCPError("allow_write must be a bool")
        self.allow_write = allow_write
        self.candidate_root = (
            Path(candidate_root).resolve() if candidate_root is not None else None
        )
        if allow_write and (self.candidate_root is None or not self.candidate_root.is_dir()):
            raise MCPError("allow_write requires an existing candidate_root")
        command = tuple(server_command or (sys.executable, "-m", "evo_mcp.server"))
        if not command or any(not isinstance(part, str) or not part for part in command):
            raise MCPError("server_command must be a non-empty string sequence")
        self.server_command = command
        if server_env is not None and not isinstance(server_env, Mapping):
            raise MCPError("server_env must be a mapping")
        self.server_env = {
            str(key): str(value) for key, value in (server_env or {}).items()
        }
        self.log_path = (
            Path(log_path).resolve()
            if log_path is not None
            else self.base_root / "mcp_calls.jsonl"
        )

    def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, object]:
        allowed = name in READ_ONLY_TOOLS or (
            self.allow_write and name in WRITE_TOOLS
        )
        if not allowed:
            raise MCPError(f"tool not allowed: {name!r}")
        args = dict(arguments or {})
        started = time.monotonic()
        try:
            payload = asyncio.run(
                asyncio.wait_for(self._call(name, args), timeout=self.timeout)
            )
        except MCPError:
            self._log(name, args, None, started, "error")
            raise
        except Exception as exc:  # noqa: BLE001 - surface server/timeout as MCPError
            self._log(name, args, None, started, "error")
            raise MCPError(f"MCP call failed: {_error_text(exc)}") from exc
        self._log(name, args, payload, started, "ok")
        return payload

    def list_tools(self) -> list[dict[str, object]]:
        try:
            return asyncio.run(
                asyncio.wait_for(self._list_tools(), timeout=self.timeout)
            )
        except MCPError:
            raise
        except Exception as exc:  # noqa: BLE001 - surface as MCPError
            raise MCPError(f"MCP tools/list failed: {_error_text(exc)}") from exc

    async def _list_tools(self) -> list[dict[str, object]]:
        try:
            from mcp import ClientSession
            from mcp.client.stdio import stdio_client
        except ImportError as exc:  # pragma: no cover - optional extra
            raise MCPError("mcp SDK is not installed") from exc
        params = self._server_params()
        async with stdio_client(params, errlog=sys.stderr) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.list_tools()
                return [
                    {
                        "name": tool.name,
                        "description": getattr(tool, "description", "") or "",
                    }
                    for tool in result.tools
                ]

    def _server_params(self):
        from mcp.client.stdio import StdioServerParameters

        project_root = Path(__file__).resolve().parents[2]
        env = os.environ.copy()
        env["EVO_MCP_ROOT"] = str(self.base_root)
        env["PYTHONUTF8"] = "1"
        if self.allow_write:
            env["EVO_MCP_ALLOW_WRITE"] = "1"
        if self.candidate_root is not None:
            env["EVO_MCP_CANDIDATE_ROOT"] = str(self.candidate_root)
        env.update(self.server_env)
        previous = env.get("PYTHONPATH")
        env["PYTHONPATH"] = (
            str(project_root) if not previous else str(project_root) + os.pathsep + previous
        )
        return StdioServerParameters(
            command=self.server_command[0],
            args=list(self.server_command[1:]),
            env=env,
            cwd=self.base_root,
        )

    async def _call(self, name: str, arguments: dict[str, Any]) -> dict[str, object]:
        try:
            from mcp import ClientSession
            from mcp.client.stdio import stdio_client
        except ImportError as exc:  # pragma: no cover - optional extra
            raise MCPError("mcp SDK is not installed") from exc
        params = self._server_params()
        async with stdio_client(params, errlog=sys.stderr) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                result = await session.call_tool(name, arguments)
                return _payload(result)

    def _log(
        self,
        name: str,
        arguments: dict[str, Any],
        payload: dict[str, object] | None,
        started: float,
        status: str,
    ) -> None:
        row = {
            "server": "evo-mcp",
            "tool": name,
            "args_hash": _digest(arguments),
            "result_hash": _digest(payload) if payload is not None else None,
            "status": status,
            "ms": round((time.monotonic() - started) * 1000, 1),
        }
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
