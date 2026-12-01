from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from evo.application.candidate import tree_hash
from evo.application.faultcase import read_frozen_case
from evo.contracts.types import KResult, KVector, TextK
from evo.domain.gate import (
    GateRequest,
    KGateInput,
    ProtectionInput,
    ScoreInput,
    TextKGateInput,
    TokenInput,
    ValidityInput,
    simplification_gate,
)
from evo.domain.kmetrics import measure_paths
from evo.domain.office_readonly import inspect_office

READ_ONLY = ToolAnnotations(
    readOnlyHint=True,
    destructiveHint=False,
    idempotentHint=True,
    openWorldHint=False,
)
_SKIP_PARTS = {".git", ".venv", "__pycache__", "runs", "external"}


def _safe(base: Path, raw: str) -> Path:
    target = (base / raw).resolve()
    if not target.is_relative_to(base.resolve()):
        raise ValueError(f"path escapes root: {raw!r}")
    return target


def _kpayload(result: KResult) -> dict[str, object]:
    payload = result.as_dict()
    payload["files"] = {path: vector.as_dict() for path, vector in result.files.items()}
    return payload


def _kvector(payload: object) -> KVector:
    if not isinstance(payload, dict):
        raise ValueError("K vector must be an object")
    fields = ("k_lines_nb", "k_ast", "k_chars", "k_bytes", "k_gzip", "k_cc")
    values = {name: payload.get(name, 0) for name in fields}
    for name, value in values.items():
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"K vector field {name} must be an integer")
    return KVector(**values)


def _textk(payload: object) -> TextK:
    if not isinstance(payload, dict):
        raise ValueError("text K must be an object")
    fields = ("chars", "bytes", "gzip", "lines", "tokens")
    values = {name: payload.get(name, 0) for name in fields}
    for name, value in values.items():
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"text K field {name} must be an integer")
    return TextK(**values)


def _gate_result(payload: Mapping[str, object]) -> dict[str, object]:
    validity = payload.get("validity")
    scores = payload.get("scores")
    holdout = payload.get("holdout")
    k_payload = payload.get("k")
    tokens = payload.get("tokens")
    protection = payload.get("protection")
    for name, value in (
        ("validity", validity),
        ("scores", scores),
        ("holdout", holdout),
        ("k", k_payload),
        ("tokens", tokens),
        ("protection", protection),
    ):
        if not isinstance(value, Mapping):
            raise ValueError(f"gate request {name} must be an object")
    raw_text_k = payload.get("text_k")
    text_k = None
    if isinstance(raw_text_k, Mapping):
        text_k = TextKGateInput(
            before=_textk(raw_text_k.get("before")),
            after=_textk(raw_text_k.get("after")),
        )
    request = GateRequest(
        validity=ValidityInput(
            missing_frac=validity["missing_frac"],
            infra_frac=validity["infra_frac"],
            token_coverage=validity["token_coverage"],
            complete=validity.get("complete", True),
            agent_fail_frac=validity.get("agent_fail_frac", 0.0),
        ),
        scores=ScoreInput(
            tasks=tuple(scores["tasks"]),
            reference=tuple(scores["reference"]),
            candidate=tuple(scores["candidate"]),
            margin=scores["margin"],
        ),
        holdout=ScoreInput(
            tasks=tuple(holdout["tasks"]),
            reference=tuple(holdout["reference"]),
            candidate=tuple(holdout["candidate"]),
            margin=holdout["margin"],
        ),
        k=KGateInput(
            before=_kvector(k_payload["before"]),
            after=_kvector(k_payload["after"]),
            min_lines=k_payload.get("min_lines", 10),
            min_pct=k_payload.get("min_pct", 0.005),
        ),
        tokens=TokenInput(
            before=dict(tokens["before"]),
            after=dict(tokens["after"]),
            tolerance=tokens.get("tolerance", 0.10),
            before_missing=tuple(tokens.get("before_missing", ())),
            after_missing=tuple(tokens.get("after_missing", ())),
        ),
        protection=ProtectionInput(
            hits=tuple(protection.get("hits", ())),
            frozen_patch=bool(protection.get("frozen_patch", False)),
            public_signature_changed=bool(
                protection.get("public_signature_changed", False)
            ),
        ),
        round=payload.get("round", 0),
        protection_until=payload.get("protection_until", 0),
        task_margin=payload.get("task_margin", 0.10),
        n_boot=payload.get("n_boot", 10_000),
        alpha=payload.get("alpha", 0.05),
        seed=payload.get("seed", 0),
        text_k=text_k,
    )
    return simplification_gate(request).as_dict()


def _candidate_workspace(candidate_root: Path, candidate_id: str) -> Path:
    if not isinstance(candidate_id, str) or not candidate_id.strip():
        raise ValueError("candidate_id must be a non-empty string")
    if "/" in candidate_id or "\\" in candidate_id or candidate_id in (".", ".."):
        raise ValueError(f"candidate_id must be a plain name: {candidate_id!r}")
    base = (candidate_root / candidate_id).resolve()
    if not base.is_relative_to(candidate_root.resolve()) or not base.is_dir():
        raise ValueError(f"candidate workspace is missing: {candidate_id!r}")
    children = [
        path
        for path in base.iterdir()
        if path.is_dir() and path.name not in _SKIP_PARTS
    ]
    return children[0] if len(children) == 1 else base


def build_server(
    base_root: Path,
    *,
    candidate_root: Path | None = None,
    allow_write: bool = False,
) -> FastMCP:
    base = base_root.resolve()
    candidates = candidate_root.resolve() if candidate_root is not None else None
    if allow_write and candidates is None:
        raise ValueError("allow_write requires candidate_root")
    server = FastMCP("evo-evidence", instructions="Read-only evidence tools for evo.")

    @server.tool(
        name="evo_repo_inspect",
        description="Count files and top-level directories under a subject root.",
        annotations=READ_ONLY,
    )
    def evo_repo_inspect(root: str = ".", max_files: int = 2000) -> dict[str, object]:
        if isinstance(max_files, bool) or not isinstance(max_files, int) or max_files <= 0:
            raise ValueError("max_files must be a positive integer")
        target = _safe(base, root)
        if not target.is_dir():
            raise ValueError(f"root is not a directory: {root!r}")
        files = 0
        py_files = 0
        top_dirs: set[str] = set()
        for path in target.rglob("*"):
            if files >= max_files:
                break
            if not path.is_file():
                continue
            relative = path.relative_to(target)
            if any(part in _SKIP_PARTS for part in relative.parts):
                continue
            files += 1
            py_files += int(path.suffix == ".py")
            if len(relative.parts) > 1:
                top_dirs.add(relative.parts[0])
        return {
            "root": "." if target == base else target.relative_to(base).as_posix(),
            "files": files,
            "py_files": py_files,
            "top_dirs": sorted(top_dirs),
        }

    @server.tool(
        name="evo_measure_k",
        description="Measure K for subject-relative Python paths.",
        annotations=READ_ONLY,
    )
    def evo_measure_k(root: str = ".", paths: list[str] | None = None) -> dict[str, object]:
        target = _safe(base, root)
        if not target.is_dir():
            raise ValueError(f"root is not a directory: {root!r}")
        relative_paths: list[str] = []
        if paths is None:
            for path in sorted(target.rglob("*.py")):
                if path.is_file():
                    relative_paths.append(path.relative_to(target).as_posix())
        else:
            for raw in paths:
                if not isinstance(raw, str) or not raw:
                    raise ValueError("paths must contain non-empty strings")
                path = _safe(target, raw)
                if path.suffix != ".py":
                    raise ValueError(f"only .py paths are supported: {raw!r}")
                relative_paths.append(path.relative_to(target).as_posix())
        if not relative_paths:
            return _kpayload(KResult())
        return _kpayload(measure_paths(target, relative_paths))

    @server.tool(
        name="evo_ledger_read",
        description="Read ledger.jsonl under the server root.",
        annotations=READ_ONLY,
    )
    def evo_ledger_read(limit: int = 50, run_id: str | None = None) -> dict[str, object]:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 500:
            raise ValueError("limit must be an integer in [1, 500]")
        path = base / "ledger.jsonl"
        if not path.is_file():
            return {"entries": [], "count": 0, "truncated": False}
        rows: list[dict[str, Any]] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            payload = json.loads(line)
            if not isinstance(payload, dict):
                raise ValueError("ledger rows must be JSON objects")
            if run_id is not None and payload.get("run_id") != run_id:
                continue
            rows.append(payload)
        selected = rows[:limit]
        return {
            "entries": selected,
            "count": len(selected),
            "truncated": len(rows) > limit,
        }

    @server.tool(
        name="evo_frozen_case_get",
        description="Read one frozen failure case under frozen_cases/.",
        annotations=READ_ONLY,
    )
    def evo_frozen_case_get(case_id: str) -> dict[str, object]:
        case = read_frozen_case(base, case_id)
        payload = case.as_dict()
        payload["hash_ok"] = all(
            bool(payload.get(name))
            for name in ("prompt_hash", "retrieval_hash", "tool_returns_hash")
        )
        return payload

    @server.tool(
        name="evo_gate_eval",
        description="Run the deterministic gate over a frozen request JSON.",
        annotations=READ_ONLY,
    )
    def evo_gate_eval(request_path: str) -> dict[str, object]:
        target = _safe(base, request_path)
        try:
            payload = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"cannot read gate request: {exc}") from exc
        if not isinstance(payload, Mapping):
            raise ValueError("gate request must be a JSON object")
        return _gate_result(payload)

    @server.tool(
        name="evo_office_inspect",
        description="Read DOCX/PPTX text and placeholders without writing.",
        annotations=READ_ONLY,
    )
    def evo_office_inspect(path: str) -> dict[str, object]:
        return inspect_office(_safe(base, path))

    if allow_write and candidates is not None:
        @server.tool(
            name="evo_candidate_write",
            description="Write one text file inside an isolated candidate worktree.",
            annotations=ToolAnnotations(
                readOnlyHint=False,
                destructiveHint=False,
                idempotentHint=False,
                openWorldHint=False,
            ),
        )
        def evo_candidate_write(
            candidate_id: str, path: str, content: str
        ) -> dict[str, object]:
            if not isinstance(content, str):
                raise ValueError("content must be a string")
            target = _safe(_candidate_workspace(candidates, candidate_id), path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            root = _candidate_workspace(candidates, candidate_id)
            return {
                "candidate_id": candidate_id,
                "path": target.relative_to(root).as_posix(),
                "snapshot_id": tree_hash(root),
            }

        @server.tool(
            name="evo_candidate_compile",
            description="Compile candidate Python files without executing them.",
            annotations=READ_ONLY,
        )
        def evo_candidate_compile(candidate_id: str) -> dict[str, object]:
            root = _candidate_workspace(candidates, candidate_id)
            errors: list[dict[str, object]] = []
            for path in sorted(root.rglob("*.py")):
                if not path.is_file():
                    continue
                relative = path.relative_to(root).as_posix()
                try:
                    compile(path.read_text(encoding="utf-8"), relative, "exec")
                except (OSError, UnicodeDecodeError, SyntaxError) as exc:
                    errors.append({"path": relative, "error": str(exc)})
            return {"ok": not errors, "errors": errors}

    return server


def main() -> None:
    base = Path(os.environ.get("EVO_MCP_ROOT", Path.cwd())).resolve()
    candidate_raw = os.environ.get("EVO_MCP_CANDIDATE_ROOT")
    candidate_root = Path(candidate_raw).resolve() if candidate_raw else None
    allow_write = os.environ.get("EVO_MCP_ALLOW_WRITE") == "1"
    build_server(
        base,
        candidate_root=candidate_root,
        allow_write=allow_write,
    ).run(transport="stdio")


if __name__ == "__main__":
    main()
