from __future__ import annotations

from datetime import datetime, timezone
from typing import Mapping, Sequence

from evo.application.candidate import CandidateWorkspace
from evo.contracts.types import KVector
from evo.contracts.v4 import CandidateEnvelope, EvidenceEnvelope, Provenance


class EnvelopeError(ValueError):
    """F/R envelope input is malformed."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _strings(name: str, values: Sequence[str]) -> tuple[str, ...]:
    rows = tuple(values)
    if any(not isinstance(row, str) or not row for row in rows):
        raise EnvelopeError(f"{name} must contain non-empty strings")
    return rows


def build_candidate(
    workspace: CandidateWorkspace,
    *,
    diff: str,
    predicted_affected: Sequence[str],
    mode: str,
    model: str | None,
    prompt_hash: str | None,
    mcp_call_ids: Sequence[str],
    source_refs: Sequence[str],
    spec_hash: str,
    k_before: KVector,
    k_after: KVector,
    parent_id: str | None = None,
    status: str = "ready_for_r",
) -> CandidateEnvelope:
    """Build the F -> R handoff around a real candidate snapshot."""
    if not isinstance(workspace, CandidateWorkspace):
        raise EnvelopeError("workspace must be a CandidateWorkspace")
    if not isinstance(diff, str) or not diff.strip():
        raise EnvelopeError("diff must be a non-empty string")
    if mode not in ("F", "R"):
        raise EnvelopeError(f"mode must be F or R: {mode!r}")
    if not isinstance(spec_hash, str) or not spec_hash:
        raise EnvelopeError("spec_hash must be a non-empty string")
    for name, value in (("k_before", k_before), ("k_after", k_after)):
        if not isinstance(value, KVector):
            raise EnvelopeError(f"{name} must be a KVector")
    if status not in ("provisional", "ready_for_r", "rejected"):
        raise EnvelopeError(f"invalid candidate status: {status!r}")
    return CandidateEnvelope(
        candidate_id=workspace.candidate_id,
        parent_id=parent_id,
        diff=diff,
        snapshot_id=workspace.snapshot_id,
        predicted_affected=_strings("predicted_affected", predicted_affected),
        provenance=Provenance(
            mode=mode,
            model=model,
            prompt_hash=prompt_hash,
            mcp_call_ids=_strings("mcp_call_ids", mcp_call_ids),
            source_refs=_strings("source_refs", source_refs),
            spec_hash=spec_hash,
            created_at=_now(),
        ),
        k_before=k_before,
        k_after=k_after,
        status=status,
    )


def build_evidence(
    candidate_id: str,
    *,
    protocol_hash: str,
    freeze_hash: str,
    gate_result: Mapping[str, object],
    replay_status: str,
    parallel: Mapping[str, object] | None,
    holdout: Mapping[str, object] | None,
    k_before: KVector,
    k_after: KVector,
    version: str,
    status: str,
) -> EvidenceEnvelope:
    """Build the R-mode evidence object; never fill missing gate data."""
    if not isinstance(candidate_id, str) or not candidate_id:
        raise EnvelopeError("candidate_id must be a non-empty string")
    for name, value in (("protocol_hash", protocol_hash), ("freeze_hash", freeze_hash)):
        if not isinstance(value, str) or not value:
            raise EnvelopeError(f"{name} must be a non-empty string")
    if not isinstance(gate_result, Mapping) or not gate_result:
        raise EnvelopeError("gate_result must be a non-empty mapping")
    if replay_status not in ("frozen", "drifted", "broken", "not_applicable"):
        raise EnvelopeError(f"invalid replay_status: {replay_status!r}")
    if status not in ("accepted", "rejected", "rolled_back", "invalid"):
        raise EnvelopeError(f"invalid evidence status: {status!r}")
    return EvidenceEnvelope(
        candidate_id=candidate_id,
        protocol_hash=protocol_hash,
        freeze_hash=freeze_hash,
        gate_result=dict(gate_result),
        replay_status=replay_status,
        parallel=None if parallel is None else dict(parallel),
        holdout=None if holdout is None else dict(holdout),
        k_before=k_before,
        k_after=k_after,
        version=version,
        status=status,
        created_at=_now(),
    )
