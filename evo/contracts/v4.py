from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from evo.contracts.types import KVector


@dataclass(frozen=True)
class Provenance:
    mode: str
    model: str | None
    prompt_hash: str | None
    mcp_call_ids: tuple[str, ...]
    source_refs: tuple[str, ...]
    spec_hash: str
    created_at: str


@dataclass(frozen=True)
class CandidateEnvelope:
    candidate_id: str
    parent_id: str | None
    diff: str
    snapshot_id: str
    predicted_affected: tuple[str, ...]
    provenance: Provenance
    k_before: KVector
    k_after: KVector
    status: str


@dataclass(frozen=True)
class EvidenceEnvelope:
    candidate_id: str
    protocol_hash: str
    freeze_hash: str
    gate_result: dict[str, object]
    replay_status: str
    parallel: dict[str, object] | None
    holdout: dict[str, object] | None
    k_before: KVector
    k_after: KVector
    version: str
    status: str
    created_at: str


@dataclass(frozen=True)
class ArchiveEntry:
    candidate_id: str
    parent_id: str | None
    per_task_scores: dict[str, float]
    s: float
    c: float
    k: KVector
    round: int
    edits: tuple[Mapping[str, object], ...] = ()
    status: str = "frontier"


@dataclass(frozen=True)
class CascadeResult:
    candidate_id: str
    screen_tasks: tuple[str, ...]
    screen_k: int
    screen_result: dict[str, object]
    full_k: int | None
    full_result: dict[str, object] | None
    false_accept: bool | None
    false_reject: bool | None
    prereg_hash: str


@dataclass(frozen=True)
class PlaybookEntry:
    entry_id: str
    text: str
    evidence: tuple[str, ...]
    helpful: int
    harmful: int
    introduced_round: int
    ttl: int
    status: str = "active"


@dataclass(frozen=True)
class ModuleABResult:
    module: str
    baseline_s: float
    candidate_s: float
    non_inferior: bool
    merged: bool
    merge_retest: dict[str, object] | None
    rollback: bool


@dataclass(frozen=True)
class ReflectionNote:
    round: int
    failure_pattern: str
    evidence: tuple[str, ...]
    proposed_direction: str
    predicted_affected: tuple[str, ...]
    confidence: float


@dataclass(frozen=True)
class ParallelResult:
    tasks: tuple[str, ...]
    k: int
    baseline_s: tuple[float, ...]
    candidate_s: tuple[float, ...]
    ci: dict[str, object]
    candidate_exceeds_p95: bool | None


@dataclass(frozen=True)
class FrozenCase:
    case_id: str
    task_id: str
    model: str
    prompt_hash: str
    retrieval_hash: str
    tool_returns_hash: str
    env_image: str
    expect: Mapping[str, object]
    replay_status: str = "broken"
    replay_10of10: bool = False
    trace_path: str = ""

    def as_dict(self) -> dict[str, object]:
        return {
            "case_id": self.case_id,
            "task_id": self.task_id,
            "model": self.model,
            "prompt_hash": self.prompt_hash,
            "retrieval_hash": self.retrieval_hash,
            "tool_returns_hash": self.tool_returns_hash,
            "env_image": self.env_image,
            "expect": dict(self.expect),
            "replay_status": self.replay_status,
            "replay_10of10": self.replay_10of10,
            "trace_path": self.trace_path,
        }
