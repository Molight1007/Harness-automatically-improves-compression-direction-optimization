from __future__ import annotations

import hashlib
import shutil
from dataclasses import dataclass, replace
from pathlib import Path

_IGNORE_PARTS = {".git", ".venv", "__pycache__", ".pytest_cache"}


class CandidateError(ValueError):
    """Candidate worktree operation is malformed or unsafe."""


@dataclass(frozen=True)
class CandidateWorkspace:
    candidate_id: str
    root: Path
    subject_name: str
    snapshot_id: str


def _candidate_id(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise CandidateError("candidate_id must be a non-empty string")
    if "/" in value or "\\" in value or value in (".", ".."):
        raise CandidateError(f"candidate_id must be a plain name: {value!r}")
    return value


def tree_hash(root: str | Path) -> str:
    """Hash a worktree deterministically, ignoring caches and VCS metadata."""
    base = Path(root).resolve()
    if not base.is_dir():
        raise CandidateError(f"root is not a directory: {root}")
    digest = hashlib.sha256()
    paths = sorted(
        path
        for path in base.rglob("*")
        if path.is_file()
        and not any(part in _IGNORE_PARTS for part in path.relative_to(base).parts)
    )
    for path in paths:
        relative = path.relative_to(base).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        try:
            digest.update(path.read_bytes())
        except OSError as exc:
            raise CandidateError(f"cannot read {relative}: {exc}") from exc
        digest.update(b"\0")
    return digest.hexdigest()


def create_candidate(
    subject_root: str | Path,
    work_root: str | Path,
    candidate_id: str,
) -> CandidateWorkspace:
    """Copy the subject into an isolated candidate worktree."""
    subject = Path(subject_root).resolve()
    if not subject.is_dir():
        raise CandidateError(f"subject root is not a directory: {subject_root}")
    identifier = _candidate_id(candidate_id)
    target = Path(work_root).resolve() / identifier / subject.name
    if target.exists():
        raise CandidateError(f"candidate workspace already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(
        subject,
        target,
        ignore=shutil.ignore_patterns(*_IGNORE_PARTS, "*.pyc"),
    )
    return CandidateWorkspace(
        candidate_id=identifier,
        root=target,
        subject_name=subject.name,
        snapshot_id=tree_hash(target),
    )


def write_candidate_file(
    candidate: CandidateWorkspace,
    relative: str,
    content: str,
) -> CandidateWorkspace:
    """Write one text file inside a candidate and return a new snapshot id."""
    if not isinstance(candidate, CandidateWorkspace):
        raise CandidateError("candidate must be a CandidateWorkspace")
    if not isinstance(content, str):
        raise CandidateError("content must be a string")
    path = Path(relative)
    if path.is_absolute():
        raise CandidateError(f"path must be relative to candidate root: {relative}")
    target = (candidate.root / path).resolve()
    if not target.is_relative_to(candidate.root.resolve()):
        raise CandidateError(f"path escapes candidate root: {relative}")
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        target.write_text(content, encoding="utf-8")
    except OSError as exc:
        raise CandidateError(f"cannot write {relative}: {exc}") from exc
    return replace(candidate, snapshot_id=tree_hash(candidate.root))
