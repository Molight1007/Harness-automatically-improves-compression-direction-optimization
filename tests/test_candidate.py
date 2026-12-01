from __future__ import annotations

from pathlib import Path

import pytest

from evo.application.candidate import (
    CandidateError,
    create_candidate,
    tree_hash,
    write_candidate_file,
)


def test_create_candidate_copies_subject_and_snapshots(tmp_path: Path):
    subject = tmp_path / "subject"
    subject.mkdir()
    (subject / "pkg").mkdir()
    (subject / "pkg" / "a.py").write_text("x = 1\n", encoding="utf-8")
    (subject / "__pycache__").mkdir()
    (subject / "__pycache__" / "a.pyc").write_bytes(b"junk")

    candidate = create_candidate(subject, tmp_path / "work", "c1")

    assert candidate.root.is_dir()
    assert (candidate.root / "pkg" / "a.py").is_file()
    assert not (candidate.root / "__pycache__").exists()
    assert len(candidate.snapshot_id) == 64


def test_write_candidate_file_changes_snapshot(tmp_path: Path):
    subject = tmp_path / "subject"
    subject.mkdir()
    (subject / "a.py").write_text("x = 1\n", encoding="utf-8")
    candidate = create_candidate(subject, tmp_path / "work", "c1")

    updated = write_candidate_file(candidate, "pkg/b.py", "y = 2\n")

    assert (updated.root / "pkg" / "b.py").read_text(encoding="utf-8") == "y = 2\n"
    assert updated.snapshot_id != candidate.snapshot_id


def test_candidate_rejects_path_escape(tmp_path: Path):
    subject = tmp_path / "subject"
    subject.mkdir()
    candidate = create_candidate(subject, tmp_path / "work", "c1")

    with pytest.raises(CandidateError, match="escapes"):
        write_candidate_file(candidate, "../outside.py", "x = 1\n")


def test_candidate_rejects_duplicate_id(tmp_path: Path):
    subject = tmp_path / "subject"
    subject.mkdir()
    create_candidate(subject, tmp_path / "work", "c1")

    with pytest.raises(CandidateError, match="exists"):
        create_candidate(subject, tmp_path / "work", "c1")


def test_tree_hash_is_deterministic(tmp_path: Path):
    subject = tmp_path / "subject"
    subject.mkdir()
    (subject / "a.py").write_text("x = 1\n", encoding="utf-8")

    assert tree_hash(subject) == tree_hash(subject)
