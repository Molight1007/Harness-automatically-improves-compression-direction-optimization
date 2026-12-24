"""Unit tests for squeeze/block.py (one-shot compression block, Form A).

These run on the server venv only (local test execution is disallowed by project rule).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from squeeze import block, cli


def _candidate(tmp_path: Path) -> Path:
    root = tmp_path / "candidate"
    (root / "tools").mkdir(parents=True)
    (root / "coding_agent.py").write_text("def main():\n    return 1\n", encoding="utf-8")
    (root / "tools" / "x.py").write_text("X = 1\n", encoding="utf-8")
    return root


def _fake(
    status: str,
    *,
    delta_k: int = 0,
    applied: int = 0,
    solutions: int = 0,
    meter: dict | None = None,
    error: str | None = None,
    patch: str | None = None,
    rc: int = 0,
    write_result: bool = True,
    edit_agent: bool = False,
):
    calls: list = []

    def fake(ns):
        calls.append(ns)
        out = Path(ns.out)
        out.mkdir(parents=True, exist_ok=True)
        if edit_agent:
            (Path(ns.agent_dir) / "coding_agent.py").write_text(
                "def main():\n    return 2\n", encoding="utf-8"
            )
        if write_result:
            data = {
                "status": status,
                "delta_k_lines_nb": delta_k,
                "applied": applied,
                "solutions_total": solutions,
                "meter": meter or {"calls": 1},
            }
            if error is not None:
                data["error"] = error
            (out / "04_result.json").write_text(json.dumps(data), encoding="utf-8")
        if patch is not None:
            (out / "04_edit.patch").write_text(patch, encoding="utf-8")
        return rc

    return fake, calls


# ------------------------------------------------------------------ tree_hash


def test_tree_hash_detects_change_and_ignores_caches(tmp_path):
    root = _candidate(tmp_path)
    h1 = block.tree_hash(root)
    (root / "__pycache__").mkdir()
    (root / "__pycache__" / "a.pyc").write_bytes(b"junk")
    assert block.tree_hash(root) == h1
    (root / "tools" / "x.py").write_text("X = 2\n", encoding="utf-8")
    assert block.tree_hash(root) != h1


# ------------------------------------------------------------------ status mapping


def test_applied_maps_to_compressed_and_copies_patch(tmp_path, monkeypatch):
    cand = _candidate(tmp_path)
    out = tmp_path / "run"
    before = cand.joinpath("coding_agent.py").read_text(encoding="utf-8")
    fake, calls = _fake(
        "applied", delta_k=-5, applied=2, solutions=3,
        patch="diff --git a/x.py b/x.py\n--- a/x.py\n+++ b/x.py\n@@ -1 +1 @@\n-X = 1\n+X = 2\n",
        edit_agent=True,
    )
    monkeypatch.setattr(cli, "cmd_compress", fake)
    res = block.run_block(cand, out)
    assert res.status == "compressed"
    assert res.reason == ""
    assert res.delta_k == -5 and res.applied == 2 and res.solutions == 3
    assert Path(res.patch_path) == out / "compressed.patch"
    assert "X = 2" in Path(res.patch_path).read_text(encoding="utf-8")
    # candidate dir is never edited; the worktree copy is where compress ran
    assert cand.joinpath("coding_agent.py").read_text(encoding="utf-8") == before
    assert Path(calls[0].agent_dir) == out / "worktree"
    assert (out / "block.json").exists()
    saved = json.loads((out / "block.json").read_text(encoding="utf-8"))
    assert saved["status"] == "compressed" and saved["delta_k"] == -5


@pytest.mark.parametrize(
    "raw",
    [
        "nothing_applied",
        "dry_run",
        "nothing_to_solve",
        "all_design_flaws",
        "reverted_static_failure",
        "reverted_behavior_failure",
        "reverted_overall_review",
    ],
)
def test_unchanged_statuses_keep_no_patch(tmp_path, monkeypatch, raw):
    cand = _candidate(tmp_path)
    out = tmp_path / "run"
    fake, _ = _fake(raw, delta_k=-9, applied=1)
    monkeypatch.setattr(cli, "cmd_compress", fake)
    res = block.run_block(cand, out)
    assert res.status == "unchanged"
    assert res.reason == raw
    assert res.patch_path == ""
    assert res.delta_k == 0 and res.applied == 0


def test_stage_failed_is_error(tmp_path, monkeypatch):
    cand = _candidate(tmp_path)
    out = tmp_path / "run"
    fake, _ = _fake("stage_failed", error="boom", rc=4)
    monkeypatch.setattr(cli, "cmd_compress", fake)
    res = block.run_block(cand, out)
    assert res.status == "error"
    assert "boom" in res.reason


def test_missing_result_is_error(tmp_path, monkeypatch):
    cand = _candidate(tmp_path)
    out = tmp_path / "run"
    fake, _ = _fake("applied", write_result=False, rc=3)
    monkeypatch.setattr(cli, "cmd_compress", fake)
    res = block.run_block(cand, out)
    assert res.status == "error"
    assert "04_result.json" in res.reason


def test_applied_without_patch_is_error(tmp_path, monkeypatch):
    cand = _candidate(tmp_path)
    out = tmp_path / "run"
    fake, _ = _fake("applied", patch="   \n")
    monkeypatch.setattr(cli, "cmd_compress", fake)
    res = block.run_block(cand, out)
    assert res.status == "error"
    assert "04_edit.patch" in res.reason


def test_missing_entry_returns_error_without_calling_compress(tmp_path, monkeypatch):
    cand = tmp_path / "candidate"
    cand.mkdir()
    (cand / "other.py").write_text("x = 1\n", encoding="utf-8")
    out = tmp_path / "run"
    fake, calls = _fake("applied")
    monkeypatch.setattr(cli, "cmd_compress", fake)
    res = block.run_block(cand, out)
    assert res.status == "error"
    assert "entry not found" in res.reason
    assert calls == []


def test_missing_candidate_dir_is_error(tmp_path, monkeypatch):
    fake, calls = _fake("applied")
    monkeypatch.setattr(cli, "cmd_compress", fake)
    res = block.run_block(tmp_path / "nope", tmp_path / "run")
    assert res.status == "error" and "candidate_dir not found" in res.reason
    assert calls == []


def test_compress_exception_is_error(tmp_path, monkeypatch):
    cand = _candidate(tmp_path)

    def boom(ns):
        raise RuntimeError("kaboom")

    monkeypatch.setattr(cli, "cmd_compress", boom)
    res = block.run_block(cand, tmp_path / "run")
    assert res.status == "error"
    assert "kaboom" in res.reason


# ------------------------------------------------------------------ idempotency


def test_same_tree_reuses_cached_result(tmp_path, monkeypatch):
    cand = _candidate(tmp_path)
    out = tmp_path / "run"
    fake, calls = _fake("applied", delta_k=-1, applied=1, patch="diff --git a/x b/x\n")
    monkeypatch.setattr(cli, "cmd_compress", fake)
    r1 = block.run_block(cand, out)
    r2 = block.run_block(cand, out)
    assert len(calls) == 1
    assert r1.as_dict() == r2.as_dict()
    assert r2.status == "compressed"


def test_error_is_retried_not_cached(tmp_path, monkeypatch):
    cand = _candidate(tmp_path)
    out = tmp_path / "run"
    bad, bad_calls = _fake("stage_failed", error="boom", rc=4)
    monkeypatch.setattr(cli, "cmd_compress", bad)
    r1 = block.run_block(cand, out)
    assert r1.status == "error"
    good, good_calls = _fake("applied", delta_k=-2, applied=1, patch="diff --git a/x b/x\n")
    monkeypatch.setattr(cli, "cmd_compress", good)
    r2 = block.run_block(cand, out)
    assert r2.status == "compressed"
    assert len(bad_calls) == 1 and len(good_calls) == 1


# ------------------------------------------------------------------ CLI wiring


def test_parser_accepts_block_run_defaults():
    args = cli.build_parser().parse_args(
        ["block", "run", "--candidate", "a", "--out", "b"]
    )
    assert args.func is cli.cmd_block_run
    assert args.entry == ["coding_agent.py"]
    assert args.max_chars == 30000
    assert args.dry_run is False
    assert args.hints_file is None


def test_cmd_block_run_prints_result_and_sets_exit_code(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(
        block, "run_block", lambda cand, out, cfg=None: block.BlockResult(status="compressed")
    )
    args = cli.build_parser().parse_args(
        ["block", "run", "--candidate", str(tmp_path), "--out", str(tmp_path / "o")]
    )
    assert cli.cmd_block_run(args) == 0
    txt = capsys.readouterr().out.strip()
    assert json.loads(txt)["status"] == "compressed"

    monkeypatch.setattr(
        block, "run_block", lambda cand, out, cfg=None: block.BlockResult(status="error", reason="x")
    )
    assert cli.cmd_block_run(args) == 1
