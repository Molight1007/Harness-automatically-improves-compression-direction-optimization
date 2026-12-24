"""Squeeze block: run the full S0-S4 pipeline once on a candidate agent source tree.

Terminal attachment (Form A): the host finishes, we copy the host-chosen final agent into
`<out>/worktree`, run the same pipeline as `squeeze compress` there, and report compressed /
unchanged / error. The candidate directory is never edited. No profile switch (always full);
any failure degrades to `unchanged` for the host. Anchors: docs/squeeze-block-design.md.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import shutil
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from squeeze import cli as cli_mod

BLOCK_JSON = "block.json"
WORKTREE = "worktree"
COMPRESSED_PATCH = "compressed.patch"

# 04_result.json status -> block status (see docs/squeeze-block-design.md §3)
_COMPRESSED = {"applied"}
_UNCHANGED = {
    "nothing_applied",
    "dry_run",
    "nothing_to_solve",
    "all_design_flaws",
    "reverted_static_failure",
    "reverted_behavior_failure",
    "reverted_overall_review",
}


@dataclass
class BlockConfig:
    """Inputs for one block run; mirrors `squeeze compress` flags (defaults unchanged)."""

    entries: list[str] = field(default_factory=lambda: ["coding_agent.py"])
    max_chars: int = 30000
    dry_run: bool = False
    hints_file: str | None = None


@dataclass
class BlockResult:
    """One block outcome, also written as `<out>/block.json` (the idempotency record)."""

    status: str  # compressed | unchanged | error
    reason: str = ""
    tree_hash: str = ""
    delta_k: int = 0
    applied: int = 0
    solutions: int = 0
    patch_path: str = ""
    report_dir: str = ""
    tokens: dict = field(default_factory=dict)
    elapsed_s: float = 0.0

    def as_dict(self) -> dict:
        """Plain dict for block.json and CLI stdout."""
        return asdict(self)


def tree_hash(root: Path) -> str:
    """Stable content hash of a source tree (skips .git/.venv/__pycache__), used as idempotency key."""
    root = Path(root)
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(root).as_posix()
        if rel.startswith((".git/", ".venv/")) or "/__pycache__/" in f"/{rel}":
            continue
        h.update(rel.encode("utf-8") + b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def _copy_tree(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(
        src, dst, ignore=shutil.ignore_patterns("__pycache__", ".git", ".venv")
    )


def _save(out_dir: Path, res: BlockResult) -> BlockResult:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / BLOCK_JSON).write_text(
        json.dumps(res.as_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return res


def _error(out_dir: Path, thash: str, reason: str, elapsed: float = 0.0) -> BlockResult:
    return _save(
        out_dir,
        BlockResult(
            status="error",
            reason=reason,
            tree_hash=thash,
            report_dir=str(out_dir),
            elapsed_s=round(elapsed, 3),
        ),
    )


def _existing(out_dir: Path, thash: str) -> BlockResult | None:
    """Reuse a finished result for the same tree_hash; error records are retried, not reused."""
    path = out_dir / BLOCK_JSON
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if data.get("tree_hash") != thash or data.get("status") not in ("compressed", "unchanged"):
        return None
    known = {k: data[k] for k in BlockResult.__dataclass_fields__ if k in data}
    return BlockResult(**known)


def run_block(candidate_dir: Path, out_dir: Path, cfg: BlockConfig | None = None) -> BlockResult:
    """Copy the candidate tree to <out>/worktree, run S0-S4 there, map the result to BlockResult.

    Never edits candidate_dir and never raises for a failed compression; all outcomes land in
    block.json. Anchors: docs/squeeze-block-design.md §3.
    """
    cfg = cfg or BlockConfig()
    candidate_dir = Path(candidate_dir).resolve()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not candidate_dir.is_dir():
        return _error(out_dir, "", f"candidate_dir not found: {candidate_dir}")
    thash = tree_hash(candidate_dir)
    cached = _existing(out_dir, thash)
    if cached is not None:
        return cached
    missing = [e for e in cfg.entries if not (candidate_dir / e).is_file()]
    if missing:
        return _error(out_dir, thash, f"entry not found: {missing}")

    worktree = out_dir / WORKTREE
    _copy_tree(candidate_dir, worktree)

    ns = argparse.Namespace(
        agent_dir=str(worktree),
        out=str(out_dir),
        entry=list(cfg.entries),
        max_chars=cfg.max_chars,
        dry_run=cfg.dry_run,
        hints_file=cfg.hints_file,
    )
    buf = io.StringIO()
    t0 = time.time()
    try:
        with contextlib.redirect_stdout(buf):
            rc = cli_mod.cmd_compress(ns)
    except Exception as exc:  # noqa: BLE001 - a block must not raise into the host
        elapsed = time.time() - t0
        (out_dir / "block.log").write_text(buf.getvalue(), encoding="utf-8")
        return _error(out_dir, thash, f"compress raised {type(exc).__name__}: {exc}", elapsed)
    elapsed = time.time() - t0
    (out_dir / "block.log").write_text(buf.getvalue(), encoding="utf-8")

    rpath = out_dir / "04_result.json"
    if not rpath.exists():
        return _error(out_dir, thash, f"compress returned {rc} without 04_result.json", elapsed)
    try:
        data = json.loads(rpath.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return _error(out_dir, thash, f"bad 04_result.json: {exc}", elapsed)
    raw = str(data.get("status") or "")
    tokens = dict(data.get("meter") or {})

    if raw in _COMPRESSED:
        patch_src = out_dir / "04_edit.patch"
        patch_text = patch_src.read_text(encoding="utf-8") if patch_src.exists() else ""
        if not patch_text.strip():
            return _error(out_dir, thash, "applied but 04_edit.patch is missing or empty", elapsed)
        patch_dst = out_dir / COMPRESSED_PATCH
        patch_dst.write_text(patch_text, encoding="utf-8")
        res = BlockResult(
            status="compressed",
            reason="",
            tree_hash=thash,
            delta_k=int(data.get("delta_k_lines_nb") or 0),
            applied=int(data.get("applied") or 0),
            solutions=int(data.get("solutions_total") or 0),
            patch_path=str(patch_dst),
            report_dir=str(out_dir),
            tokens=tokens,
            elapsed_s=round(elapsed, 3),
        )
    elif raw in _UNCHANGED:
        res = BlockResult(
            status="unchanged",
            reason=raw,
            tree_hash=thash,
            applied=0,
            solutions=int(data.get("solutions_total") or 0),
            report_dir=str(out_dir),
            tokens=tokens,
            elapsed_s=round(elapsed, 3),
        )
    else:
        why = str(data.get("error") or raw or f"compress returned {rc}")
        res = BlockResult(
            status="error",
            reason=why,
            tree_hash=thash,
            solutions=int(data.get("solutions_total") or 0),
            report_dir=str(out_dir),
            tokens=tokens,
            elapsed_s=round(elapsed, 3),
        )
    return _save(out_dir, res)
