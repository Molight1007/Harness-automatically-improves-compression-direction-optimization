"""Shared helpers for host adapters: copy a source tree, stream JSON, apply patch chains."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

_IGNORE = shutil.ignore_patterns("__pycache__", ".git", ".venv")


def copy_source_tree(src: Path, dst: Path) -> None:
    """Replace dst with a copy of src (caches/vcs dirs skipped); dst may live anywhere we own."""
    src, dst = Path(src), Path(dst)
    if dst.exists():
        shutil.rmtree(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dst, ignore=_IGNORE)


def apply_patch_chain(workdir: Path, patches: list[Path]) -> None:
    """Apply unified diffs in order with `patch -p1` (the way HGM's eval container does)."""
    for p in patches:
        res = subprocess.run(
            ["patch", "-p1", "--batch", "--forward", "-i", str(p)],
            cwd=str(workdir),
            capture_output=True,
            text=True,
        )
        if res.returncode != 0:
            detail = (res.stderr or res.stdout or "").strip().replace("\n", " ")[:200]
            raise RuntimeError(f"patch failed: {p} (rc={res.returncode}): {detail}")


def prune_pycache(root: Path) -> int:
    """Delete __pycache__ dirs under root (HGM patches may add binary .pyc stubs); returns count."""
    count = 0
    for p in sorted(Path(root).rglob("__pycache__")):
        if p.is_dir():
            shutil.rmtree(p)
            count += 1
    return count


def load_json_stream(path: Path) -> list[dict]:
    """Parse concatenated JSON objects (hgm_metadata.jsonl records are multi-line JSON)."""
    text = Path(path).read_text(encoding="utf-8")
    dec = json.JSONDecoder()
    out: list[dict] = []
    i = 0
    n = len(text)
    while i < n:
        while i < n and text[i].isspace():
            i += 1
        if i >= n:
            break
        obj, i = dec.raw_decode(text, i)
        out.append(obj)
    return out
