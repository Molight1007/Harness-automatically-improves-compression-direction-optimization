"""Snapshot/restore help for S4: a failed apply or gate must leave the tree as it was.

Only the snapshot helpers live here now; v3 writes and applies unified diffs via
squeeze.rewrite, so the old deletion-plan apply path was removed.
Anchors: squeeze-v3-design.md §4, §8.
"""

from __future__ import annotations

import shutil
from pathlib import Path


class ApplyError(RuntimeError):
    """A snapshot/restore operation cannot be completed safely."""


def snapshot(root: Path, dest: Path) -> None:
    """Copy the tree once so any run can be undone byte for byte."""
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(root, dest)


def restore(root: Path, backup: Path) -> None:
    """Put the snapshot back, overwriting everything."""
    if not backup.exists():
        raise ApplyError(f"no snapshot at {backup}")
    for item in root.iterdir():
        if item.is_dir() and item.name == "__pycache__":
            continue
        if item.is_dir():
            shutil.rmtree(item)
        else:
            item.unlink()
    for item in backup.iterdir():
        if item.is_dir():
            shutil.copytree(item, root / item.name)
        else:
            shutil.copy2(item, root / item.name)
