from __future__ import annotations

import gzip
from pathlib import Path
from typing import Sequence

from evo.contracts.types import TextK


class TextKError(ValueError):
    """Text K input cannot be measured safely."""


def _gzip_size(data: bytes) -> int:
    if not data:
        return 0
    return len(gzip.compress(data, compresslevel=9, mtime=0))


def measure_text(source: str) -> TextK:
    """Measure text size without parsing it as Python."""
    if not isinstance(source, str):
        raise TextKError(f"source must be a string: {source!r}")
    raw = source.encode("utf-8")
    return TextK(
        chars=len(source),
        bytes=len(raw),
        gzip=_gzip_size(raw),
        lines=len(source.splitlines()),
        tokens=len(source.split()),
    )


def measure_text_paths(root: Path, paths: Sequence[str]) -> dict[str, object]:
    """Measure subject-relative text files; totals gzip the joined sources."""
    base = Path(root).resolve()
    if not base.is_dir():
        raise TextKError(f"root is not a directory: {root}")
    files: dict[str, TextK] = {}
    sources: dict[str, str] = {}
    for raw_path in paths:
        relative = Path(raw_path)
        if relative.is_absolute():
            raise TextKError(f"path must be relative to subject root: {raw_path}")
        target = (base / relative).resolve()
        if not target.is_relative_to(base):
            raise TextKError(f"path escapes subject root: {raw_path}")
        try:
            source = target.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as exc:
            raise TextKError(f"cannot read {raw_path}: {exc}") from exc
        key = relative.as_posix()
        sources[key] = source
        files[key] = measure_text(source)
    if not sources:
        return {"totals": TextK(), "files": {}}
    joined = "\n".join(sources[key] for key in sorted(sources)).encode("utf-8")
    totals = TextK(
        chars=sum(value.chars for value in files.values()),
        bytes=sum(value.bytes for value in files.values()),
        gzip=_gzip_size(joined),
        lines=sum(value.lines for value in files.values()),
        tokens=sum(value.tokens for value in files.values()),
    )
    return {"totals": totals, "files": files}
