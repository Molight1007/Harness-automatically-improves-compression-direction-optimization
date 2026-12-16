"""Append-only record of every decision, so a run can be audited months later.

One JSON object per line: what was proposed, what was decided, on what evidence,
and what happened after applying. A run without a ledger is not a result.
"""

from __future__ import annotations

import json
from pathlib import Path


def append(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
