from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


def test_cli_module_ab_writes_report(tmp_path: Path):
    scores = tmp_path / "scores.json"
    scores.write_text(
        json.dumps({"modules": {"prompt": 0.5, "tools": 0.3}}),
        encoding="utf-8",
    )
    out = tmp_path / "module_ab.json"

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "evo",
            "module-ab",
            "--scores",
            str(scores),
            "--baseline",
            "0.5",
            "--delta",
            "0.05",
            "--out",
            str(out),
        ],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    assert result.returncode == 0, result.stderr
    payload = json.loads(out.read_text(encoding="utf-8"))
    modules = {row["module"]: row for row in payload["modules"]}
    assert modules["prompt"]["non_inferior"] is True
    assert modules["tools"]["rollback"] is True
