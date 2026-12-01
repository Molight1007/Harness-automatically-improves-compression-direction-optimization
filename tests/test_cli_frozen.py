from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


def test_cli_frozen_case_creates_case(tmp_path: Path):
    trial = tmp_path / "trial"
    (trial / "agent").mkdir(parents=True)
    (trial / "result.json").write_text(
        json.dumps(
            {
                "task_name": "t1",
                "trial_name": "trial-1",
                "verifier_result": {"rewards": {"reward": 0.0}},
            }
        ),
        encoding="utf-8",
    )
    (trial / "agent" / "trajectory.json").write_text(
        json.dumps({"steps": [{"source": "agent", "message": "failed"}]}),
        encoding="utf-8",
    )

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "evo",
            "frozen-case",
            "--root",
            str(tmp_path),
            "--trial",
            str(trial),
            "--case-id",
            "c1",
            "--model",
            "deepseek-chat",
            "--prompt-hash",
            "p",
            "--retrieval-hash",
            "r",
            "--tool-returns-hash",
            "t",
            "--env-image",
            "ubuntu",
            "--expect",
            '{"status": "fail"}',
        ],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    assert result.returncode == 0, result.stderr
    case = json.loads((tmp_path / "frozen_cases" / "c1" / "case.json").read_text(encoding="utf-8"))
    assert case["task_id"] == "t1"
    assert case["expect"] == {"status": "fail"}
