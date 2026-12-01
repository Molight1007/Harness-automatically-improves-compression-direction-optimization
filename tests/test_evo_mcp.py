from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import pytest

from evo.adapters.mcp import MCPClient, MCPError
from evo.application.candidate import create_candidate


def _client(root: Path) -> MCPClient:
    return MCPClient(root, timeout=30.0)


def test_repo_inspect_counts_python_files(tmp_path: Path):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "mod.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    (tmp_path / "readme.md").write_text("hello\n", encoding="utf-8")

    payload = _client(tmp_path).call_tool("evo_repo_inspect", {"root": "."})

    assert payload["files"] == 2
    assert payload["py_files"] == 1
    assert "pkg" in payload["top_dirs"]


def test_measure_k_returns_per_file_and_total(tmp_path: Path):
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "mod.py").write_text("def f():\n    return 1\n", encoding="utf-8")

    payload = _client(tmp_path).call_tool(
        "evo_measure_k", {"root": ".", "paths": ["pkg/mod.py"]}
    )

    assert payload["k_lines_nb"] > 0
    assert payload["files"]["pkg/mod.py"]["k_lines_nb"] > 0


def test_ledger_read_limits_entries(tmp_path: Path):
    rows = [{"run_id": "r1", "round": i, "verdict": "keep"} for i in range(5)]
    (tmp_path / "ledger.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
    )

    payload = _client(tmp_path).call_tool("evo_ledger_read", {"limit": 2})

    assert payload["count"] == 2
    assert payload["truncated"] is True
    assert payload["entries"][0]["round"] == 0


def test_frozen_case_get_reads_case(tmp_path: Path):
    case_dir = tmp_path / "frozen_cases" / "c1"
    case_dir.mkdir(parents=True)
    (case_dir / "case.json").write_text(
        json.dumps(
            {
                "case_id": "c1",
                "task_id": "t1",
                "model": "m",
                "prompt_hash": "p",
                "retrieval_hash": "r",
                "tool_returns_hash": "t",
                "env_image": "img",
                "expect": {"status": "fail"},
                "replay_status": "frozen",
                "replay_10of10": True,
            }
        ),
        encoding="utf-8",
    )

    payload = _client(tmp_path).call_tool("evo_frozen_case_get", {"case_id": "c1"})

    assert payload["task_id"] == "t1"
    assert payload["hash_ok"] is True


def test_gate_eval_runs_read_only_gate(tmp_path: Path):
    request = {
        "validity": {
            "missing_frac": 0.0,
            "infra_frac": 0.0,
            "token_coverage": 1.0,
            "complete": True,
            "agent_fail_frac": 0.0,
        },
        "scores": {
            "tasks": ["t1", "t2"],
            "reference": [1.0, 1.0],
            "candidate": [1.0, 1.0],
            "margin": 0.1,
        },
        "holdout": {
            "tasks": ["h1"],
            "reference": [1.0],
            "candidate": [1.0],
            "margin": 0.1,
        },
        "k": {
            "before": {"k_lines_nb": 100, "k_ast": 100, "k_chars": 1000, "k_bytes": 1000, "k_gzip": 500, "k_cc": 10},
            "after": {"k_lines_nb": 90, "k_ast": 90, "k_chars": 900, "k_bytes": 900, "k_gzip": 450, "k_cc": 9},
            "min_lines": 10,
            "min_pct": 0.005,
        },
        "tokens": {
            "before": {"t1": 100, "t2": 100},
            "after": {"t1": 90, "t2": 90},
            "tolerance": 0.1,
        },
        "protection": {"hits": [], "frozen_patch": False, "public_signature_changed": False},
        "round": 0,
        "protection_until": 0,
        "task_margin": 0.1,
        "n_boot": 1000,
        "alpha": 0.05,
        "seed": 0,
        "text_k": {
            "before": {"chars": 1000, "bytes": 1000, "gzip": 500, "lines": 100, "tokens": 200},
            "after": {"chars": 900, "bytes": 900, "gzip": 450, "lines": 90, "tokens": 180},
        },
    }
    (tmp_path / "gate.json").write_text(json.dumps(request), encoding="utf-8")

    payload = _client(tmp_path).call_tool("evo_gate_eval", {"request_path": "gate.json"})

    assert payload["verdict"] == "accept"

    request["text_k"]["after"]["chars"] = 1100
    (tmp_path / "gate.json").write_text(json.dumps(request), encoding="utf-8")
    rejected = _client(tmp_path).call_tool("evo_gate_eval", {"request_path": "gate.json"})
    assert rejected["verdict"] == "reject"


def test_f_write_requires_allow_write(tmp_path: Path):
    with pytest.raises(MCPError, match="not allowed"):
        _client(tmp_path).call_tool(
            "evo_candidate_write",
            {"candidate_id": "c1", "path": "a.py", "content": "x = 1\n"},
        )


def test_f_write_updates_candidate_worktree(tmp_path: Path):
    subject = tmp_path / "subject"
    subject.mkdir()
    (subject / "a.py").write_text("x = 1\n", encoding="utf-8")
    work = tmp_path / "work"
    candidate = create_candidate(subject, work, "c1")
    client = MCPClient(
        tmp_path,
        candidate_root=work,
        allow_write=True,
        timeout=30.0,
    )

    payload = client.call_tool(
        "evo_candidate_write",
        {"candidate_id": "c1", "path": "pkg/b.py", "content": "y = 2\n"},
    )

    assert (candidate.root / "pkg" / "b.py").read_text(encoding="utf-8") == "y = 2\n"
    assert payload["snapshot_id"] != candidate.snapshot_id
    compiled = client.call_tool("evo_candidate_compile", {"candidate_id": "c1"})
    assert compiled["ok"] is True


def test_office_inspect_reads_docx(tmp_path: Path):
    path = tmp_path / "draft.docx"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            "word/document.xml",
            "<w:document><w:body><w:p><w:r><w:t>Hello {{name}}</w:t></w:r></w:p></w:body></w:document>",
        )

    payload = _client(tmp_path).call_tool(
        "evo_office_inspect", {"path": "draft.docx"}
    )

    assert payload["kind"] == "docx"
    assert "{{name}}" in payload["placeholders"]


def test_generic_server_command_and_list_tools(tmp_path: Path):
    client = MCPClient(
        tmp_path,
        server_command=[sys.executable, "-m", "evo_mcp.server"],
    )

    tools = client.list_tools()

    names = {tool["name"] for tool in tools}
    assert "evo_repo_inspect" in names
    assert "evo_gate_eval" in names


def test_unknown_tool_is_rejected_before_server_start(tmp_path: Path):
    with pytest.raises(MCPError, match="not allowed"):
        _client(tmp_path).call_tool("evo_write_everything", {})


def test_path_escape_is_rejected(tmp_path: Path):
    with pytest.raises(MCPError, match="escapes"):
        _client(tmp_path).call_tool(
            "evo_measure_k", {"root": ".", "paths": ["../outside.py"]}
        )
