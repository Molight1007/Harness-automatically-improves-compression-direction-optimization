"""Unit tests for squeeze/hosts/hgm.py (Form A: pick + materialize HGM's final agent).

These run on the server venv only (local test execution is disallowed by project rule);
`patch` is exercised as a subprocess (present at /usr/bin/patch on the server).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from squeeze import cli
from squeeze.hosts import common, hgm


def _diff(path: str, old: str, new: str) -> str:
    return (
        f"diff --git a/{path} b/{path}\n"
        f"--- a/{path}\n"
        f"+++ b/{path}\n"
        f"@@ -1 +1 @@\n"
        f"-{old}\n"
        f"+{new}\n"
    )


def _write_record(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, indent=2) + "\n")


def _node(nid, commit, parent, mean, num_evals):
    return {
        "commit_id": commit,
        "id": nid,
        "parent_id": parent,
        "mean_utility": mean,
        "num_evals": num_evals,
    }


# ------------------------------------------------------------------ JSON stream / nodes


def test_load_tree_nodes_uses_last_multiline_record(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    _write_record(
        run / "hgm_metadata.jsonl",
        [
            {"n_task_evals": 0, "nodes": [_node(1, "n1", 0, float("inf"), 0)]},
            {"n_task_evals": 2, "nodes": [_node(1, "n1", 0, 0.5, 2)]},
        ],
    )
    nodes = hgm.load_tree_nodes(run)
    assert len(nodes) == 1 and nodes[0]["commit_id"] == "n1"
    assert nodes[0]["mean_utility"] == 0.5


def test_load_tree_nodes_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        hgm.load_tree_nodes(tmp_path)


# ------------------------------------------------------------------ posterior rule


def test_beta_cdf_and_quantile_match_known_cases():
    assert hgm.beta_cdf(0.5, 1, 1) == pytest.approx(0.5)
    assert hgm.beta_cdf(0.5, 6, 1) == pytest.approx(0.5**6)
    assert hgm.beta_quantile(0.5, 1, 1) == pytest.approx(0.5, abs=1e-6)
    assert hgm.beta_quantile(0.5, 6, 1) == pytest.approx(0.5 ** (1 / 6), abs=1e-6)
    q = hgm.beta_quantile(0.3, 5, 2)
    assert hgm.beta_cdf(q, 5, 2) == pytest.approx(0.3, abs=1e-6)


def test_node_counts_rebuilds_success_failure_and_rejects_inf():
    assert hgm.node_counts({"mean_utility": 0.8, "num_evals": 5}) == (4, 1)
    assert hgm.node_counts({"mean_utility": 1.0, "num_evals": 5}) == (5, 0)
    assert hgm.node_counts({"mean_utility": float("inf"), "num_evals": 0}) is None
    assert hgm.node_counts({"mean_utility": 0.5, "num_evals": 0}) is None


def test_choose_final_picks_highest_posterior_and_skips_unevaluated():
    nodes = [
        _node(1, "a", 0, 0.8, 5),          # 4/5
        _node(2, "b", 0, 1.0, 5),          # 5/5 -> higher median posterior
        _node(3, "c", 2, float("inf"), 0),  # never evaluated
        _node(4, "d", 2, float("inf"), 0),
    ]
    picked, rule = hgm.choose_final(nodes)
    assert picked["commit_id"] == "b"
    assert "best-belief" in rule


def test_choose_final_explicit_node_and_missing():
    nodes = [_node(1, "a", 0, 0.8, 5), _node(2, "b", 0, 1.0, 5)]
    picked, rule = hgm.choose_final(nodes, node="a")
    assert picked["commit_id"] == "a" and "explicit" in rule
    with pytest.raises(KeyError):
        hgm.choose_final(nodes, node="zzz")
    with pytest.raises(ValueError):
        hgm.choose_final([_node(3, "c", 0, float("inf"), 0)])


# ------------------------------------------------------------------ materialize


def _mini_run(tmp_path: Path) -> Path:
    run = tmp_path / "run"
    (run / "initial" / "src").mkdir(parents=True)
    (run / "initial" / "src" / "coding_agent.py").write_text("v0\n", encoding="utf-8")
    (run / "n1").mkdir()
    (run / "n1" / "metadata.json").write_text(
        json.dumps({"run_id": "n1", "parent_commit": "initial"}), encoding="utf-8"
    )
    (run / "n1" / "model_patch.diff").write_text(
        _diff("coding_agent.py", "v0", "v1"), encoding="utf-8"
    )
    (run / "n2").mkdir()
    (run / "n2" / "metadata.json").write_text(
        json.dumps({"run_id": "n2", "parent_commit": "n1"}), encoding="utf-8"
    )
    (run / "n2" / "model_patch.diff").write_text(
        _diff("coding_agent.py", "v1", "v2"), encoding="utf-8"
    )
    return run


def test_materialize_applies_parent_chain_in_order(tmp_path):
    run = _mini_run(tmp_path)
    dest = tmp_path / "out" / "candidate"
    info = hgm.materialize(run, "n2", dest)
    assert (dest / "coding_agent.py").read_text(encoding="utf-8") == "v2\n"
    assert [Path(p).name for p in info["patches"]] == ["model_patch.diff", "model_patch.diff"]
    assert [Path(p).parent.name for p in info["patches"]] == ["n1", "n2"]


def test_materialize_rejects_initial_and_missing_metadata(tmp_path):
    run = _mini_run(tmp_path)
    with pytest.raises(ValueError):
        hgm.materialize(run, "initial", tmp_path / "out")
    with pytest.raises(FileNotFoundError):
        hgm.materialize(run, "nope", tmp_path / "out")


def test_prune_pycache_removes_nested_cache_dirs(tmp_path):
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "a.pyc").write_bytes(b"")
    (tmp_path / "sub" / "__pycache__").mkdir(parents=True)
    assert common.prune_pycache(tmp_path) == 2
    assert not (tmp_path / "__pycache__").exists()
    assert not (tmp_path / "sub" / "__pycache__").exists()


def test_apply_patch_failure_raises(tmp_path):
    run = _mini_run(tmp_path)
    (run / "n2" / "model_patch.diff").write_text(
        _diff("coding_agent.py", "NOT-THE-CONTENT", "v9"), encoding="utf-8"
    )
    with pytest.raises(RuntimeError):
        hgm.materialize(run, "n2", tmp_path / "out2")


# ------------------------------------------------------------------ extract_final


def test_extract_final_writes_posthoc_and_strips_nested_agent(tmp_path):
    run = _mini_run(tmp_path)
    nested = run / "initial" / "src" / "best_agent"
    nested.mkdir()
    (nested / "coding_agent.py").write_text("stale\n", encoding="utf-8")
    _write_record(
        run / "hgm_metadata.jsonl",
        [{"n_task_evals": 5, "nodes": [_node(1, "n1", 0, 1.0, 5), _node(2, "n2", 1, float("inf"), 0)]}],
    )
    out = tmp_path / "out"
    info = hgm.extract_final(run, out)
    assert info["node"]["commit_id"] == "n1"
    assert info["n_success"] == 5 and info["n_failure"] == 0
    assert info["excluded_nested_agents"] == ["best_agent"]
    assert not (out / "candidate" / "best_agent").exists()
    assert (out / "candidate" / "coding_agent.py").read_text(encoding="utf-8") == "v1\n"
    saved = json.loads((out / "posthoc.json").read_text(encoding="utf-8"))
    assert saved["candidate_dir"].endswith("candidate") and saved["nodes_total"] == 2


# ------------------------------------------------------------------ CLI wiring


def test_parser_accepts_block_posthoc():
    args = cli.build_parser().parse_args(
        ["block", "posthoc", "--host", "hgm", "--run-dir", "r", "--out", "o"]
    )
    assert args.func is cli.cmd_block_posthoc
    assert args.eps == 0.5 and args.node is None and args.initial is None
    assert args.entry == ["coding_agent.py"]


def test_cmd_block_posthoc_reports_extraction_error(tmp_path, capsys):
    args = cli.build_parser().parse_args(
        ["block", "posthoc", "--host", "hgm", "--run-dir", str(tmp_path / "nope"), "--out", str(tmp_path / "o")]
    )
    assert cli.cmd_block_posthoc(args) == 1
    out = json.loads(capsys.readouterr().out.strip())
    assert out["host"] == "hgm" and "error" in out
