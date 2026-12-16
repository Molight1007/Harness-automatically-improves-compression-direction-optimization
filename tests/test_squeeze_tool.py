"""Unit tests for the outer compression tool (squeeze/).

These run on the server venv only (local test execution is disallowed by project rule).
"""

from __future__ import annotations

import json

import pytest

from squeeze import audit, cli, gates, impl, k, llm, normalize, review, rewrite, solve, v3util


# ------------------------------------------------------------------ k


def test_k_measure_counts_only_net_lines():
    src = '"""doc"""\n# comment\n\ndef f():\n    x = 1\n    return x\n'
    assert k.count_lines_nb(src) == 3
    m = k.measure({"a.py": src})
    assert m["k_lines_nb"] == 3
    assert m["k_lines"] == 6


# ------------------------------------------------------------------ normalize


def test_normalize_relocates_and_fixes_wrong_counts():
    src = "def a():\n    x = 1\n    return x\n\ndef b():\n    y = 2\n    return y\n"
    diff = (
        "diff --git a/m.py b/m.py\n"
        "--- a/m.py\n+++ b/m.py\n"
        "@@ -5,99 +5,99 @@\n"
        " def b():\n"
        "-    y = 2\n"
        "-    return y\n"
        "+    y = 3\n"
        "+    return y + 1\n"
    )
    res = normalize.normalize_diff(diff, {"m.py": src})
    assert not res.errors, res.errors
    assert res.texts["m.py"] == (
        "def a():\n    x = 1\n    return x\n\n"
        "def b():\n    y = 3\n    return y + 1\n"
    )


def test_normalize_handles_zero_context_hunk():
    src = "def a():\n    x = 1\n    return x\n"
    diff = (
        "diff --git a/m.py b/m.py\n--- a/m.py\n+++ b/m.py\n"
        "@@ -2,1 +2,1 @@\n"
        "-    x = 1\n"
        "+    x = 2\n"
    )
    res = normalize.normalize_diff(diff, {"m.py": src})
    assert not res.errors, res.errors
    assert res.texts["m.py"] == "def a():\n    x = 2\n    return x\n"


def test_normalize_rejects_wrong_deleted_line():
    src = "def f():\n    return 1\n"
    diff = (
        "diff --git a/m.py b/m.py\n--- a/m.py\n+++ b/m.py\n"
        "@@ -1,2 +1,2 @@\n"
        " def f():\n"
        "-    return 999\n"
        "+    return 2\n"
    )
    res = normalize.normalize_diff(diff, {"m.py": src})
    assert res.errors and "不一致" in res.errors[0]


def test_normalize_merges_overlapping_hunks():
    src = (
        "def f():\n"
        "    a = 1\n"
        "    b = 2\n"
        "    c = 3\n"
        "    d = 4\n"
        "    return a + b + c + d\n"
    )
    diff = (
        "diff --git a/m.py b/m.py\n--- a/m.py\n+++ b/m.py\n"
        "@@ -2,3 +2,3 @@\n"
        "     a = 1\n"
        "-    b = 2\n"
        "+    b = 20\n"
        "     c = 3\n"
        "@@ -3,3 +3,3 @@\n"
        "     b = 2\n"
        "     c = 3\n"
        "-    d = 4\n"
        "+    d = 40\n"
    )
    res = normalize.normalize_diff(diff, {"m.py": src})
    assert not res.errors, res.errors
    assert res.texts["m.py"] == (
        "def f():\n"
        "    a = 1\n"
        "    b = 20\n"
        "    c = 3\n"
        "    d = 40\n"
        "    return a + b + c + d\n"
    )
    assert any("重叠" in line for line in res.report)


# ------------------------------------------------------------------ gates


def test_specialization_gate_blocks_task_repo_and_nodeid():
    clean = gates.check_specialization(
        {"change": "给循环加提前退出", "why_it_works": "省时间", "generalization": "通用循环控制"},
        "diff --git a/a.py b/a.py\n@@ -1 +1 @@\n+    if done:\n+        break\n",
    )
    assert clean == []

    diff = (
        "diff --git a/a.py b/a.py\n@@ -1 +1 @@\n"
        '+if repo == "django" or task == "django__django-10554":\n'
        '+    run("tests/test_client.py::test_defaults")\n'
    )
    bad = gates.check_specialization(
        {"change": "针对 django__django-10554 加特判", "why_it_works": "x", "generalization": "通用"},
        diff,
    )
    assert len(bad) >= 2, bad


# ------------------------------------------------------------------ solve validation


def test_batch_validate_requires_generalization_and_flaw_reason():
    v = solve._batch_validate({"I2"}, convert_flaws=False)
    ok_sol = {
        "problem_id": "I2", "type": "rewrite",
        "targets": [{"path": "a.py", "symbol": "f", "start": 0, "end": 0}],
        "change": "c", "contract": "same output for callers",
        "why_it_works": "w", "generalization": "g",
    }
    assert v({"solutions": [ok_sol], "design_flaws": []}) == []

    no_gen = {k2: ok_sol[k2] for k2 in ok_sol if k2 != "generalization"}
    assert any("generalization" in e for e in v({"solutions": [no_gen], "design_flaws": []}))
    no_contract = {k2: ok_sol[k2] for k2 in ok_sol if k2 != "contract"}
    assert any("contract" in e for e in v({"solutions": [no_contract], "design_flaws": []}))

    flaw = {
        "problem_id": "I2", "where": "a.py:1", "symptom": "s", "root_cause": "r",
        "consequence": "c", "suggestion": "b",
    }
    v_convert = solve._batch_validate({"I2"}, convert_flaws=True)
    assert any("why_not_auto" in e for e in v_convert({"solutions": [], "design_flaws": [flaw]}))
    flaw2 = dict(flaw, why_not_auto="需要外部接口")
    assert v_convert({"solutions": [], "design_flaws": [flaw2]}) == []


def test_review_validate_accepts_allow_or_reject_only():
    assert review._validate({"verdict": "allow", "reason": "等价简化"}) == []
    assert review._validate({"verdict": "REJECT", "reason": "截断历史"}) == []
    assert review._validate({"verdict": "maybe", "reason": "x"})
    assert review._validate({"verdict": "allow"})


# ------------------------------------------------------------------ context_for


def test_context_for_returns_full_function_and_callsites():
    sources = {
        "m.py": "def f():\n    return 1\n\n\ndef g():\n    return f()\n",
    }
    ctx = v3util.context_for(sources, "m.py:2")
    assert "完整实现" in ctx
    assert "def f():" in ctx
    assert "调用点 m.py:6" in ctx


# ------------------------------------------------------------------ rewrite caps


class _TruncClient:
    def __init__(self, replies):
        self.caps = []
        self._replies = list(replies)

    def ask(self, system, user, tag="", max_tokens=None):
        self.caps.append(max_tokens)
        idx = min(len(self.caps) - 1, len(self._replies) - 1)
        reply = self._replies[idx]
        if isinstance(reply, Exception):
            raise reply
        return reply


def test_propose_diff_retries_with_larger_cap_on_truncation(tmp_path):
    ok = "```diff\ndiff --git a/m.py b/m.py\n```"
    client = _TruncClient([
        llm.LLMError("response truncated by max_tokens"),
        llm.LLMError("response truncated by max_tokens"),
        ok,
    ])
    sol = {"problem_id": "I1", "type": "rewrite", "targets": [{"path": "m.py", "start": 0, "end": 0}]}
    out = rewrite.propose_diff(client, {"m.py": "x = 1\n"}, sol)
    assert out == ok
    assert client.caps == [8000, 16000, 32000]


def test_propose_diff_reports_truncation_if_bigger_cap_is_refused():
    client = _TruncClient([
        llm.LLMError("response truncated by max_tokens"),
        llm.LLMError("response truncated by max_tokens"),
        llm.LLMError("request failed: max_tokens too large"),
    ])
    sol = {"problem_id": "I1", "type": "rewrite", "targets": [{"path": "m.py", "start": 0, "end": 0}]}
    with pytest.raises(llm.LLMError, match="truncated"):
        rewrite.propose_diff(client, {"m.py": "x = 1\n"}, sol)


# ------------------------------------------------------------------ consolidate grouping


def test_select_groups_keeps_a_representative_for_every_group():
    allowed = {f"I{i}" for i in range(1, 7)}
    groups = [
        {"pattern": "p1", "ids": ["I1", "I2", "I3"], "keep_ids": ["I2", "I1"]},
        {"pattern": "p2", "ids": ["I4", "I5"], "keep_ids": ["I5"]},
        {"pattern": "p3", "ids": ["I6"], "keep_ids": []},
    ]
    keep, notes = impl.select_groups(groups, allowed, 4)
    assert keep[:3] == ["I2", "I5", "I6"]
    assert len(keep) == 4 and "I1" in keep
    assert notes == []

    keep2, notes2 = impl.select_groups(groups, allowed, 2)
    assert keep2 == ["I2", "I5"]
    assert notes2 and "超过上限" in notes2[0]


class _SeqClient:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls: list[dict] = []

    def ask(self, system, user, tag="", max_tokens=None):
        self.calls.append({"user": user, "tag": tag, "max_tokens": max_tokens})
        return self.replies[min(len(self.calls) - 1, len(self.replies) - 1)]


def test_consolidate_retries_until_every_id_is_grouped(tmp_path):
    findings = [{"id": f"I{i}", "where": f"a.py:{i}", "what": f"w{i}", "kind": "token"} for i in range(1, 6)]
    incomplete = json.dumps({"groups": [
        {"pattern": "p1", "ids": ["I1", "I2"], "keep_ids": ["I1"]},
        {"pattern": "p2", "ids": ["I3", "I4"], "keep_ids": ["I4"]},
    ]}, ensure_ascii=False)
    complete = json.dumps({"groups": [
        {"pattern": "p1", "ids": ["I1", "I2", "I3"], "keep_ids": ["I1"]},
        {"pattern": "p2", "ids": ["I4", "I5"], "keep_ids": ["I4"]},
    ], "drop_note": "两类问题"}, ensure_ascii=False)
    client = _SeqClient([incomplete, complete])
    keep, note = impl.consolidate(client, findings, tmp_path, max_keep=3)
    assert keep == ["I1", "I4"]
    assert len(client.calls) == 2
    assert "不合格" in client.calls[1]["user"] and "I5" in client.calls[1]["user"]
    assert "两类问题" in note


# ------------------------------------------------------------------ probe -> S1


def test_audit_build_injects_static_candidates_into_prompt(tmp_path):
    sources = {"a.py": "def dead_helper():\n    return 1\n\ndef used():\n    return 2\n"}
    chunks = [{
        "id": "c1", "files": ["a.py"], "parts": [{"path": "a.py", "start": 1, "end": 5}],
        "chars": len(sources["a.py"]), "neighbors": [],
    }]
    harness_map = {
        "functions": [{"id": "F1", "name": "used", "purpose": "p", "where": ["a.py:4-5"]}],
        "workflow": [],
    }
    reply = json.dumps({
        "functions": [{
            "id": "F1", "name": "used", "contract": "c", "call_path": "a.py:4",
            "verdict": "active", "replaced_by": "",
            "code_blocks": [{"where": "a.py:4-5", "does": "d"}], "relations": [],
        }],
        "useless": [],
    }, ensure_ascii=False)
    client = _SeqClient([reply])
    out = audit.build(client, harness_map, chunks, sources, tmp_path, entries=["a.py"])
    symbols = {c["symbol"] for c in out["static_candidates"]}
    assert "dead_helper" in symbols
    assert "静态候选" in client.calls[0]["user"]
    assert "dead_helper" in client.calls[0]["user"]


# ------------------------------------------------------------------ _apply_one delta_k


def test_apply_one_records_single_item_delta_k(tmp_path):
    root = tmp_path / "agent"
    root.mkdir()
    (root / "coding_agent.py").write_text(
        "def main():\n    return 1\n\n\ndef self_improve():\n    return 2\n\n\ndef unused_helper():\n    x = 1\n    return x\n",
        encoding="utf-8",
    )
    raw = (
        "```diff\n"
        "diff --git a/coding_agent.py b/coding_agent.py\n"
        "--- a/coding_agent.py\n+++ b/coding_agent.py\n"
        "@@ -7,4 +7,0 @@\n"
        "-def unused_helper():\n"
        "-    x = 1\n"
        "-    return x\n"
        "```\n"
    )
    client = _SeqClient([raw, json.dumps({"verdict": "allow", "reason": "删除零引用函数"}, ensure_ascii=False)])
    sol = {
        "problem_id": "U1", "type": "delete",
        "targets": [{"path": "coding_agent.py", "symbol": "unused_helper", "start": 7, "end": 9}],
        "change": "删除无调用的示例函数", "why_it_works": "没有任何引用", "generalization": "通用删除",
    }
    res = cli._apply_one(root, tmp_path / "out", client, sol, 1, set())
    assert res["applied"], res["reason"]
    assert res["attempts"] == 1
    assert res["delta_k"] == -3
    assert res["review"]["verdict"] == "allow"
    assert "unused_helper" not in (root / "coding_agent.py").read_text(encoding="utf-8")


def test_apply_one_blocks_review_reject_and_retries(tmp_path):
    root = tmp_path / "agent"
    root.mkdir()
    (root / "coding_agent.py").write_text(
        "def main():\n    return 1\n\n\ndef self_improve():\n    return 2\n\n\ndef unused_helper():\n    x = 1\n    return x\n",
        encoding="utf-8",
    )
    raw = (
        "```diff\n"
        "diff --git a/coding_agent.py b/coding_agent.py\n"
        "--- a/coding_agent.py\n+++ b/coding_agent.py\n"
        "@@ -7,4 +7,0 @@\n"
        "-def unused_helper():\n"
        "-    x = 1\n"
        "-    return x\n"
        "```\n"
    )
    reject = json.dumps({
        "verdict": "reject", "reason": "截断工具输出会让模型看不到完整内容",
        "suggested_fix": "只删除真正零引用的死代码",
    }, ensure_ascii=False)
    allow = json.dumps({"verdict": "allow", "reason": "仅删除零引用函数", "suggested_fix": "none"}, ensure_ascii=False)
    sol = {
        "problem_id": "U1", "type": "delete",
        "targets": [{"path": "coding_agent.py", "symbol": "unused_helper", "start": 7, "end": 9}],
        "change": "删除无调用的示例函数", "why_it_works": "没有任何引用", "generalization": "通用删除",
    }

    blocked = cli._apply_one(root, tmp_path / "out1", _SeqClient([raw, reject, raw, reject]), sol, 1, set())
    assert not blocked["applied"]
    assert blocked["attempts"] == 2
    assert "审查门" in blocked["reason"]
    assert blocked["review"]["verdict"] == "reject"
    assert "unused_helper" in (root / "coding_agent.py").read_text(encoding="utf-8")

    retried = cli._apply_one(root, tmp_path / "out2", _SeqClient([raw, reject, raw, allow]), sol, 1, set())
    assert retried["applied"], retried["reason"]
    assert retried["attempts"] == 2
    assert retried["review"]["verdict"] == "allow"


# ------------------------------------------------------------------ prompt neutrality


def test_prompts_are_neutral_and_share_review_method():
    from squeeze import harnessmap

    prompts = {
        "REVIEW_METHOD": v3util.REVIEW_METHOD,
        "S0_CHUNK": harnessmap._SYSTEM_CHUNK,
        "S0_MERGE": harnessmap._SYSTEM_MERGE,
        "S1": audit._SYSTEM,
        "S1_MISSING": audit._MISSING_SYSTEM,
        "S2": impl._SYSTEM,
        "S2_CONSOLIDATE": impl._CONSOLIDATE_SYSTEM,
        "S3": solve._SYSTEM,
        "S3_CONVERT": solve._CONVERT_ADDON,
        "S4_REVIEW": review._SYSTEM,
    }
    forbidden = ("harness", "coding agent", "coding-agent", "解题", "模型能看到", "评分")
    for name, text in prompts.items():
        for bad in forbidden:
            assert bad not in text, f"{name} 出现 {bad}"
    for name in ("S1", "S2", "S3"):
        assert "审查方法" in prompts[name]
    assert sum(len(x) for x in prompts.values()) < 8000
