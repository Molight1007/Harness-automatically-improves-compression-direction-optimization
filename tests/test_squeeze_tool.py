"""Unit tests for the outer compression tool (squeeze/).

These run on the server venv only (local test execution is disallowed by project rule).
"""

from __future__ import annotations

import json

import pytest

from squeeze import audit, cli, gates, impl, k, llm, normalize, prep, review, rewrite, solve, v3util, verify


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


def test_select_groups_ranks_by_severity_and_gain_not_model_order():
    allowed = {f"I{i}" for i in range(1, 7)}
    findings = [
        {"id": "I1", "severity": "low", "gain": "unknown"},
        {"id": "I2", "severity": "low", "gain": "unknown"},
        {"id": "I3", "severity": "medium", "gain": "unknown"},
        {"id": "I4", "severity": "high", "gain": "unknown"},
        {"id": "I5", "severity": "medium", "gain": "每条省 1 次调用"},
        {"id": "I6", "severity": "high", "gain": "unknown"},
    ]
    groups = [
        {"pattern": "p1", "ids": ["I1", "I2"], "keep_ids": ["I1"]},
        {"pattern": "p2", "ids": ["I3", "I4"], "keep_ids": ["I3"]},
        {"pattern": "p3", "ids": ["I5"], "keep_ids": ["I5"]},
        {"pattern": "p4", "ids": ["I6"], "keep_ids": ["I6"]},
    ]
    keep, notes = impl.select_groups(groups, allowed, 2, findings=findings)
    assert keep == ["I4", "I6"]
    assert notes and "超过上限" in notes[0] and "2 组未留代表" in notes[0]
    keep3, _ = impl.select_groups(groups, allowed, 3, findings=findings)
    assert keep3 == ["I4", "I6", "I5"]


def test_impl_markdown_lists_dropped_findings():
    data = {
        "implementations": [], "inefficiencies": [
            {"id": "I1", "kind": "costly", "severity": "high", "where": "a.py:1", "function_id": "F1", "what": "w"},
        ],
        "dropped_findings": [
            {"id": "I9", "orig_id": "I7", "kind": "waste", "severity": "low", "where": "a.py:9",
             "function_id": "F2", "what": "并入 I1"},
        ],
        "drop_note": "同根因归并",
    }
    md = impl.markdown(data)
    assert "已归并的低效条目" in md and "I7" in md and "同根因归并" in md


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

    blocked = cli._apply_one(root, tmp_path / "out1", _SeqClient([raw, reject, raw, reject, raw, reject]), sol, 1, set())
    assert not blocked["applied"]
    assert blocked["attempts"] == 3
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
        "S0_FLOW": harnessmap._SYSTEM_FLOW,
        "S1": audit._SYSTEM,
        "S1_MISSING": audit._MISSING_SYSTEM,
        "S1_UNCLAIMED": audit._UNCLAIMED_SYSTEM,
        "S2": impl._SYSTEM,
        "S2_WORKFLOW": impl._WORKFLOW_SYSTEM,
        "S2_CONSOLIDATE": impl._CONSOLIDATE_SYSTEM,
        "S3": solve._SYSTEM,
        "S3_CONVERT": solve._CONVERT_ADDON,
        "S4_REVIEW": review._SYSTEM,
        "S4_OVERALL": review._SYSTEM_OVERALL,
    }
    forbidden = ("harness", "coding agent", "coding-agent", "解题", "模型能看到", "评分")
    for name, text in prompts.items():
        for bad in forbidden:
            assert bad not in text, f"{name} 出现 {bad}"
    for name in ("S1", "S2", "S3"):
        assert "审查方法" in prompts[name]
    assert sum(len(x) for x in prompts.values()) < 12000


# ------------------------------------------------------------------ v5: coverage, low_value, workflow, plan, gates


class _RecClient:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls: list[dict] = []

    def ask(self, system, user, tag="", max_tokens=None):
        self.calls.append({"system": system, "user": user, "tag": tag, "max_tokens": max_tokens})
        return self.replies[min(len(self.calls) - 1, len(self.replies) - 1)]


def test_audit_unclaimed_symbols_detects_missing_card():
    sources = {"a.py": "def dead():\n    return 1\n\n\ndef used():\n    return 2\n"}
    entries = [{"where": ["a.py:4-5"], "code_blocks": []}]
    missing = audit.unclaimed_symbols(sources, entries)
    assert [m["symbol"] for m in missing] == ["dead"]


def test_audit_build_claims_uncovered_symbols_and_records_low_value(tmp_path):
    sources = {
        "a.py": (
            "def dead_helper():\n    return 1\n\n\n"
            "def used():\n    return 2\n\n\n"
            "def wrap():\n    return used()\n"
        )
    }
    chunks = [{
        "id": "c1", "files": ["a.py"], "parts": [{"path": "a.py", "start": 1, "end": 10}],
        "chars": len(sources["a.py"]), "neighbors": [],
    }]
    harness_map = {
        "functions": [{"id": "F1", "name": "used", "purpose": "p", "where": ["a.py:5-6"]}],
        "workflow": [],
    }
    chunk_reply = json.dumps({
        "functions": [{
            "id": "F1", "name": "used", "contract": "c", "call_path": "a.py:5",
            "verdict": "active", "replaced_by": "none",
            "code_blocks": [{"where": "a.py:5-6", "does": "d"}], "relations": [],
        }],
        "useless": [],
        "low_value": [{
            "name": "wrap", "where": "a.py:9-10", "contract": "只转发 used",
            "why_low_value": "没有增加任何信息的简单包装", "action": "rewrite", "evidence": "a.py:10",
        }],
    }, ensure_ascii=False)
    unclaimed_reply = json.dumps({
        "functions": [{
            "id": "", "name": "死代码辅助", "purpose": "未使用", "contract": "无消费方",
            "call_path": "none", "verdict": "unwired", "replaced_by": "none",
            "code_blocks": [{"where": "a.py:1-2", "does": "返回常量"}], "relations": [],
        }]
    }, ensure_ascii=False)
    client = _RecClient([chunk_reply, unclaimed_reply])
    out = audit.build(client, harness_map, chunks, sources, tmp_path, entries=["a.py"])
    assert len(client.calls) == 2
    assert "未覆盖符号清单" in client.calls[1]["user"] and "dead_helper" in client.calls[1]["user"]
    assert len(out["uncovered_symbols"]) == 0
    assert len(out["low_value"]) == 1 and out["low_value"][0]["kind"] == "low_value"
    assert out["low_value"][0]["action"] == "rewrite"
    assert any(f["name"] == "死代码辅助" and f["status"] == "unwired" for f in out["functions"])


def test_audit_records_unclaimed_symbols_when_claim_reply_is_wrong(tmp_path):
    sources = {"a.py": "def dead():\n    return 1\n\n\ndef used():\n    return 2\n"}
    chunks = [{
        "id": "c1", "files": ["a.py"], "parts": [{"path": "a.py", "start": 1, "end": 5}],
        "chars": len(sources["a.py"]), "neighbors": [],
    }]
    harness_map = {"functions": [{"id": "F1", "name": "used", "purpose": "p", "where": ["a.py:4-5"]}], "workflow": []}
    chunk_reply = json.dumps({
        "functions": [{
            "id": "F1", "name": "used", "contract": "c", "call_path": "a.py:4",
            "verdict": "active", "replaced_by": "none",
            "code_blocks": [{"where": "a.py:4-5", "does": "d"}], "relations": [],
        }],
        "useless": [], "low_value": [],
    }, ensure_ascii=False)
    off_target_reply = json.dumps({
        "functions": [{
            "id": "F1", "contract": "c", "call_path": "a.py:4", "verdict": "active",
            "replaced_by": "none", "code_blocks": [{"where": "a.py:4-5", "does": "d"}], "relations": [],
        }]
    }, ensure_ascii=False)
    client = _RecClient([chunk_reply, off_target_reply])
    out = audit.build(client, harness_map, chunks, sources, tmp_path, entries=["a.py"])
    assert [s["symbol"] for s in out["uncovered_symbols"]] == ["dead"]
    assert "a.py" not in out["uncovered_files"]


def test_workflow_review_reports_cross_function_waste(tmp_path):
    sources = {
        "m.py": "def build_history():\n    return 'h'\n\n\ndef send(msgs):\n    return msgs\n",
    }
    workflow = [
        {"step": 1, "when": "开始", "what": "构建历史", "where": "m.py:1", "functions": ["F1"]},
        {"step": 2, "when": "每轮", "what": "发送历史并截断", "where": "m.py:5", "functions": ["F2"]},
    ]
    audit_data = {"functions": [
        {"id": "F1", "name": "建历史", "contract": "c1", "where": ["m.py:1-2"], "status": "active"},
        {"id": "F2", "name": "发送", "contract": "c2", "where": ["m.py:5-6"], "status": "active"},
    ]}
    impls = [{"function_id": "F1", "logic": "每轮重新拼接", "contract_check": "ok", "llm_calls": []}]
    reply = json.dumps({"workflow_inefficiencies": [{
        "kind": "duplicate", "where": "m.py:1", "what": "历史每轮重复构建后又被下游截断",
        "why": "同一信息构建两次", "better": "只构建一次并传原对象", "gain": "unknown", "functions": ["F1", "F2"],
    }]}, ensure_ascii=False)
    client = _SeqClient([reply])
    out = impl.workflow_review(client, workflow, audit_data, impls, [], sources, tmp_path)
    assert len(out) == 1 and out[0]["kind"] == "duplicate"
    assert out[0]["function_id"] == "F1,F2"
    assert "构建历史" in client.calls[0]["user"]


def test_callsite_context_shows_callers_and_skips_tests():
    sources = {
        "m.py": "def f():\n    return 1\n\n\ndef g():\n    return f()\n",
        "tests/test_m.py": "def test_f():\n    return f()\n",
    }
    ctx = v3util.callsite_context(sources, ["m.py:2"])
    assert "调用 f" in ctx and "m.py:6" in ctx
    assert "tests/test_m.py" not in ctx


def test_batch_validate_enforces_type_by_kind():
    base = {
        "targets": [{"path": "a.py", "symbol": "f", "start": 1, "end": 2}],
        "change": "c", "contract": "same", "why_it_works": "w", "generalization": "g",
    }
    v_useless = solve._batch_validate({"U1": "useless_function"})
    bad = dict(base, problem_id="U1", type="tool_or_flow")
    assert any("useless_function" in e for e in v_useless({"solutions": [bad], "design_flaws": []}))
    ok = dict(base, problem_id="U1", type="delete")
    assert v_useless({"solutions": [ok], "design_flaws": []}) == []

    v_low = solve._batch_validate({"U2": "low_value"})
    assert any("low_value" in e for e in v_low({"solutions": [dict(base, problem_id="U2", type="tool_or_flow")], "design_flaws": []}))
    assert v_low({"solutions": [dict(base, problem_id="U2", type="merge")], "design_flaws": []}) == []

    v_ineff = solve._batch_validate({"I3": "inefficiency"})
    assert any("inefficiency" in e for e in v_ineff({"solutions": [dict(base, problem_id="I3", type="delete")], "design_flaws": []}))


def test_noop_kind_survives_normalization_and_allows_delete():
    assert impl._norm_kind("always_true") == "noop"
    assert impl._norm_kind("恒真判定") == "noop"
    assert impl._norm_kind("结果无关") == "noop"
    assert impl._norm_kind("costly") == "costly"
    findings = {"inefficiencies": [{"id": "I9", "kind": "noop", "where": "a.py:1", "what": "w", "why": "y"}]}
    problems = solve._problems({"functions": [], "low_value": []}, findings)
    assert problems[0]["kind"] == "noop"
    v_noop = solve._batch_validate({"I9": "noop"})
    base = {
        "targets": [{"path": "a.py", "symbol": "f", "start": 1, "end": 2}],
        "change": "c", "contract": "same", "why_it_works": "w", "generalization": "g",
    }
    assert v_noop({"solutions": [dict(base, problem_id="I9", type="delete")], "design_flaws": []}) == []


def test_plan_apply_order_rewrites_first_and_skips_conflicts():
    sols = [
        {"problem_id": "U1", "type": "delete", "targets": [{"path": "a.py", "symbol": "f", "start": 1, "end": 10}]},
        {"problem_id": "I1", "type": "rewrite", "targets": [{"path": "a.py", "symbol": "f", "start": 1, "end": 10}]},
        {"problem_id": "U2", "type": "delete", "targets": [{"path": "b.py", "symbol": "h", "start": 1, "end": 5}]},
    ]
    plan = solve.plan_apply_order(sols)
    assert [s["problem_id"] for s in plan] == ["I1", "U1", "U2"]
    assert plan[1].get("_skip_reason") and "I1" in plan[1]["_skip_reason"]
    assert not plan[2].get("_skip_reason")


def test_plan_apply_order_skips_same_symbol_with_different_spans():
    sols = [
        {"problem_id": "U5", "type": "delete", "targets": [
            {"path": "config.py", "symbol": "LLMConfig", "start": 12, "end": 61},
            {"path": "config.py", "symbol": "load_config", "start": 63, "end": 143},
        ]},
        {"problem_id": "U8", "type": "delete", "targets": [
            {"path": "config.py", "symbol": "load_config", "start": 193, "end": 204},
        ]},
        {"problem_id": "U9", "type": "delete", "targets": [
            {"path": "config.py", "symbol": "other", "start": 300, "end": 320},
        ]},
    ]
    plan = solve.plan_apply_order(sols)
    assert [s["problem_id"] for s in plan] == ["U5", "U8", "U9"]
    assert not plan[0].get("_skip_reason")
    assert plan[1].get("_skip_reason") and "U5" in plan[1]["_skip_reason"]
    assert not plan[2].get("_skip_reason")


def test_targets_overlap_rules():
    base = {"path": "a.py", "symbol": "f", "start": 1, "end": 10}
    assert solve.targets_overlap(base, dict(base))
    assert solve.targets_overlap(base, {**base, "start": 50, "end": 60})
    assert solve.targets_overlap(base, {**base, "symbol": "g", "start": 5, "end": 15})
    assert not solve.targets_overlap(base, {**base, "symbol": "g", "start": 20, "end": 30})
    assert not solve.targets_overlap(base, {**base, "path": "b.py"})
    assert solve.targets_overlap(base, {**base, "new": True, "start": 0, "end": 0})


def test_signature_gate_and_refresh_targets():
    before = {"a.py": "def f(x):\n    return x\n\n\ndef g(y):\n    return y\n"}
    after = {"a.py": "def f(x, z=0):\n    return x + z\n\n\ndef g(y):\n    return y\n"}
    targets = [{"path": "a.py", "symbol": "f", "start": 1, "end": 2}]
    errs, warns = gates.check_signature_gate(before, after, targets)
    assert not errs and warns and "接口签名变化" in warns[0]
    errs2, _ = gates.check_signature_gate(before, after, [{"path": "a.py", "symbol": "g", "start": 5, "end": 6}])
    assert any("未在方案中声明" in e for e in errs2)
    refreshed = gates.refresh_targets(
        {"a.py": before["a.py"]},
        [{"path": "a.py", "symbol": "f", "start": 99, "end": 99}],
    )
    assert refreshed[0]["start"] == 1 and refreshed[0]["end"] == 2


def test_target_changes_warns_on_unchanged_existing_target():
    errs, warns = gates.check_target_changes(
        {"a.py": "x = 1\n", "b.py": "y = 1\n"},
        {"a.py": "x = 2\n", "b.py": "y = 1\n"},
        [{"path": "a.py"}, {"path": "b.py"}],
    )
    assert errs == []
    assert warns and "b.py" in warns[0]


def test_review_context_includes_before_after_and_callers():
    before = {"m.py": "def f():\n    return 1\n\n\ndef g():\n    return f()\n"}
    after = {"m.py": "def f():\n    return 2\n\n\ndef g():\n    return f()\n"}
    targets = [{"path": "m.py", "symbol": "f", "start": 1, "end": 2}]
    ctx = review.build_context(before, after, targets)
    assert "改前" in ctx and "改后" in ctx and "调用点" in ctx
    assert "return 1" in ctx and "return 2" in ctx
    deleted = {"m.py": "def g():\n    return 0\n"}
    ctx2 = review.build_context(before, deleted, targets)
    assert "已被删除" in ctx2
    ctx3 = review.build_context({"dead.py": "x = 1\n"}, {"dead.py": None}, [{"path": "dead.py"}])
    assert "dead.py" in ctx3 and "x = 1" in ctx3


def test_review_overall_reports_reject(tmp_path):
    reply = json.dumps({"verdict": "reject", "reason": "两处改动互相抵消", "suggested_fix": "保留其一"}, ensure_ascii=False)
    client = _SeqClient([reply])
    out = review.review_overall(
        client,
        [{"problem_id": "I1", "type": "rewrite", "change": "c", "targets": []}],
        "diff --git a/a.py b/a.py\n", tmp_path,
    )
    assert out["verdict"] == "reject" and "互相抵消" in out["reason"]


def test_propose_diff_includes_problem_and_callers():
    client = _SeqClient(["```diff\ndiff --git a/m.py b/m.py\n```"])
    sol = {"problem_id": "I1", "type": "rewrite", "targets": [{"path": "m.py", "start": 0, "end": 0}]}
    rewrite.propose_diff(
        client, {"m.py": "x = 1\n"}, sol,
        problem={"where": "m.py:1", "what": "空耗"}, call_context="--- 调用点 m.py:9 ---",
    )
    user = client.calls[0]["user"]
    assert "原始问题记录" in user and "调用点上下文" in user and "空耗" in user


def test_collect_tests_lists_test_names_readonly(tmp_path):
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_a.py").write_text(
        "def test_one():\n    pass\n\nclass TestX:\n    def test_two(self):\n        pass\n",
        encoding="utf-8",
    )
    (tmp_path / "m.py").write_text("def test_not_in_tests():\n    pass\n", encoding="utf-8")
    names = prep.collect_tests(tmp_path)
    assert names == ["tests/test_a.py::test_one", "tests/test_a.py::TestX.test_two"]


def test_audit_claim_into_existing_function_counts_as_covered(tmp_path):
    sources = {"a.py": "def dead():\n    return 1\n\n\ndef used():\n    return 2\n"}
    chunks = [{
        "id": "c1", "files": ["a.py"], "parts": [{"path": "a.py", "start": 1, "end": 5}],
        "chars": len(sources["a.py"]), "neighbors": [],
    }]
    harness_map = {"functions": [{"id": "F1", "name": "used", "purpose": "p", "where": ["a.py:4-5"]}], "workflow": []}
    chunk_reply = json.dumps({
        "functions": [{
            "id": "F1", "name": "used", "contract": "c", "call_path": "a.py:4",
            "verdict": "active", "replaced_by": "none",
            "code_blocks": [{"where": "a.py:4-5", "does": "d"}], "relations": [],
        }],
        "useless": [], "low_value": [],
    }, ensure_ascii=False)
    claim_into_f1 = json.dumps({
        "functions": [{
            "id": "F1", "contract": "c", "call_path": "a.py:4", "verdict": "active",
            "replaced_by": "none", "code_blocks": [{"where": "a.py:1-2", "does": "死代码"}], "relations": [],
        }]
    }, ensure_ascii=False)
    client = _RecClient([chunk_reply, claim_into_f1])
    out = audit.build(client, harness_map, chunks, sources, tmp_path, entries=["a.py"])
    assert out["uncovered_symbols"] == []
    f1 = out["functions"][0]
    assert any(cb["where"] == "a.py:1-2" for cb in f1["code_blocks"])


def test_impl_build_scores_every_card_including_low_value(tmp_path):
    sources = {"a.py": "def wrap():\n    return 1\n"}
    audit_data = {
        "functions": [{
            "id": "F1", "name": "wrap", "purpose": "p", "contract": "c", "call_path": "a.py:1",
            "where": ["a.py:1-2"], "status": "active", "low_value": True, "low_value_action": "rewrite",
        }],
        "low_value": [{
            "id": "U1", "where": "a.py:1-2", "name": "wrap", "contract": "c",
            "why_low_value": "简单转发", "action": "rewrite", "evidence": "a.py:1",
        }],
    }
    reply = json.dumps({
        "implementations": [{
            "function_id": "F1", "logic": "l", "contract_check": "ok", "impl_score": 6,
            "score_basis": "a.py:1 只转发一次，无额外开销", "llm_calls": [],
            "disposition": "rewrite", "disposition_basis": "可内联，保留契约",
        }],
        "inefficiencies": [],
    }, ensure_ascii=False)
    client = _SeqClient([reply])
    out = impl.build(client, audit_data, sources, tmp_path, harness_map={"workflow": []})
    assert out["function_scores"]["F1"]["impl_score"] == 6
    assert out["function_scores"]["F1"]["s1_verdict"] == "low_value"
    assert out["function_scores"]["F1"]["disposition"] == "rewrite"
    assert "s1_verdict" in client.calls[0]["user"]


def test_brief_index_lists_tests_as_readonly_reference():
    sources = {"m.py": "def f():\n    return 1\n"}
    index = prep.build_index(sources, ["m.py"], tests=["tests/test_m.py::test_f"])
    brief = prep.brief_index(index)
    assert "tests/test_m.py::test_f" in brief and "只读参考" in brief


def test_behavior_tests_run_and_regression(tmp_path):
    root = tmp_path / "agent"
    (root / "tests").mkdir(parents=True)
    (root / "tests" / "test_ok.py").write_text(
        "def test_one():\n    assert 1 + 1 == 2\n", encoding="utf-8"
    )
    base = verify.run_behavior_tests(root)
    assert base["available"] and base["ok"] and base["failed_names"] == []
    (root / "tests" / "test_bad.py").write_text(
        "def test_bad():\n    assert 1 == 2\n", encoding="utf-8"
    )
    after = verify.run_behavior_tests(root)
    assert after["available"] and not after["ok"]
    assert any("test_bad" in n for n in after["failed_names"])
    reg = verify.test_regression(base, after)
    assert reg and "改动前通过" in reg[0]
    assert verify.test_regression(after, after) == []


def test_behavior_tests_unavailable_without_tests_dir(tmp_path):
    res = verify.run_behavior_tests(tmp_path)
    assert res["available"] is False and res["ok"] is True
    assert verify.test_regression(res, res) == []


def test_harnessmap_accepts_workflow_where_as_list_or_joined_string():
    from squeeze import harnessmap

    data = {
        "system_summary": "s",
        "functions": [{"id": "F1", "name": "n", "purpose": "p", "where": ["a.py:1-2"]}],
        "workflow": [
            {"step": 1, "when": "w", "what": "x", "where": ["a.py:1", "b.py:2-3"], "functions": ["F1"]},
            {"step": 2, "when": "w", "what": "y", "where": "a.py:1, b.py:2", "functions": ["F1"]},
        ],
        "relations": [{"from": "F1", "to": "F1", "kind": "calls", "note": ""}],
    }
    assert harnessmap.loc_list(["a.py:1", "b.py:2; c.py:3"]) == ["a.py:1", "b.py:2", "c.py:3"]
    assert harnessmap.loc_list("a.py:1，b.py:2") == ["a.py:1", "b.py:2"]
    assert harnessmap._validate_map(data, {"a.py", "b.py"}) == []
    bad = dict(data, workflow=[{"step": 1, "when": "w", "what": "x", "where": "nope.py:1", "functions": ["F1"]}])
    assert any("不存在" in e for e in harnessmap._validate_map(bad, {"a.py", "b.py"}))


# ------------------------------------------------------------------ v8: schema tolerance + failure isolation


class _FlakyClient:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0

    def ask(self, system, user, tag="", max_tokens=None):
        item = self.replies[min(self.calls, len(self.replies) - 1)]
        self.calls += 1
        if isinstance(item, Exception):
            raise item
        return item


def test_loc_and_bool_helpers():
    assert v3util.loc_list("a.py:1, b.py:2；c.py:3") == ["a.py:1", "b.py:2", "c.py:3"]
    assert v3util.first_loc(["a.py:1", "b.py:2"]) == "a.py:1"
    assert v3util.text_list("F1, F2") == ["F1", "F2"]
    assert v3util.truthy("false") is False and v3util.truthy("true") is True
    assert gates.normalize_target({"path": "a.py", "new": "false"})["new"] is False


def test_harnessmap_chunk_where_accepts_string():
    from squeeze import harnessmap

    data = {
        "chunk_summary": "s",
        "functions": [{"name": "n", "purpose": "p", "where": "a.py:1-2"}],
        "workflow": [{"when": "w", "what": "x", "where": ["a.py:1"], "functions": "F1"}],
        "relations": [],
    }
    assert harnessmap._validate_chunk(data) == []


def test_audit_accepts_list_where_and_verdict_aliases():
    sources = {"a.py": "def f():\n    return 1\n"}
    data = {
        "functions": [{
            "id": "f1", "name": "f", "contract": "c", "call_path": "a.py:1",
            "verdict": "在用", "replaced_by": "none",
            "code_blocks": [{"where": ["a.py:1-2"], "does": "d"}], "relations": "r",
        }],
        "useless": [],
        "low_value": [{
            "name": "g", "where": ["a.py:1-2", "a.py:1"], "contract": "c",
            "why_low_value": "w", "action": "改写", "evidence": "a.py:1",
        }],
    }
    assert audit._validate_chunk(data, {"F1"}, sources) == []
    assert audit._norm_id("f1", {"F1"}) == "F1"
    assert audit._norm_verdict("被取代") == "superseded"
    assert audit._covered_spans([{"where": "a.py:1-2"}]) == [("a.py", 1, 2)]


def test_impl_workflow_where_list_and_functions_string(tmp_path):
    sources = {"m.py": "def build_history():\n    return 'h'\n"}
    workflow = [{"step": 1, "when": "开始", "what": "构建历史", "where": "m.py:1", "functions": ["F1"]}]
    audit_data = {"functions": [{"id": "F1", "name": "建历史", "contract": "c", "where": ["m.py:1-2"], "status": "active"}]}
    data = {"workflow_inefficiencies": [{
        "kind": "重复", "where": ["m.py:1", "m.py:2"], "what": "w", "why": "y",
        "better": "b", "gain": "unknown", "functions": "F1, F2",
    }]}
    assert impl._validate_workflow(data, sources) == []
    reply = json.dumps(data, ensure_ascii=False)
    out = impl.workflow_review(_SeqClient([reply]), workflow, audit_data, [], [], sources, tmp_path)
    assert out[0]["where"] == "m.py:1" and out[0]["function_id"] == "F1,F2"


def test_impl_build_isolates_function_failure(tmp_path):
    sources = {"a.py": "def a():\n    return 1\n\n\ndef b():\n    return 2\n"}
    audit_data = {"functions": [
        {"id": "F1", "name": "a", "purpose": "p", "contract": "c", "call_path": "a.py:1", "where": ["a.py:1-2"], "status": "active"},
        {"id": "F2", "name": "b", "purpose": "p", "contract": "c", "call_path": "a.py:5", "where": ["a.py:5-6"], "status": "active"},
    ]}
    valid = json.dumps({
        "implementations": [{"function_id": "F2", "logic": "l", "contract_check": "ok", "impl_score": 8,
                             "score_basis": "a.py:5 直接返回常量", "llm_calls": []}],
        "inefficiencies": [],
    }, ensure_ascii=False)
    client = _FlakyClient([llm.LLMError("boom"), llm.LLMError("boom"), valid])
    out = impl.build(client, audit_data, sources, tmp_path, harness_map={"workflow": []})
    assert out["uncovered_functions"] == ["F1"]
    assert len(out["implementations"]) == 1 and out["implementations"][0]["function_id"] == "F2"
    assert out["function_scores"]["F2"]["impl_score"] == 8


def test_impl_validate_requires_score_severity_and_disposition():
    base_imp = {"function_id": "F1", "logic": "l", "contract_check": "ok", "llm_calls": []}
    base_ineff = {"kind": "costly", "where": "a.py:1", "what": "w", "why": "y", "better": "b"}
    def bad_score():
        data = {"implementations": [dict(base_imp)], "inefficiencies": []}
        return impl._validate(data)
    errs = bad_score()
    assert any("impl_score" in e for e in errs) and any("score_basis" in e for e in errs)
    imp = dict(base_imp, impl_score=11, score_basis="x")
    assert any("impl_score" in e for e in impl._validate({"implementations": [imp], "inefficiencies": []}))
    imp["impl_score"] = 7
    assert impl._validate({"implementations": [imp], "inefficiencies": [dict(base_ineff)]}) != []
    ineff = dict(base_ineff, severity="high")
    assert impl._validate({"implementations": [imp], "inefficiencies": [ineff]}) == []
    assert any("disposition" in e for e in impl._validate(
        {"implementations": [imp], "inefficiencies": []}, {"F1"}))
    imp2 = dict(imp, disposition="rewrite", disposition_basis="a.py:1 可复用")
    assert impl._validate({"implementations": [imp2], "inefficiencies": []}, {"F1"}) == []


def test_impl_build_s1_useless_card_gets_disposition(tmp_path):
    sources = {"a.py": "def old():\n    return 1\n"}
    audit_data = {
        "functions": [{
            "id": "F1", "name": "old", "purpose": "p", "contract": "c", "call_path": "none",
            "where": ["a.py:1-2"], "status": "unwired", "verdict": "unwired",
        }],
        "useless": [{
            "id": "U1", "name": "old", "where": "a.py:1-2", "contract": "c",
            "verdict": "unwired", "replaced_by": "none", "evidence": "a.py:1",
        }],
    }
    reply = json.dumps({
        "implementations": [{
            "function_id": "F1", "logic": "return 1", "contract_check": "无人调用",
            "impl_score": 5, "score_basis": "a.py:1 无调用但实现简单", "llm_calls": [],
            "disposition": "delete", "disposition_basis": "a.py:1 无引用",
        }],
        "inefficiencies": [],
    }, ensure_ascii=False)
    client = _SeqClient([reply])
    out = impl.build(client, audit_data, sources, tmp_path, harness_map={"workflow": []})
    assert "s1_verdict" in client.calls[0]["user"] and "unwired" in client.calls[0]["user"]
    assert out["function_scores"]["F1"]["disposition"] == "delete"
    assert out["function_scores"]["F1"]["impl_score"] == 5


def test_solve_gain_kind_requires_positive_estimate_except_none():
    v = solve._batch_validate({"I1": {"kind": "inefficiency"}})
    base = {
        "problem_id": "I1", "type": "rewrite",
        "targets": [{"path": "a.py", "symbol": "f", "start": 1, "end": 2}],
        "change": "c", "contract": "same", "why_it_works": "w", "generalization": "g",
    }
    def check(ge):
        return v({"solutions": [dict(base, gain_est=ge)], "design_flaws": []})
    ok = {"gain_kind": "resource", "k_save": 0, "t_save_frac": 0.0, "l_save_frac": 0.002}
    assert check(ok) == []
    assert any("正收益" in e for e in check({"gain_kind": "resource", "k_save": 0, "t_save_frac": 0, "l_save_frac": 0}))
    assert any("必须为 0" in e for e in check({"gain_kind": "none", "k_save": 2, "t_save_frac": 0, "l_save_frac": 0}))
    assert any("gain_kind" in e for e in check({"gain_kind": "vibes", "l_save_frac": 0.01}))
    assert any("折算" in e for e in check({"gain_kind": "resource", "k_save": 3, "t_save_frac": 0, "l_save_frac": 0}))
    assert check({"k_save": 0, "t_save_frac": 0, "l_save_frac": 0}) == []
    ng = solve._norm_gain({"gain_kind": "memory", "l_save_frac": 0.002})
    assert ng["gain_kind"] == "resource" and ng["l_save_frac"] == 0.002


def test_impl_skips_s2_finding_covered_by_s1_useless_item(tmp_path):
    sources = {"a.py": "def f():\n    x = 1\n    y = 2\n    return x + y\n\n\ndef g():\n    return 1\n"}
    audit_data = {
        "functions": [{
            "id": "F1", "name": "f", "purpose": "p", "contract": "c", "call_path": "a.py:1",
            "where": ["a.py:1-4"], "status": "active", "verdict": "active",
        }],
        "useless": [{
            "id": "U1", "name": "f", "where": "a.py:1-4", "contract": "c",
            "verdict": "unwired", "replaced_by": "none", "evidence": "a.py:1",
        }],
    }
    reply = json.dumps({
        "implementations": [{
            "function_id": "F1", "logic": "l", "contract_check": "c", "impl_score": 6,
            "score_basis": "a.py:1 简单函数", "llm_calls": [],
            "disposition": "delete", "disposition_basis": "a.py:1 无调用",
        }],
        "inefficiencies": [
            {"kind": "noop", "severity": "medium", "where": "a.py:2-3",
             "what": "重复赋值", "why": "结果未用", "better": "删除", "gain": "unknown"},
            {"kind": "costly", "severity": "medium", "where": "a.py:7-8",
             "what": "每次重算", "why": "可缓存", "better": "缓存", "gain": "unknown"},
        ],
    }, ensure_ascii=False)
    client = _SeqClient([reply])
    out = impl.build(client, audit_data, sources, tmp_path, harness_map={"workflow": []})
    assert [it["where"] for it in out["inefficiencies"]] == ["a.py:7-8"]
    assert out["inefficiencies"][0]["id"] == "I1"
    skipped = out["skipped_s1_overlap"]
    assert len(skipped) == 1 and skipped[0]["where"] == "a.py:2-3" and skipped[0]["covered_by"] == "U1"
    assert "a.py:2-3" in impl.markdown(out) and "U1" in impl.markdown(out)


def test_solve_card_disposition_does_not_force_solution_type():
    v = solve._batch_validate({"U1": {"kind": "useless_function", "card_disposition": "rewrite"}})
    sol = {
        "problem_id": "U1", "type": "delete",
        "targets": [{"path": "a.py", "symbol": "f", "start": 1, "end": 2}],
        "change": "c", "contract": "same", "why_it_works": "w", "generalization": "g",
    }
    assert v({"solutions": [sol], "design_flaws": []}) == []
    assert v({"solutions": [dict(sol, type="rewrite")], "design_flaws": []}) == []
    v2 = solve._batch_validate({"U2": {"kind": "useless_function"}})
    assert any("不能使用" in e or "只能使用" in e for e in v2({"solutions": [dict(sol, problem_id="U2", type="tool_or_flow")], "design_flaws": []}))


def test_problem_carries_impl_score_and_card_disposition():
    audit_data = {
        "functions": [{"id": "F1", "name": "old", "where": ["a.py:1-2"], "code_blocks": []}],
        "useless": [{"id": "U1", "name": "old", "where": "a.py:1-2", "verdict": "unwired", "contract": "c"}],
        "low_value": [],
    }
    findings = {
        "function_scores": {"F1": {"impl_score": 3, "score_basis": "b", "disposition": "rewrite"}},
        "inefficiencies": [{"id": "I1", "function_id": "F1", "where": "a.py:1", "kind": "costly", "severity": "high"}],
    }
    probs = solve._problems(audit_data, findings)
    u = next(p for p in probs if p["problem_id"] == "U1")
    i = next(p for p in probs if p["problem_id"] == "I1")
    assert u["impl_score"] == 3 and u["card_disposition"] == "rewrite" and "disposition" not in u
    assert i["impl_score"] == 3 and i["severity"] == "high"


def test_solve_residual_problems_use_high_compression_addon(tmp_path):
    sources = {"a.py": "def f():\n    return 1\n", "b.py": "def g():\n    return 2\n"}
    residuals = [
        {"problem_id": "R1", "block_id": "B02", "name": "block b", "layer": "L3",
         "where": "b.py:1-2", "locs": ["b.py:1-2"], "k_lines_nb": 2, "visible_tokens_est": 5},
    ]
    probs = solve._problems({"functions": [], "useless": [], "low_value": []}, {}, residuals)
    r = next(p for p in probs if p["problem_id"] == "R1")
    assert r["kind"] == "residual" and r["locs"] == ["b.py:1-2"] and r["where"] == "b.py:1-2"
    v = solve._batch_validate({"R1": {"kind": "residual"}})
    base = {"problem_id": "R1", "type": "rewrite",
            "targets": [{"path": "b.py", "symbol": "g", "start": 1, "end": 2}],
            "change": "c", "contract": "same", "why_it_works": "w", "generalization": "g"}
    assert v({"solutions": [base], "design_flaws": []}) == []
    assert v({"solutions": [dict(base, type="delete")], "design_flaws": []}) == []
    valid = json.dumps({"solutions": [base], "design_flaws": []}, ensure_ascii=False)
    client = _SeqClient([valid])
    out = solve.build(client, {"functions": [], "useless": [], "low_value": []}, {}, sources,
                      tmp_path, residuals=residuals)
    assert [s["problem_id"] for s in out["solutions"]] == ["R1"]


def test_solve_accepts_type_alias():
    v = solve._batch_validate({"U1": "useless_function"})
    sol = {
        "problem_id": "U1", "type": "删除",
        "targets": [{"path": "a.py", "symbol": "f", "start": 1, "end": 2}],
        "change": "c", "contract": "c", "why_it_works": "w", "generalization": "g",
    }
    assert v({"solutions": [sol], "design_flaws": []}) == []
    assert solve._normalize_solution(sol)["type"] == "delete"


def test_solve_batch_failure_records_auto_flaw_and_continues(tmp_path):
    sources = {"a.py": "def f():\n    return 1\n"}
    findings = {"inefficiencies": [
        {"id": "I1", "function_id": "F1", "where": "a.py:1", "what": "w1", "why": "y", "better": "b", "gain": "unknown"},
        {"id": "I2", "function_id": "F1", "where": "a.py:1", "what": "w2", "why": "y", "better": "b", "gain": "unknown"},
    ]}
    audit_data = {"functions": [], "useless": [], "low_value": []}
    valid = json.dumps({
        "solutions": [{
            "problem_id": "I2", "type": "rewrite",
            "targets": [{"path": "a.py", "symbol": "f", "start": 1, "end": 2}],
            "change": "c", "contract": "c", "why_it_works": "w", "generalization": "g",
        }],
        "design_flaws": [],
    }, ensure_ascii=False)
    client = _FlakyClient([llm.LLMError("net"), llm.LLMError("net"), valid])
    out = solve.build(client, audit_data, findings, sources, tmp_path, batch_size=1)
    assert [s["problem_id"] for s in out["solutions"]] == ["I2"]
    assert len(out["design_flaws"]) == 1 and out["design_flaws"][0]["problem_id"] == "I1"
    assert out["design_flaws"][0]["auto"] is True and out["design_flaws"][0]["suggestion"] == ""


def test_review_accepts_chinese_verdict(tmp_path):
    assert review._validate({"verdict": "拒绝", "reason": "x"}) == []
    assert review._validate({"verdict": "不予通过", "reason": "x"}) == []
    assert review._norm_verdict("不通过") == "reject"
    assert review._norm_verdict("允许") == "allow"
    client = _SeqClient([json.dumps({"verdict": "拒绝", "reason": "r"}, ensure_ascii=False)])
    out = review.review_change(client, {"problem_id": "I1"}, "diff", tmp_path, "1")
    assert out["verdict"] == "reject"


def test_ask_valid_guards_validator_exception(tmp_path):
    class _Fixed:
        def __init__(self):
            self.calls = 0

        def ask(self, *args, **kwargs):
            self.calls += 1
            return "{}"

    client = _Fixed()
    with pytest.raises(v3util.StageError):
        v3util.ask_valid(client, "s", "u", "t", tmp_path, "s0", validate=lambda d: 1 / 0, max_tokens=100)
    assert client.calls == 3


def test_parse_json_handles_braces_in_prose():
    text = '说明 {不是 JSON} 然后\n```json\n{"a": {"b": 1}}\n```\n结束}'
    assert llm.Client.parse_json(text) == {"a": {"b": 1}}
