"""Overall review: long diffs are reviewed in full segments; failure is never allow."""

from __future__ import annotations

import json

from squeeze import llm, review


class _FakeClient:
    def __init__(self, replies: list[str], fail: bool = False):
        self.replies = list(replies)
        self.fail = fail
        self.calls: list[dict] = []

    def ask(self, system, user, tag="", max_tokens=None):
        self.calls.append({"system": system, "user": user, "tag": tag})
        if self.fail:
            raise llm.LLMError("boom")
        return self.replies[min(len(self.calls) - 1, len(self.replies) - 1)]


def _diff(n_files: int = 2, body_lines: int = 40) -> str:
    out = []
    for i in range(n_files):
        out.append(f"diff --git a/m{i}.py b/m{i}.py\n--- a/m{i}.py\n+++ b/m{i}.py\n")
        out.append("@@ -1,2 +1,2 @@\n")
        out.append("".join(f"+x{i}_{j} = {j}\n" for j in range(body_lines)))
    return "".join(out)


def _allow(reason: str = "ok") -> str:
    return json.dumps({"verdict": "allow", "reason": reason, "suggested_fix": "none"}, ensure_ascii=False)


def _reject(reason: str = "坏") -> str:
    return json.dumps({"verdict": "reject", "reason": reason, "suggested_fix": "改回"}, ensure_ascii=False)


def test_long_diff_is_split_and_all_segments_reviewed(tmp_path):
    diff = _diff()
    assert len(diff) > 1000
    client = _FakeClient([_allow(), _allow(), _allow()])
    out = review.review_overall(client, [{"problem_id": "I1", "type": "rewrite", "change": "c"}],
                                diff, tmp_path, limit=1000)
    assert out["verdict"] == "allow" and out["segments"] >= 2
    assert len(client.calls) == out["segments"]
    assert all("段" in c["user"] for c in client.calls)
    assert "当前是第 1/" in client.calls[0]["user"]
    assert "前序各段改动摘要" not in client.calls[0]["user"]
    assert "前序各段改动摘要" in client.calls[1]["user"] and "m0.py" in client.calls[1]["user"]


def test_reject_in_one_segment_stops_and_reverts_decision(tmp_path):
    diff = _diff()
    client = _FakeClient([_allow(), _reject("两段互相抵消"), _allow()])
    out = review.review_overall(client, [{"problem_id": "I1", "type": "rewrite", "change": "c"}],
                                diff, tmp_path, limit=1000)
    assert out["verdict"] == "reject" and "互相抵消" in out["reason"]
    assert len(client.calls) == 2


def test_failed_overall_review_is_no_verdict_not_allow(tmp_path):
    client = _FakeClient([], fail=True)
    out = review.review_overall(client, [{"problem_id": "I1", "type": "rewrite", "change": "c"}],
                                _diff(n_files=1, body_lines=3), tmp_path)
    assert out["verdict"] == "no_verdict" and out["skipped"] is False
    client2 = _FakeClient([], fail=True)
    long_out = review.review_overall(client2, [{"problem_id": "I1", "type": "rewrite", "change": "c"}],
                                     _diff(), tmp_path, limit=1000)
    assert long_out["verdict"] == "no_verdict" and long_out["done"] == 0


def test_short_diff_single_call(tmp_path):
    diff = _diff(n_files=1, body_lines=2)
    client = _FakeClient([_allow()])
    out = review.review_overall(client, [{"problem_id": "I1", "type": "rewrite", "change": "c"}],
                                diff, tmp_path)
    assert out["verdict"] == "allow" and out["segments"] == 1 and len(client.calls) == 1
