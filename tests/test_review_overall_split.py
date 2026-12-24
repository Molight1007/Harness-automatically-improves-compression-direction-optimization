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


def _file_chunk(path: str, removed: tuple[str, ...] = (), added: tuple[str, ...] = (), pad: int = 25) -> str:
    tag = path.replace("/", "_").replace(".", "_")
    body = "".join(f"-{line}\n" for line in removed)
    body += "".join(f"+{line}\n" for line in added)
    body += "".join(f"+pad_{tag}_{i} = {i}\n" for i in range(pad))
    head = f"diff --git a/{path} b/{path}\n--- a/{path}\n+++ b/{path}\n@@ -1,{len(removed) + 1} +1,{len(added) + 1} @@\n"
    return head + body


def _related_diff() -> tuple[str, str, str]:
    a = _file_chunk("alpha.py", removed=("def compute_total(xs):", "    return sum(xs)"))
    b = _file_chunk("beta.py", added=("    beta_value = 42",))
    c = _file_chunk("gamma.py", added=("    return compute_total(items)",))
    return a, b, c


def test_related_pieces_are_grouped_into_one_call(tmp_path):
    a, b, c = _related_diff()
    diff = a + b + c
    limit = max(1000, len(a) + len(c) + 20)
    assert len(diff) > limit
    client = _FakeClient([_allow(), _allow(), _allow()])
    out = review.review_overall(client, [{"problem_id": "I1", "type": "rewrite", "change": "c"}],
                                diff, tmp_path, limit=limit)
    assert out["verdict"] == "allow" and out["segments"] == 2
    assert len(client.calls) == 2
    first, second = client.calls
    # alpha.py + gamma.py interact through compute_total and share one call; beta.py is separate
    assert "alpha.py" in first["user"] and "gamma.py" in first["user"] and "beta.py" not in first["user"]
    assert "beta.py" in second["user"]
    # beta does not interact with alpha/gamma: no raw prior diff, only the name summary
    assert "前序相关改动" not in second["user"] and "-def compute_total(xs):" not in second["user"]
    assert "前序各段改动摘要" in second["user"] and "alpha.py" in second["user"]


def test_related_group_over_limit_passes_prior_raw_diff(tmp_path):
    a, b, c = _related_diff()
    diff = a + b + c
    client = _FakeClient([_allow(), _allow(), _allow(), _allow()])
    out = review.review_overall(client, [{"problem_id": "I1", "type": "rewrite", "change": "c"}],
                                diff, tmp_path, limit=1000)
    assert out["verdict"] == "allow" and out["segments"] == 3
    calls = client.calls
    # segment 1 = alpha, segment 2 = gamma (related: gets alpha's raw diff), segment 3 = beta
    assert "alpha.py" in calls[0]["user"] and "前序相关改动" not in calls[0]["user"]
    assert "gamma.py" in calls[1]["user"] and "前序相关改动 1/1" in calls[1]["user"]
    assert "-def compute_total(xs):" in calls[1]["user"]
    assert "前序相关改动" not in calls[2]["user"] and "beta.py" in calls[2]["user"]


def test_related_prior_text_is_truncated_explicitly(tmp_path):
    a, b, c = _related_diff()
    diff = a + b + c
    client = _FakeClient([_allow(), _allow(), _allow()])
    out = review.review_overall(client, [{"problem_id": "I1", "type": "rewrite", "change": "c"}],
                                diff, tmp_path, limit=1000, related_budget=60)
    assert out["verdict"] == "allow"
    rel = client.calls[1]["user"]
    assert "前序相关改动 1/1" in rel and "已截断" in rel
    assert "-def compute_total(xs):" not in rel  # cut before the important line; explicit marker instead


def test_oversized_single_file_hunks_keep_file_identity(tmp_path):
    head = "diff --git a/big.py b/big.py\n--- a/big.py\n+++ b/big.py\n"
    h1 = "@@ -1,3 +1,3 @@\n" + "-def compute_total(xs):\n" + "+def compute_sum(xs):\n"
    h1 += "".join(f"+big_first_{i} = {i}\n" for i in range(45))
    h2 = "@@ -80,3 +80,3 @@\n" + "-    return compute_total(items)\n" + "+    return compute_sum(items)\n"
    h2 += "".join(f"+big_second_{i} = {i}\n" for i in range(45))
    diff = head + h1 + h2
    assert len(h1) < 1000 and len(h2) < 1000 and len(diff) > 1000
    client = _FakeClient([_allow(), _allow(), _allow()])
    out = review.review_overall(client, [{"problem_id": "I1", "type": "rewrite", "change": "c"}],
                                diff, tmp_path, limit=1000)
    assert out["verdict"] == "allow" and out["segments"] >= 2
    # both hunks belong to big.py: the later hunk must see the earlier hunk's raw diff
    later = [c for c in client.calls if "big_second_0" in c["user"]]
    assert later and "前序相关改动" in later[0]["user"]
    assert "-def compute_total(xs):" in later[0]["user"] or "big_first_0" in later[0]["user"]
