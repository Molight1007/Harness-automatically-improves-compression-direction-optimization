import json
from pathlib import Path

from squeeze import harnessmap


class _SeqClient:
    """Fake LLM: returns queued replies in call order; records tags and caps."""

    def __init__(self, replies: list[str]):
        self.replies = list(replies)
        self.calls: list[dict] = []

    def ask(self, system, user, tag="", max_tokens=None):
        self.calls.append({"system": system, "user": user, "tag": tag, "max_tokens": max_tokens})
        return self.replies[min(len(self.calls) - 1, len(self.replies) - 1)]


def _index() -> dict:
    return {
        "files": {"a.py": {"lines": 2, "k_lines_nb": 2, "symbols": [{"name": "f", "start": 1}], "imports": []}},
        "orphan_files": [],
        "tests": [],
    }


def _chunk() -> list[dict]:
    return [{"id": "c1", "files": ["a.py"], "parts": [{"path": "a.py", "start": 1, "end": 2}],
             "chars": 20, "neighbors": []}]


def test_s0_split_merge_uses_two_calls(tmp_path):
    chunk_reply = json.dumps({
        "chunk_summary": "s", "functions": [{"name": "f", "purpose": "p", "where": ["a.py:1-2"]}],
        "workflow": [{"when": "w", "what": "x", "where": "a.py:1", "functions": ["f"]}], "relations": [],
    }, ensure_ascii=False)
    funcs_reply = json.dumps({
        "system_summary": "sys", "functions": [{"id": "F1", "name": "f", "purpose": "p", "where": ["a.py:1-2"]}],
    }, ensure_ascii=False)
    flow_reply = json.dumps({
        "workflow": [{"step": 1, "when": "w", "what": "x", "where": "a.py:1", "functions": ["F1"]}],
        "relations": [{"from": "F1", "to": "F1", "kind": "calls", "note": "n"}],
    }, ensure_ascii=False)
    client = _SeqClient([chunk_reply, funcs_reply, flow_reply])
    data = harnessmap.build(client, {"a.py": "def f():\n    return 1\n"}, _index(), _chunk(), tmp_path)
    tags = [c["tag"] for c in client.calls]
    assert tags == ["s0:chunk-c1", "s0:merge", "s0:merge-flow"]
    assert client.calls[1]["max_tokens"] == 16000 and client.calls[2]["max_tokens"] == 16000
    assert data["functions"][0]["id"] == "F1"
    assert data["workflow"][0]["functions"] == ["F1"]
    assert data["relations"][0]["kind"] == "calls"
    assert data["uncovered_files"] == []


def test_flow_validator_requires_full_file_coverage():
    errs = harnessmap._validate_flow(
        {"workflow": [{"when": "w", "what": "x", "where": "a.py:1"}], "relations": []},
        {"F1"}, {"a.py", "b.py"}, {"a.py"},
    )
    assert any("b.py" in e for e in errs)


def test_flow_validator_rejects_unknown_function_id():
    errs = harnessmap._validate_flow(
        {"workflow": [{"when": "w", "what": "x", "where": "a.py:1", "functions": ["F9"]}],
         "relations": [{"from": "F1", "to": "F2", "kind": "calls"}]},
        {"F1"}, {"a.py"}, {"a.py"},
    )
    assert any("F9" in e for e in errs)
    assert any("from/to" in e for e in errs)
