"""Offline tests for the prompt-layer gate (run on server only; no local test execution)."""

from __future__ import annotations

from squeeze import promptrules


OLD_PROMPT = (
    "I have uploaded a Python code repository. Help solve the following problem.\n"
    "<problem_description>\n{self.problem_statement}\n</problem_description>\n"
    "<test_description>\n{self.test_description}\n</test_description>\n"
    "Your task is to make changes to the files. You must not skip the tests.\n"
)


def _wrap(body: str) -> str:
    return "class A:\n    def run(self):\n        instruction = " + repr(body) + "\n        return instruction\n"


def test_prompt_rewrite_keeping_contract_passes():
    before = {"coding_agent.py": _wrap(OLD_PROMPT)}
    after_body = OLD_PROMPT.replace("I have uploaded a Python code repository. ", "")
    after = {"coding_agent.py": _wrap(after_body)}
    assert promptrules.check_prompt_changes(before, after) == []


def test_prompt_rewrite_dropping_contract_tag_rejected():
    before = {"coding_agent.py": _wrap(OLD_PROMPT)}
    after_body = OLD_PROMPT.replace("<test_description>\n{self.test_description}\n</test_description>\n", "")
    after = {"coding_agent.py": _wrap(after_body)}
    issues = promptrules.check_prompt_changes(before, after)
    assert issues and "contract" not in issues[0] and "test_description" in issues[0]


def test_prompt_rewrite_dropping_safety_line_rejected():
    before = {"coding_agent.py": _wrap(OLD_PROMPT)}
    after_body = OLD_PROMPT.replace(" You must not skip the tests.\n", "")
    after = {"coding_agent.py": _wrap(after_body)}
    issues = promptrules.check_prompt_changes(before, after)
    assert any("约束" in x for x in issues)


def test_whole_prompt_file_deleted_is_not_a_prompt_gate_error():
    before = {"prompts/old_prompt.py": "def old_prompt():\n    return " + repr(OLD_PROMPT) + "\n"}
    after: dict[str, str] = {}
    assert promptrules.check_prompt_changes(before, after) == []
