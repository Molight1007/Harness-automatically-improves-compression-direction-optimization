"""Offline tests for the v3 element inventory (run on server only; no local test execution)."""

from __future__ import annotations

from squeeze import elements


def test_atoms_classify_functions_prompt_tool_and_protected():
    big = "Review the change carefully. " * 40
    sources = {
        "coding_agent.py": "def main():\n    return 1\n\n\ndef loop_step():\n    x = 1\n    return x\n",
        "prompts/system_prompt.py": f"PROMPT = {big!r}\n",
        "tools/bash.py": (
            "def tool_info():\n"
            "    return {'name': 'bash', 'description': 'run', 'input_schema': {}}\n\n"
            "def tool_function(cmd):\n"
            "    return cmd\n"
        ),
        "misc.py": "def helper_fn():\n    return 1\n",
    }
    data = elements.build_elements(sources)
    atoms = data["atoms"]
    by_sym = {(a["path"], a["symbol"]): a for a in atoms}

    main = by_sym[("coding_agent.py", "main")]
    assert main["kind"] == "function" and main["protected"] is True
    assert by_sym[("coding_agent.py", "loop_step")]["protected"] is False

    prompt = by_sym[("prompts/system_prompt.py", "system_prompt")]
    assert prompt["kind"] == "prompt" and prompt["layer_hint"] == "L2"
    assert prompt["visible_tokens_est"] > 0

    tool = by_sym[("tools/bash.py", "bash")]
    assert tool["kind"] == "tool" and tool["layer_hint"] == "L3"
    assert tool["visible_tokens_est"] > 0

    assert by_sym[("misc.py", "helper_fn")]["layer_hint"] == "L6"
    assert data["summary"]["atom_count"] == len(atoms)
    assert all(a["id"].startswith("a") for a in atoms)
    assert data["hard_groups"] == []


def test_assigned_prompt_and_consumer_form_hard_group():
    big = "You must keep the output format exact. " * 30
    src = f'BIG_PROMPT = {big!r}\n\n\ndef build_prompt():\n    return BIG_PROMPT\n'
    data = elements.build_elements({"a.py": src})
    by_kind = {a["kind"]: a for a in data["atoms"]}
    assert "prompt" in by_kind and by_kind["prompt"]["symbol"] == "BIG_PROMPT"
    func = next(a for a in data["atoms"] if a["kind"] == "function" and a["symbol"] == "build_prompt")
    group = next(g for g in data["hard_groups"] if by_kind["prompt"]["id"] in g)
    assert func["id"] in group


def test_mutual_reference_builds_hard_group():
    src = "def alpha_fn():\n    return beta_fn()\n\n\ndef beta_fn():\n    return alpha_fn()\n"
    data = elements.build_elements({"m.py": src})
    ids = {a["symbol"]: a["id"] for a in data["atoms"]}
    assert len(data["hard_groups"]) == 1
    assert set(data["hard_groups"][0]) == {ids["alpha_fn"], ids["beta_fn"]}


def test_prompt_text_inside_function_counts_as_visible():
    prompt = "Solve the task in the repository and keep the output format exact. " * 3
    src = f"def build():\n    msg = {prompt!r}\n    return msg\n"
    data = elements.build_elements({"a.py": src})
    fn = next(a for a in data["atoms"] if a["kind"] == "function" and a["symbol"] == "build")
    assert fn["visible_tokens_est"] > 0
