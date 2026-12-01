from __future__ import annotations

import pytest

from evo.contracts.types import TextK
from evo.domain.gate import TextKGateInput, check_text_k


def test_check_text_k_allows_reduction():
    result = check_text_k(TextK(chars=100, bytes=100, lines=10, tokens=20), TextK(chars=90, bytes=90, lines=9, tokens=18))

    assert result.status == "pass"


def test_check_text_k_rejects_growth():
    result = check_text_k(TextK(chars=100, bytes=100), TextK(chars=101, bytes=100))

    assert result.status == "fail"
    assert "chars" in " ".join(result.reasons)


def test_text_k_gate_input_rejects_non_textk():
    with pytest.raises(Exception):
        TextKGateInput(before="x", after=TextK())
