from __future__ import annotations

import pytest

from evo.domain.module_ab import ModuleABError, rank_modules


def test_module_ab_marks_non_inferior_modules():
    results = rank_modules(0.5, {"prompt": 0.5, "tools": 0.45}, delta=0.05)

    by_name = {row.module: row for row in results}
    assert by_name["prompt"].non_inferior is True
    assert by_name["tools"].non_inferior is True
    assert by_name["tools"].rollback is False


def test_module_ab_marks_regression_for_rollback():
    results = rank_modules(0.5, {"memory": 0.3}, delta=0.05)

    assert results[0].non_inferior is False
    assert results[0].rollback is True


def test_module_ab_rejects_empty_modules():
    with pytest.raises(ModuleABError, match="modules"):
        rank_modules(0.5, {}, delta=0.05)
