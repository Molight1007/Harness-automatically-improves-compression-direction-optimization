from __future__ import annotations

import pytest

from evo.contracts.types import KVector
from evo.domain.archive import ArchiveError, admit, make_entry, pareto_front


def _entry(candidate_id: str, parent_id: str | None, scores: dict[str, float], lines: int):
    return make_entry(
        candidate_id,
        parent_id,
        scores,
        cost=1.0,
        k=KVector(k_lines_nb=lines),
        round=0,
    )


def test_archive_blocks_k_growth():
    parent = _entry("p", None, {"t1": 1.0}, 10)
    child = _entry("c", "p", {"t1": 1.0}, 12)

    assert admit(child, parent, max_k_growth=0).status == "k_blocked"


def test_archive_allows_equal_k():
    parent = _entry("p", None, {"t1": 1.0}, 10)
    child = _entry("c", "p", {"t1": 1.0}, 10)

    assert admit(child, parent, max_k_growth=0).status == "frontier"


def test_pareto_front_keeps_tradeoffs():
    first = _entry("a", None, {"t1": 1.0, "t2": 0.0}, 10)
    second = _entry("b", None, {"t1": 0.0, "t2": 1.0}, 10)
    dominated = _entry("c", None, {"t1": 0.0, "t2": 0.0}, 10)

    front = pareto_front((first, second, dominated))

    assert {entry.candidate_id for entry in front} == {"a", "b"}


def test_make_entry_rejects_empty_scores():
    with pytest.raises(ArchiveError, match="scores"):
        _entry("a", None, {}, 10)
