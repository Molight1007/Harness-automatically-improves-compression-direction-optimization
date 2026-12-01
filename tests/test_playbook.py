from __future__ import annotations

import pytest

from evo.domain.playbook import PlaybookError, add_entry, adjust, expire


def test_playbook_adds_and_expires_entries():
    entries = add_entry((), "p1", "check stdout first", ("run-1",), round=0, ttl=2)
    assert entries[0].status == "active"

    expired = expire(entries, round=3)

    assert expired[0].status == "expired"


def test_playbook_adjusts_helpful_harmful_without_changing_text():
    entries = add_entry((), "p1", "check stdout first", ("run-1",), round=0, ttl=5)

    adjusted = adjust(entries, "p1", helpful=2, harmful=1)

    assert adjusted[0].helpful == 2
    assert adjusted[0].harmful == 1
    assert adjusted[0].text == "check stdout first"


def test_playbook_rejects_duplicate_ids():
    entries = add_entry((), "p1", "a", ("run-1",), round=0, ttl=5)

    with pytest.raises(PlaybookError, match="duplicate"):
        add_entry(entries, "p1", "b", ("run-2",), round=1, ttl=5)


def test_playbook_rejects_empty_evidence():
    with pytest.raises(PlaybookError, match="evidence"):
        add_entry((), "p1", "a", (), round=0, ttl=5)
