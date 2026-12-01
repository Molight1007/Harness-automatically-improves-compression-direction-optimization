from __future__ import annotations

from dataclasses import replace
from typing import Sequence

from evo.contracts.v4 import PlaybookEntry


class PlaybookError(ValueError):
    """Playbook entry or operation is malformed."""


def _entry_id(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise PlaybookError("entry_id must be a non-empty string")
    return value


def add_entry(
    entries: Sequence[PlaybookEntry],
    entry_id: str,
    text: str,
    evidence: Sequence[str],
    *,
    round: int,
    ttl: int,
) -> tuple[PlaybookEntry, ...]:
    """Append one itemized lesson; never rewrite the whole playbook."""
    identifier = _entry_id(entry_id)
    if any(entry.entry_id == identifier for entry in entries):
        raise PlaybookError(f"duplicate entry_id: {identifier!r}")
    if not isinstance(text, str) or not text.strip():
        raise PlaybookError("text must be a non-empty string")
    refs = tuple(evidence)
    if not refs or any(not isinstance(ref, str) or not ref for ref in refs):
        raise PlaybookError("evidence must contain non-empty run ids")
    if isinstance(round, bool) or not isinstance(round, int) or round < 0:
        raise PlaybookError("round must be a non-negative integer")
    if isinstance(ttl, bool) or not isinstance(ttl, int) or ttl <= 0:
        raise PlaybookError("ttl must be a positive integer")
    return tuple(entries) + (
        PlaybookEntry(
            entry_id=identifier,
            text=text,
            evidence=refs,
            helpful=0,
            harmful=0,
            introduced_round=round,
            ttl=ttl,
        ),
    )


def expire(entries: Sequence[PlaybookEntry], *, round: int) -> tuple[PlaybookEntry, ...]:
    if isinstance(round, bool) or not isinstance(round, int) or round < 0:
        raise PlaybookError("round must be a non-negative integer")
    return tuple(
        replace(entry, status="expired")
        if entry.status == "active" and round - entry.introduced_round > entry.ttl
        else entry
        for entry in entries
    )


def adjust(
    entries: Sequence[PlaybookEntry],
    entry_id: str,
    *,
    helpful: int,
    harmful: int,
) -> tuple[PlaybookEntry, ...]:
    identifier = _entry_id(entry_id)
    for value in (helpful, harmful):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise PlaybookError("helpful/harmful must be non-negative integers")
    found = False
    updated: list[PlaybookEntry] = []
    for entry in entries:
        if entry.entry_id != identifier:
            updated.append(entry)
            continue
        found = True
        updated.append(
            replace(
                entry,
                helpful=entry.helpful + helpful,
                harmful=entry.harmful + harmful,
            )
        )
    if not found:
        raise PlaybookError(f"unknown entry_id: {identifier!r}")
    return tuple(updated)
