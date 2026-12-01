from __future__ import annotations

from pathlib import Path

import pytest

from evo.domain.textk import TextKError, measure_text, measure_text_paths


def test_measure_text_counts_text_fields():
    value = measure_text("hello world\nsecond line\n")

    assert value.chars == 24
    assert value.lines == 2
    assert value.tokens == 4
    assert value.bytes > 0
    assert value.gzip > 0


def test_measure_text_empty_is_zero():
    value = measure_text("")

    assert value.chars == 0
    assert value.lines == 0
    assert value.tokens == 0
    assert value.gzip == 0


def test_measure_text_paths_totals_and_per_file(tmp_path: Path):
    (tmp_path / "prompt.txt").write_text("one two three\n", encoding="utf-8")
    (tmp_path / "skill.md").write_text("four five\n", encoding="utf-8")

    payload = measure_text_paths(tmp_path, ["prompt.txt", "skill.md"])

    assert payload["totals"].tokens == 5
    assert payload["files"]["prompt.txt"].tokens == 3
    assert payload["files"]["skill.md"].tokens == 2


def test_measure_text_paths_rejects_escape(tmp_path: Path):
    with pytest.raises(TextKError, match="escapes|relative"):
        measure_text_paths(tmp_path, ["../outside.txt"])


def test_measure_text_paths_rejects_missing(tmp_path: Path):
    with pytest.raises(TextKError, match="missing|read"):
        measure_text_paths(tmp_path, ["missing.txt"])
