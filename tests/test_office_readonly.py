from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from evo.domain.office_readonly import OfficeError, inspect_office


def _docx(path: Path, text: str) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            "word/document.xml",
            f"<w:document><w:body><w:p><w:r><w:t>{text}</w:t></w:r></w:p></w:body></w:document>",
        )


def test_inspect_docx_extracts_text_and_placeholders(tmp_path: Path):
    path = tmp_path / "draft.docx"
    _docx(path, "Hello {{name}}")

    payload = inspect_office(path)

    assert payload["kind"] == "docx"
    assert payload["text_chars"] > 0
    assert "{{name}}" in payload["placeholders"]


def test_inspect_rejects_unknown_extension(tmp_path: Path):
    path = tmp_path / "notes.txt"
    path.write_text("hello", encoding="utf-8")

    with pytest.raises(OfficeError, match="docx|pptx"):
        inspect_office(path)


def test_inspect_rejects_missing_file(tmp_path: Path):
    with pytest.raises(OfficeError, match="missing|read"):
        inspect_office(tmp_path / "missing.docx")
