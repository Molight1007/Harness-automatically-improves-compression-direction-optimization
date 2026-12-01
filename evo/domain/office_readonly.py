from __future__ import annotations

import html
import re
import zipfile
from pathlib import Path

_TEXT = re.compile(r"<(?:w:t|a:t)[^>]*>(.*?)</(?:w:t|a:t)>", re.DOTALL)
_PLACEHOLDER = re.compile(r"\{\{[^{}]+\}\}")


class OfficeError(ValueError):
    """Office document cannot be inspected as read-only OOXML."""


def inspect_office(path: str | Path) -> dict[str, object]:
    """Read DOCX/PPTX text and placeholders without writing or rendering."""
    target = Path(path)
    suffix = target.suffix.lower()
    if suffix not in (".docx", ".pptx"):
        raise OfficeError(f"only .docx/.pptx are supported: {target}")
    try:
        archive = zipfile.ZipFile(target)
    except FileNotFoundError as exc:
        raise OfficeError(f"missing office file: {target}") from exc
    except (OSError, zipfile.BadZipFile) as exc:
        raise OfficeError(f"cannot read office file: {target}: {exc}") from exc
    with archive:
        names = [
            name
            for name in archive.namelist()
            if (suffix == ".docx" and name == "word/document.xml")
            or (suffix == ".pptx" and name.startswith("ppt/slides/slide") and name.endswith(".xml"))
        ]
        texts: list[str] = []
        for name in names:
            try:
                xml = archive.read(name).decode("utf-8", errors="replace")
            except KeyError:
                continue
            texts.extend(html.unescape(match) for match in _TEXT.findall(xml))
    text = "\n".join(texts)
    return {
        "kind": suffix.lstrip("."),
        "parts": len(names),
        "text_chars": len(text),
        "placeholders": sorted(set(_PLACEHOLDER.findall(text))),
        "ok": bool(names),
    }
