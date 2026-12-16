"""Net-code measurement (the only accepted unit of "smaller").

Ported from evo/domain/kmetrics.py so the package stays dependency-free on the
server (radon is not installed there). Only the three metrics compression needs
are kept; `k_lines_nb` is the sole headline number.
"""

from __future__ import annotations

import ast
import io
import tokenize

_SKIP_TOKENS = {
    tokenize.ENCODING,
    tokenize.NL,
    tokenize.NEWLINE,
    tokenize.INDENT,
    tokenize.DEDENT,
    tokenize.ENDMARKER,
    tokenize.COMMENT,
}


class MeasureError(ValueError):
    """Source cannot be measured as Python."""


def _standalone_string_spans(tree: ast.AST) -> list[tuple[int, int]]:
    spans = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            spans.append((node.lineno, node.end_lineno or node.lineno))
    return spans


def count_lines_nb(source: str) -> int:
    """Lines that carry executable tokens, excluding blanks, comments and docstrings."""
    try:
        tree = ast.parse(source)
        tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
    except (SyntaxError, ValueError, tokenize.TokenError, IndentationError) as exc:
        raise MeasureError(f"cannot measure: {exc}") from exc

    string_spans = _standalone_string_spans(tree)
    counted: set[int] = set()
    for tok in tokens:
        if tok.type in _SKIP_TOKENS:
            continue
        if tok.type == tokenize.STRING and any(
            start <= tok.start[0] and tok.end[0] <= end for start, end in string_spans
        ):
            continue
        counted.update(range(tok.start[0], tok.end[0] + 1))
    return len(counted)


def count_lines(source: str) -> int:
    """Physical lines; reported for context only, never as the result."""
    return len(source.splitlines())


def measure(sources: dict[str, str]) -> dict[str, int]:
    """Aggregate over a file set. Unparsable files fall back to physical lines."""
    nb = phys = chars = 0
    for text in sources.values():
        phys += count_lines(text)
        chars += len(text)
        try:
            nb += count_lines_nb(text)
        except MeasureError:
            nb += count_lines(text)
    return {"k_lines_nb": nb, "k_lines": phys, "k_chars": chars}
