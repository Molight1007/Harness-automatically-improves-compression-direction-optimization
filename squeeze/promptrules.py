"""Layer-specific gate for prompt text changes: contract tokens and safety lines must survive.

Only literals of an atom that still exists (same symbol) are compared; deleting a whole prompt
atom is judged by the existing gates (references, review, behavior). Draft: docs/提示词压缩与块间相关定理_草案_20261222.md §2.
"""

from __future__ import annotations

import ast
import re

from squeeze import elements

_TAG = re.compile(r"<[^<>\n]{1,40}>")
_FMT = re.compile(r"\{[A-Za-z_][\w.]*\}")
_CAPS = re.compile(r"\b[A-Z][A-Z0-9_]{2,}\b")
_SAFETY = re.compile(
    r"(?i)\b(do not|don't|never|must not|must be|only|ensure|verify|validate)\b"
    r"|必须|不得|不要|务必|禁止|确保|验证|检查"
)


def _prompt_literals(tree: ast.AST) -> list[str]:
    skip = elements._doc_ids(tree)
    joined_ids: set[int] = set()
    out: list[str] = []
    for sub in ast.walk(tree):
        if isinstance(sub, ast.JoinedStr):
            parts: list[str] = []
            for piece in sub.values:
                if isinstance(piece, ast.Constant) and isinstance(piece.value, str):
                    joined_ids.add(id(piece))
                    parts.append(piece.value)
                else:
                    parts.append(" ")
            text = "".join(parts)
            if len(text) >= 40:
                out.append(text)
    for sub in ast.walk(tree):
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str) \
                and id(sub) not in skip and id(sub) not in joined_ids and len(sub.value) >= 40:
            out.append(sub.value)
    return out


def contract_tokens(text: str) -> set[str]:
    """Tokens a prompt must keep when rewritten: <tags>, {placeholders}, ALL_CAPS names."""
    return set(_TAG.findall(text)) | set(_FMT.findall(text)) | set(_CAPS.findall(text))


def safety_line_count(text: str) -> int:
    """Number of lines carrying an obligation/verification keyword (P2)."""
    return sum(1 for line in text.splitlines() if _SAFETY.search(line))


def _atom_literals(src: str, atom: dict) -> list[str]:
    seg = elements._slice(src, atom["ranges"])
    for cand in (elements._dedent(seg), seg):
        try:
            return _prompt_literals(ast.parse(cand))
        except SyntaxError:
            continue
    return []


def check_prompt_changes(before: dict[str, str], after: dict[str, str]) -> list[str]:
    """Check rewritten prompt literals keep contract tokens (P1) and safety lines (P2)."""
    issues: list[str] = []
    for path, old_src in before.items():
        new_src = after.get(path)
        if new_src is None or new_src == old_src:
            continue
        old_atoms = {a["symbol"]: a for a in elements._classify_file(path, old_src)}
        new_atoms = {a["symbol"]: a for a in elements._classify_file(path, new_src)}
        for sym, oa in old_atoms.items():
            na = new_atoms.get(sym)
            if na is None or oa["kind"] != na["kind"] or oa["kind"] not in ("function", "method", "prompt", "tool"):
                continue
            old_lits = _atom_literals(old_src, oa)
            new_lits = _atom_literals(new_src, na)
            if not old_lits or old_lits == new_lits:
                continue
            old_text, new_text = "\n".join(old_lits), "\n".join(new_lits)
            missing = sorted(contract_tokens(old_text) - contract_tokens(new_text))
            if missing:
                issues.append(f"{path}:{sym} 提示词丢失契约词 {', '.join(missing[:4])}")
            n_old, n_new = safety_line_count(old_text), safety_line_count(new_text)
            if n_new < n_old:
                issues.append(f"{path}:{sym} 提示词删掉约束/验证语句（{n_old}→{n_new} 行）")
    return issues
