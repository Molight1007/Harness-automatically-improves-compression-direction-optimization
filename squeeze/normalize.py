"""Normalize an LLM-written diff against the real tree before it is applied.

Parses the diff into per-hunk intent (delete/add lines), relocates hunks by their
deleted lines, and rebuilds the affected file text; the LLM prompt is unchanged.
Anchors: docs/squeeze-v3-design.md §4.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field
from pathlib import Path

_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_DIFF_GIT = re.compile(r"^diff --git a/(.+?) b/(.+)$")


@dataclass
class NormResult:
    texts: dict[str, str | None] = field(default_factory=dict)
    diff: str = ""
    report: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    paths: set[str] = field(default_factory=set)


def _split_lines(text: str) -> tuple[list[str], bool]:
    if text == "":
        return [], False
    if text.endswith("\n"):
        return text[:-1].split("\n"), True
    return text.split("\n"), False


def _file_diff(path: str, old_text: str | None, new_text: str | None) -> str:
    old = [] if old_text is None else old_text.splitlines(keepends=True)
    new = [] if new_text is None else new_text.splitlines(keepends=True)
    fromfile = "/dev/null" if old_text is None else f"a/{path}"
    tofile = "/dev/null" if new_text is None else f"b/{path}"
    out = [f"diff --git a/{path} b/{path}\n"]
    if old_text is None:
        out.append("new file mode 100644\n")
    if new_text is None:
        out.append("deleted file mode 100644\n")
    for line in difflib.unified_diff(old, new, fromfile=fromfile, tofile=tofile, lineterm="\n"):
        if line.endswith("\n"):
            out.append(line)
        else:
            out.append(line + "\n")
            out.append("\\ No newline at end of file\n")
    return "".join(out)


def parse_diff(diff_text: str) -> list[dict]:
    """Split a diff into file blocks with hunk entry lists [(tag, text)]; header counts are ignored."""
    lines = (diff_text or "").splitlines()
    blocks: list[dict] = []
    cur: dict | None = None
    i = 0
    while i < len(lines):
        line = lines[i]
        m = _DIFF_GIT.match(line.strip())
        if m:
            cur = {"path": m.group(2).strip(), "new": False, "delete": False, "hunks": [], "starts": []}
            blocks.append(cur)
            i += 1
            continue
        if line.startswith("new file mode"):
            if cur is not None:
                cur["new"] = True
            i += 1
            continue
        if line.startswith("deleted file mode"):
            if cur is not None:
                cur["delete"] = True
            i += 1
            continue
        if line.startswith("--- "):
            p = line[4:].strip().split("\t")[0]
            if p == "/dev/null":
                if cur is None:
                    cur = {"path": "", "new": True, "delete": False, "hunks": [], "starts": []}
                    blocks.append(cur)
                cur["new"] = True
            elif cur is None or cur["hunks"]:
                path = p[2:] if p.startswith("a/") else p
                cur = {"path": path, "new": False, "delete": False, "hunks": [], "starts": []}
                blocks.append(cur)
            i += 1
            continue
        if line.startswith("+++ "):
            p = line[4:].strip().split("\t")[0]
            if p == "/dev/null":
                if cur is not None:
                    cur["delete"] = True
            elif cur is not None and not cur["path"]:
                cur["path"] = p[2:] if p.startswith("b/") else p
            i += 1
            continue
        if line.startswith("@@ "):
            if cur is None:
                i += 1
                continue
            m2 = _HUNK.match(line)
            cur["starts"].append(int(m2.group(1)) if m2 else 0)
            body: list[tuple[str, str]] = []
            i += 1
            while i < len(lines):
                l2 = lines[i]
                if l2.startswith("@@ ") or l2.startswith("diff --git "):
                    break
                if l2.startswith("--- "):
                    break
                if l2.startswith("\\"):
                    i += 1
                    continue
                if l2.startswith("+"):
                    body.append(("+", l2[1:]))
                elif l2.startswith("-"):
                    body.append(("-", l2[1:]))
                elif l2.startswith(" "):
                    body.append((" ", l2[1:]))
                elif l2 == "":
                    body.append((" ", ""))
                else:
                    break
                i += 1
            cur["hunks"].append(body)
            continue
        i += 1
    return [b for b in blocks if b["path"]]


def _locate(entries: list[tuple[str, str]], file_lines: list[str], declared: int) -> tuple[int | None, str, str]:
    """Find the 0-based start of a hunk's old side; returns (pos, note, error_detail)."""
    old: list[str] = []
    dels: list[tuple[int, str]] = []
    for tag, text in entries:
        if tag in (" ", "-"):
            if tag == "-":
                dels.append((len(old), text))
            old.append(text)
    n = len(old)
    near = max(declared - 1, 0)
    if n == 0:
        return min(near, len(file_lines)), "", ""
    limit = len(file_lines) - n
    if limit < 0:
        return None, "", f"文件只有 {len(file_lines)} 行，hunk 需要 {n} 行旧内容"
    near_j = min(max(near, 0), limit)
    order = list(range(max(0, near_j - 60), min(limit, near_j + 60) + 1))
    order += [j for j in range(0, limit + 1) if j not in set(order)]
    for j in order:
        if file_lines[j : j + n] == old:
            return j, ("offset" if j != near else ""), ""
    old_s = [t.rstrip() for t in old]
    for j in order:
        if [l.rstrip() for l in file_lines[j : j + n]] == old_s:
            return j, "whitespace", ""
    if not dels:
        return None, "", "hunk 没有删除行，上下文也与源码不符，无法定位"
    runs: list[list[tuple[int, str]]] = []
    run: list[tuple[int, str]] = []
    for idx, text in dels:
        if run and idx != run[-1][0] + 1:
            runs.append(run)
            run = []
        run.append((idx, text))
    if run:
        runs.append(run)
    for run in sorted(runs, key=len, reverse=True):
        texts = [t for _, t in run]
        start_idx = run[0][0]
        for occ in range(0, len(file_lines) - len(texts) + 1):
            if file_lines[occ : occ + len(texts)] != texts:
                continue
            start = occ - start_idx
            if start < 0 or start + n > len(file_lines):
                continue
            if all(file_lines[start + idx] == text for idx, text in dels):
                return start, "relocated", ""
    for idx, text in dels:
        pos = near + idx
        actual = file_lines[pos] if 0 <= pos < len(file_lines) else "<超出行范围>"
        if actual != text:
            return None, "", (
                f"删除行与源码不一致（第 {pos + 1} 行）: 模型写 {text.strip()[:80]!r}，文件为 {actual.strip()[:80]!r}"
            )
    return None, "", "删除行在源码中的顺序或数量对不上，无法定位"


def normalize_diff(diff_text: str, sources: dict[str, str]) -> NormResult:
    """Apply the parsed intent of diff_text onto sources; returns new texts, rebuilt diff, report and errors."""
    res = NormResult()
    blocks = parse_diff(diff_text)
    if not blocks:
        res.errors.append("未能从模型输出中解析出 diff")
        return res
    parts: list[str] = []
    for b in blocks:
        path = b["path"]
        res.paths.add(path)
        if b["new"]:
            adds = [t for h in b["hunks"] for tag, t in h if tag == "+"]
            text = ("\n".join(adds) + "\n") if adds else ""
            res.texts[path] = text
            parts.append(_file_diff(path, None, text))
            res.report.append(f"{path}: 新建文件 {len(adds)} 行")
            continue
        if path not in sources:
            res.errors.append(f"{path}: 不在当前可修改的程序源码中")
            continue
        orig = sources[path]
        orig_lines, trailing = _split_lines(orig)
        if b["delete"]:
            dels = [t for h in b["hunks"] for tag, t in h if tag == "-"]
            if [l.rstrip() for l in orig_lines] == [l.rstrip() for l in dels]:
                res.texts[path] = None
                parts.append(_file_diff(path, orig, None))
                res.report.append(f"{path}: 整文件删除 {len(orig_lines)} 行")
            else:
                res.errors.append(f"{path}: 整文件删除内容与源码不一致（{len(dels)}/{len(orig_lines)} 行）")
            continue
        located: list[tuple[int, list[tuple[str, str]]]] = []
        ok = True
        for h, start in zip(b["hunks"], b["starts"]):
            pos, note, detail = _locate(h, orig_lines, start)
            if pos is None:
                res.errors.append(f"{path}: {detail}")
                ok = False
                break
            if note == "relocated":
                res.report.append(f"{path}: hunk@{start} 删除行重定位到第 {pos + 1} 行，上下文按文件校正")
            elif note == "offset":
                res.report.append(f"{path}: hunk@{start} 按源码对齐到第 {pos + 1} 行")
            elif note == "whitespace":
                res.report.append(f"{path}: hunk@{start} 行尾空白按文件校正")
            located.append((pos, h))
        if not ok:
            continue
        located.sort(key=lambda x: x[0])
        # 同文件多个 hunk 可能相邻或重叠（模型拆块时常见）：按旧行坐标合并成一次重写。
        inserts: dict[int, list[str]] = {}
        deletes: set[int] = set()
        overlaps = 0
        reach = -1
        for pos, h in located:
            if pos < reach:
                overlaps += 1
            cur = pos
            for tag, text in h:
                if tag == " ":
                    cur += 1
                elif tag == "-":
                    deletes.add(cur)
                    cur += 1
                elif tag == "+":
                    inserts.setdefault(cur, []).append(text)
            reach = max(reach, cur)
        if overlaps:
            res.report.append(f"{path}: {overlaps} 处 hunk 区间重叠，已按行坐标合并")
        new_lines: list[str] = []
        for i in range(len(orig_lines) + 1):
            new_lines.extend(inserts.get(i, []))
            if i < len(orig_lines) and i not in deletes:
                new_lines.append(orig_lines[i])
        new_text = "\n".join(new_lines) + ("\n" if trailing else "")
        res.texts[path] = new_text
        parts.append(_file_diff(path, orig, new_text))
        res.report.append(f"{path}: 重算 hunk 并重建 diff（{len(located)} 个 hunk）")
    if not res.errors:
        res.diff = "".join(parts)
    return res


def write_texts(root: Path, texts: dict[str, str | None]) -> None:
    """Write normalized texts to disk; a None value deletes the file."""
    for rel, text in texts.items():
        target = root / rel
        if text is None:
            if target.exists():
                target.unlink()
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
