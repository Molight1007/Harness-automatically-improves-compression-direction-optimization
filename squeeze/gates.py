"""S4 deterministic blockers: only stop changes that make the tree untestable.

Blocking = scope/protection (protect/apply/generalize) + merged load check (compile,
import entry, tools loader). Dangling refs and signature changes are recorded as
risk_flags only: functional regressions are the signal the evaluation measures, not
something a gate should veto. No LLM review. Anchors: squeeze-v3-design.md §4.
"""

from __future__ import annotations

import ast
import difflib
import io
import os
import re
import subprocess
import sys
import tokenize
from pathlib import Path

from squeeze import verify

PROTECTED_WHOLE_DELETE = {
    "coding_agent.py", "llm.py", "llm_withtools.py", "evaluate_agent.py",
}
PROTECTED_SYMBOLS = {
    ("coding_agent.py", "main"), ("coding_agent.py", "self_improve"),
}
_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_TASK_ID_RE = re.compile(r"\b[A-Za-z0-9_.-]+__[A-Za-z0-9_.-]+-\d+\b")
_QUOTED_REPO_RE = re.compile(r"""['"][^'"]*\b(django|sphinx|astropy)\b[^'"]*['"]""", re.I)
_TEST_NODEID_RE = re.compile(r"\btests?/[\w./-]+\.py::\w+")


def _safe_rel_path(path: str) -> bool:
    p = str(path or "").replace("\\", "/")
    if not p or p.startswith("/") or re.match(r"^[A-Za-z]:", p):
        return False
    return ".." not in p.split("/") and "" not in p.split("/")


def normalize_target(t: dict) -> dict:
    from squeeze.v3util import as_int, truthy

    path = str(t.get("path") or "").strip().replace("\\", "/")
    while path.startswith("./"):
        path = path[2:]
    return {
        "path": path,
        "symbol": str(t.get("symbol") or "").strip(),
        "start": as_int(t.get("start"), 0),
        "end": as_int(t.get("end"), 0),
        "new": truthy(t.get("new")),
    }


def check_protected(targets: list[dict], excluded_paths: set[str], current: dict[str, str]) -> list[str]:
    """Protection gate: entry files/symbols, excluded files, safe paths, and new-file sanity."""
    errs: list[str] = []
    for t in targets:
        path = t["path"]
        if not path:
            errs.append("target 缺 path")
            continue
        if not _safe_rel_path(path):
            errs.append(f"target 路径不安全: {path}")
            continue
        if path in excluded_paths or path.startswith("tests/") or "/tests/" in path:
            errs.append(f"目标是剔除/测试文件，禁止改动: {path}")
        if not path.endswith(".py"):
            errs.append(f"只能改 .py 程序文件: {path}")
        if t.get("new"):
            if path in current:
                errs.append(f"new=true 但文件已存在: {path}")
            continue
        if path not in current:
            errs.append(f"目标文件不存在: {path}")
        if t["symbol"] and (path, t["symbol"]) in PROTECTED_SYMBOLS:
            errs.append(f"受保护入口符号不能作为目标: {path}:{t['symbol']}")
        if path in PROTECTED_WHOLE_DELETE and not t["symbol"] and t["start"] == 0 and t["end"] == 0:
            errs.append(f"受保护入口文件不能整文件改动: {path}")
    return errs


def _symbol_source(text: str, name: str) -> str | None:
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return None
    lines = text.splitlines()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            start = min([node.lineno] + [d.lineno for d in node.decorator_list])
            return "\n".join(lines[start - 1 : node.end_lineno])
    return None


def check_protected_intact(before: dict[str, str], after: dict[str, str]) -> list[str]:
    """Post-apply protection: entry files must remain and protected symbols stay byte-identical."""
    errs: list[str] = []
    for path in sorted(PROTECTED_WHOLE_DELETE):
        if path in before and path not in after:
            errs.append(f"受保护入口文件被删除: {path}")
    for path, sym in sorted(PROTECTED_SYMBOLS):
        if path not in before:
            continue
        b = _symbol_source(before[path], sym)
        if b is None:
            continue
        a = _symbol_source(after.get(path, ""), sym)
        if a is None:
            errs.append(f"受保护符号被删除或无法解析: {path}:{sym}")
        elif a != b:
            errs.append(f"受保护符号被修改: {path}:{sym}")
    return errs


def diff_paths(diff_text: str) -> set[str]:
    """Files mentioned by a unified/git diff (both sides, excluding /dev/null)."""
    paths: set[str] = set()
    for line in diff_text.splitlines():
        if line.startswith("diff --git "):
            m = re.match(r"diff --git a/(.+) b/(.+)$", line.strip())
            if m:
                paths.add(m.group(1).strip())
                paths.add(m.group(2).strip())
        elif line.startswith("+++ ") or line.startswith("--- "):
            p = line[4:].strip()
            if p == "/dev/null":
                continue
            if p.startswith(("a/", "b/")):
                p = p[2:]
            paths.add(p)
    return {p for p in paths if p}


def diff_hunk_ranges(diff_text: str) -> dict[str, list[tuple[int, int]]]:
    """Old-file line ranges changed by each hunk (path -> [(start,end)])."""
    ranges: dict[str, list[tuple[int, int]]] = {}
    current: str | None = None
    for line in diff_text.splitlines():
        if line.startswith("diff --git "):
            m = re.match(r"diff --git a/(.+) b/(.+)$", line.strip())
            if m:
                current = m.group(2).strip()
        elif line.startswith("--- "):
            p = line[4:].strip().split("\t")[0]
            if p != "/dev/null":
                current = p[2:] if p.startswith("a/") else p
        elif line.startswith("+++ "):
            p = line[4:].strip().split("\t")[0]
            if p != "/dev/null":
                current = p[2:] if p.startswith("b/") else p
        elif line.startswith("@@ ") and current:
            m = _HUNK_RE.match(line)
            if not m:
                continue
            start = int(m.group(1))
            count = int(m.group(2)) if m.group(2) is not None else 1
            end = start + count - 1 if count > 0 else start
            ranges.setdefault(current, []).append((start, end))
    return ranges


def check_hunk_ranges(diff_text: str, targets: list[dict]) -> list[str]:
    """Every hunk must intersect the target line range declared for its file (when a range was declared)."""
    allowed: dict[str, list[tuple[int, int]]] = {}
    for t in targets:
        if t.get("new"):
            continue
        if t["start"] > 0 or t["end"] > 0:
            a = t["start"] or 1
            b = t["end"] or a
            allowed.setdefault(t["path"], []).append((min(a, b), max(a, b)))
        else:
            allowed.setdefault(t["path"], []).append((1, 10**9))
    errs: list[str] = []
    for path, hunks in diff_hunk_ranges(diff_text).items():
        if path not in allowed:
            continue  # extra files are rejected by the apply gate
        for a, b in hunks:
            if a == 0 and b == 0:
                continue
            if not any(a <= eb and b >= ea for ea, eb in allowed[path]):
                errs.append(f"改动超出声明范围: {path}:{a}-{b}")
    return errs


def target_spans(sources: dict[str, str], targets: list[dict]) -> list[dict]:
    """Resolve declared target ranges against real AST function spans (audit only, never blocks)."""
    out: list[dict] = []
    for t in targets:
        if t.get("new") or not t.get("symbol"):
            continue
        name = t["symbol"].split(".")[-1]
        actual = None
        text = sources.get(t["path"])
        if text:
            try:
                tree = ast.parse(text)
                for node in ast.walk(tree):
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
                        start = min([node.lineno] + [d.lineno for d in node.decorator_list])
                        actual = [start, node.end_lineno]
                        break
            except SyntaxError:
                pass
        out.append({"path": t["path"], "symbol": t["symbol"], "declared": [t["start"], t["end"]], "actual": actual})
    return out


def refresh_targets(sources: dict[str, str], targets: list[dict]) -> list[dict]:
    """Update declared target spans to the current AST spans of their named symbols."""
    out: list[dict] = []
    for t in targets:
        t2 = dict(t)
        if not t2.get("new") and t2.get("symbol") and t2.get("path") in sources:
            info = target_spans(sources, [t2])[0]
            if info.get("actual"):
                t2["start"], t2["end"] = info["actual"]
        out.append(t2)
    return out


def check_target_changes(before: dict[str, str], after: dict[str, str], targets: list[dict]) -> tuple[list[str], list[str]]:
    """Apply gate: only declared target files changed (hard); unchanged existing targets are warnings."""
    errs: list[str] = []
    warns: list[str] = []
    allowed = {t["path"] for t in targets}
    changed = {p for p in before if after.get(p) != before[p]} | (set(after) - set(before))
    extra = changed - allowed
    if extra:
        errs.append(f"实际改动了 targets 之外的文件: {sorted(extra)[:5]}")
    for t in targets:
        path = t["path"]
        if path not in changed:
            if t.get("new"):
                errs.append(f"声明新增但未创建文件: {path}")
            else:
                warns.append(f"声明目标未实际改动: {path}:{t.get('symbol', '')}")
        if t.get("new") and path in before:
            errs.append(f"声明新增但原已存在: {path}")
    if not changed:
        errs.append("diff 应用后没有任何改动")
    return errs, warns


def signature_changes(before: dict[str, str], after: dict[str, str]) -> list[dict]:
    """Signatures (file:qualname -> args) that exist in both trees and differ."""
    sb, sa = verify.signatures(before), verify.signatures(after)
    out: list[dict] = []
    for key in sorted(set(sb) & set(sa)):
        if sb[key] != sa[key]:
            out.append({"symbol": key, "before": sb[key], "after": sa[key]})
    return out


def _declared_symbol(targets: list[dict], key: str) -> bool:
    path, _, qual = key.partition(":")
    qual_last = qual.split(".")[-1]
    for t in targets:
        if t.get("path") != path:
            continue
        sym = str(t.get("symbol") or "").strip()
        if not sym:
            return True
        if sym == qual or sym == qual_last or sym.split(".")[-1] == qual_last:
            return True
        if qual.startswith(sym + "."):
            return True
    return False


def check_signature_gate(before: dict[str, str], after: dict[str, str], targets: list[dict]) -> tuple[list[str], list[str]]:
    """Signature changes in undeclared symbols block; declared ones are reported as warnings."""
    errs: list[str] = []
    warns: list[str] = []
    for item in signature_changes(before, after):
        desc = f"{item['symbol']}: ({item['before']}) -> ({item['after']})"
        if _declared_symbol(targets, item["symbol"]):
            warns.append(f"接口签名变化（已声明目标）: {desc}")
        else:
            errs.append(f"接口签名变化未在方案中声明: {desc}")
    return errs, warns


def check_tools_load(root: Path) -> tuple[bool, str]:
    """If tools/ exists with a loader, its loader must exist and load every tool module."""
    tools_dir = root / "tools"
    if not tools_dir.is_dir() or not (tools_dir / "__init__.py").is_file():
        return True, ""
    code = (
        "import sys; sys.path.insert(0, '.');"
        "import tools;"
        "fn = getattr(tools, 'load_all_tools', None);"
        "sys.exit('no load_all_tools') if not callable(fn) else print(len(fn()))"
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-c", code], cwd=str(root), capture_output=True, text=True,
            timeout=60, env={**os.environ, "PYTHONPATH": str(root)},
        )
    except subprocess.TimeoutExpired:
        return False, "加载工具超时"
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "").strip().splitlines()
        return False, (tail[-1] if tail else "tools 加载失败")[:200]
    return True, ""


def check_load(root: Path) -> list[str]:
    """Merged usability check: compile all files, import the entry, load tools. Empty = usable."""
    errs: list[str] = []
    comp = verify.compile_all(root)
    if not comp.passed:
        return [f"compile 失败: {comp.failed_files[:3]}"]
    imp = verify.import_entry(root, "coding_agent.py")
    if not imp.passed:
        return [f"import 失败: {imp.detail}"]
    ok_tools, why_tools = check_tools_load(root)
    if not ok_tools:
        errs.append(f"工具加载失败: {why_tools}")
    return errs


def removed_names(before: dict[str, str], after: dict[str, str]) -> set[str]:
    """Symbol names present before and gone after (defs/classes/methods)."""
    sb, sa = verify.signatures(before), verify.signatures(after)
    names: set[str] = set()
    for key in set(sb) - set(sa):
        qual = key.split(":", 1)[1]
        names.add(qual.split(".")[-1])
    return {n for n in names if not (n.startswith("__") and n.endswith("__"))}


def code_refs(sources: dict[str, str], names: set[str]) -> list[str]:
    """Remaining code-token references to removed symbols (comments/strings ignored)."""
    if not names:
        return []
    hits: list[str] = []
    for path, text in sorted(sources.items()):
        if path.startswith("tests/") or "/tests/" in path:
            continue
        try:
            tokens = list(tokenize.generate_tokens(io.StringIO(text).readline))
        except (tokenize.TokenError, IndentationError):
            for i, line in enumerate(text.splitlines(), 1):
                if any(re.search(rf"\b{re.escape(n)}\b", line) for n in names):
                    hits.append(f"{path}:{i}")
            continue
        for tok in tokens:
            if tok.type == tokenize.NAME and tok.string in names:
                hits.append(f"{path}:{tok.start[0]}:{tok.string}")
                if len(hits) >= 6:
                    return hits
    return hits


def removed_file_refs(sources_after: dict[str, str], removed_files: set[str]) -> list[str]:
    """Import statements in remaining files that still mention a deleted module."""
    hits: list[str] = []
    blobs = {}
    for p in removed_files:
        if not p.endswith(".py"):
            continue
        mod = p[:-3].replace("/", ".")
        blobs[p] = mod
    if not blobs:
        return []
    for path, text in sorted(sources_after.items()):
        if path.startswith("tests/") or "/tests/" in path:
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            s = line.strip()
            if not s.startswith(("import ", "from ")):
                continue
            for p, mod in blobs.items():
                short = mod.split(".")[-1]
                if re.search(rf"\b{re.escape(short)}\b", s):
                    hits.append(f"{path}:{lineno} 仍导入已删除的 {p}")
                    if len(hits) >= 4:
                        return hits
    return hits


def diff_added_lines(diff_text: str) -> list[str]:
    """Added lines of a unified diff (excluding the +++ header)."""
    return [ln[1:] for ln in diff_text.splitlines() if ln.startswith("+") and not ln.startswith("+++")]


def check_specialization(sol: dict, diff_text: str) -> list[str]:
    """Anti-overfit gate: reject task/repo-specific hardcoding in solution text or added code."""
    errs: list[str] = []
    text = " ".join(str(sol.get(k) or "") for k in ("change", "why_it_works", "generalization"))
    m = _TASK_ID_RE.search(text)
    if m:
        errs.append(f"方案文本出现题目实例 id: {m.group(0)}")
    for ln in diff_added_lines(diff_text):
        m = _TASK_ID_RE.search(ln)
        if m:
            errs.append(f"新增代码硬编码题目实例 id: {m.group(0)}")
            break
        if _QUOTED_REPO_RE.search(ln):
            errs.append(f"新增代码出现仓库名特判: {ln.strip()[:80]}")
            break
        if _TEST_NODEID_RE.search(ln):
            errs.append(f"新增代码硬编码测试 nodeid: {ln.strip()[:80]}")
            break
    return errs


def tree_diff(before: dict[str, str], after: dict[str, str]) -> str:
    """Cumulative unified diff (all changed/new py files)."""
    parts: list[str] = []
    for path in sorted(set(before) | set(after)):
        if before.get(path) == after.get(path):
            continue
        old = before.get(path, "").splitlines(keepends=True)
        new = after.get(path, "").splitlines(keepends=True)
        fromfile = "/dev/null" if path not in before else f"a/{path}"
        tofile = "/dev/null" if path not in after else f"b/{path}"
        if path not in before:
            parts.append(f"diff --git a/{path} b/{path}\nnew file mode 100644\n")
        elif path not in after:
            parts.append(f"diff --git a/{path} b/{path}\ndeleted file mode 100644\n")
        else:
            parts.append(f"diff --git a/{path} b/{path}\n")
        parts.extend(difflib.unified_diff(old, new, fromfile=fromfile, tofile=tofile))
    return "".join(parts)
