"""Unified-diff proposal and application for the v3 pipeline (S4).

`propose_diff` asks for one git-apply-able diff for an approved solution (including new
tool files); `apply` checks then applies it; `extract_diff_multi` keeps all returned diff
blocks so multi-file answers are not silently truncated. Anchors: squeeze-v3-design.md §4.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

from squeeze import llm

_DIFF_SYSTEM = """你是代码修改执行者。给你一条已审核通过的修改方案和目标文件的当前完整内容，请只做方案描述的这一处改动，
输出一个能 `git apply` 的 unified diff。
硬规则：
- 只能修改或新建方案 targets 列出的文件；绝不碰其它文件，不加新依赖。
- 只做方案描述的这一处改动；方案没有要求的新增逻辑（额外防御、重试、日志、辅助函数）不要加。
- 把 diff 放在一个 ```diff 代码块里；每个文件一段 `diff --git a/<path> b/<path>`：
  已有文件带 `--- a/<path>`、`+++ b/<path>`；
  新文件带 `new file mode 100644`、`--- /dev/null`、`+++ b/<path>`，hunk 从 `@@ -0,0 +1,N @@` 起（N 为新文件行数）。
- 不要输出解释，不要顺手重构无关代码。
- 若新建 tools/<name>.py：必须包含顶层函数 `tool_info()`（返回含 name/description/input_schema 的 dict）与
  `tool_function(...)`；tools/__init__.py 用 glob 自动发现工具，不要改注册表。
- 若方案要删除仍被调用的函数，必须同时更新调用点（先替换、后删除）；调用方的改动要写进同一个 diff（可在 targets 内）。
- 压缩提示词文字时：保留 `<标签>`、`{占位符}`、全大写常量词（如 EXACTLY / NEVER / ONLY）和“必须 / 不得 / 确保 / 验证”这类约束句的原意；只删重复或冗余的描述。
- 若“原始问题记录”或“调用点上下文”指出调用方需要同步修改，请在同一个 diff 内一并改齐 targets 里的调用点。
只输出一个 ```diff 代码块。"""


def _git_apply(root: Path, diff_text: str, *, check_only: bool) -> tuple[bool, str]:
    args = ["git", "apply", "--recount", "--unidiff-zero"]
    if check_only:
        args.append("--check")
    else:
        args.append("--whitespace=nowarn")
    errs: list[str] = []
    for p in ("-p1", "-p0"):
        proc = subprocess.run(
            args + [p, "-"],
            cwd=str(root),
            input=diff_text,
            capture_output=True,
            text=True,
            timeout=60,
        )
        if proc.returncode == 0:
            return (True, p) if check_only else (True, "")
        errs.append(f"[{p}] {(proc.stderr or proc.stdout or 'git apply failed').strip()[:160]}")
    return False, "；".join(errs)[:400]


def apply(root: Path, diff_text: str) -> tuple[bool, str]:
    """Check then apply a unified diff (recount/zero-context tolerant); untouched on failure."""
    if not diff_text.strip():
        return False, "no diff found in response"
    ok, detail = _git_apply(root, diff_text, check_only=True)
    if not ok:
        return False, f"git apply --check failed: {detail}"
    proc = subprocess.run(
        ["git", "apply", "--recount", "--unidiff-zero", "--whitespace=nowarn", detail, "-"],
        cwd=str(root),
        input=diff_text,
        capture_output=True,
        text=True,
        timeout=60,
    )
    if proc.returncode != 0:
        return False, f"git apply failed: {(proc.stderr or '').strip()[:200]}"
    return True, "applied"


def propose_diff(
    client: llm.Client,
    sources: dict[str, str],
    solution: dict,
    feedback: str = "",
    problem: dict | None = None,
    call_context: str = "",
) -> str:
    """Ask for one unified diff implementing an approved solution; feedback is appended after a failed attempt."""
    targets = solution.get("targets") or []
    blocks: list[str] = []
    for t in targets:
        path = str(t.get("path") or "").strip()
        if not path:
            continue
        if t.get("new"):
            blocks.append(f"【需要新建的文件】{path}（当前不存在）")
        elif path in sources:
            blocks.append(f"===== {path}（当前完整内容）=====\n{sources[path]}")
        else:
            blocks.append(f"【目标文件当前不存在】{path}")
    if any(str(t.get("path") or "").startswith("tools/") and t.get("new") for t in targets):
        init = sources.get("tools/__init__.py", "")
        if init:
            blocks.append(f"===== tools/__init__.py（工具自动发现机制，不要改它）=====\n{init}")
    user = (
        "已批准的修改方案（JSON）：\n"
        + json.dumps(solution, ensure_ascii=False, indent=2)
        + "\n\n"
        + (
            "原始问题记录（方案要解决的证据，供核对）：\n"
            + json.dumps(problem, ensure_ascii=False, indent=1)
            + "\n\n"
            if problem else ""
        )
        + (("调用点上下文：\n" + call_context + "\n\n") if call_context else "")
        + "\n\n".join(blocks)
        + "\n\n请输出一个 ```diff 代码块，只改 targets 列出的文件。"
    )
    if feedback:
        user += (
            "\n\n上一次输出没有通过程序校验，程序给出的原因：\n"
            + feedback[:1200]
            + "\n请对照上面的当前文件内容逐字核对删除行、上下文与行号，按同样的要求重新输出完整的 ```diff 代码块。"
        )
    last: llm.LLMError | None = None
    saw_trunc: llm.LLMError | None = None
    for cap in (8000, 16000, 32000):
        try:
            return client.ask(
                _DIFF_SYSTEM, user,
                tag=f"diff:{solution.get('problem_id', '?')}:{solution.get('type', '')}",
                max_tokens=cap,
            )
        except llm.LLMError as exc:
            last = exc
            if "truncated" in str(exc):
                saw_trunc = exc
                continue
            if saw_trunc is not None:
                raise saw_trunc
            raise
    raise last  # pragma: no cover


def extract_diff_multi(raw: str) -> str:
    """Pull a multi-file unified/git diff out of a completion; keep every diff block."""
    text = raw or ""
    blocks: list[str] = []
    labelled = list(re.finditer(r"```(?:diff|patch)[ \t]*\n", text))
    if len(labelled) == 1:
        start = labelled[0].end()
        close = text.rfind("```")
        body = text[start:close] if close >= start else text[start:]
        blocks.append(body.strip("\n"))
    else:
        for m in re.finditer(r"```(?:diff|patch)?\s*\n(.*?)```", text, re.S):
            body = m.group(1).strip("\n")
            if "diff --git" in body or "--- " in body or "@@" in body:
                blocks.append(body)
    preferred = [b for b in blocks if "diff --git" in b] or blocks
    seen: set[str] = set()
    parts: list[str] = []
    for b in preferred:
        if b not in seen:
            seen.add(b)
            parts.append(b)
    block = "\n".join(parts)
    if not block:
        for marker in ("diff --git ", "--- "):
            i = (raw or "").find(marker)
            if i != -1:
                block = raw[i:]
                break
    if not block:
        j = (raw or "").find("@@")
        if j != -1:
            block = raw[j:]
    if not block:
        return ""
    for stop in ("\nREVERT_IF:", "\nWHY:", "\n```"):
        cut = block.find(stop)
        if cut != -1:
            block = block[:cut]
    return block.strip("\n") + "\n"
