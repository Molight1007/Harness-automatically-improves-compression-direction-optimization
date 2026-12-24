"""Layer-1 verification: syntax, import, and K. Runs on the server, no container.

Passing this layer only earns "no degradation observed at the static layer"; saying
"behaviour equivalent" requires the server evaluation (S5). The report reads these
flags, not the author's memory. Anchors: squeeze-v3-design.md §4.
"""

from __future__ import annotations

import ast
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

from squeeze import k as kmod

_FAILED_RE = re.compile(r"^FAILED\s+(\S+)")


@dataclass
class LayerResult:
    layer: str
    passed: bool
    detail: str = ""
    failed_files: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)


def compile_all(root: Path) -> LayerResult:
    """py_compile every file. A syntax break invalidates the whole run."""
    bad = []
    for path in sorted(root.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        proc = subprocess.run(
            [sys.executable, "-m", "py_compile", str(path)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if proc.returncode != 0:
            bad.append(path.relative_to(root).as_posix())
    return LayerResult("compile", not bad, f"{len(bad)} file(s) failed" if bad else "all compiled", bad)


def import_entry(root: Path, entry: str, timeout: int = 120) -> LayerResult:
    """Import the agent entry in a throwaway process so this run stays clean."""
    code = (
        "import importlib.util,sys;"
        f"spec=importlib.util.spec_from_file_location('entry', r'{root / entry}');"
        "m=importlib.util.module_from_spec(spec);"
        "sys.modules['entry']=m;"
        "spec.loader.exec_module(m)"
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=timeout,
            env={**os.environ, "PYTHONPATH": str(root)},
        )
    except subprocess.TimeoutExpired:
        return LayerResult("import", False, "import timed out")
    ok = proc.returncode == 0
    if ok:
        detail = "imported"
    else:
        tail = (proc.stderr or "").strip().splitlines()
        detail = tail[-1] if tail else "import failed"
    return LayerResult("import", ok, detail)


def measure_tree(root: Path) -> dict[str, int]:
    """K over every product file, excluding tests (they are not shipped)."""
    sources = {}
    for path in sorted(root.rglob("*.py")):
        if "__pycache__" in path.parts or "tests" in path.parts:
            continue
        sources[path.relative_to(root).as_posix()] = path.read_text(encoding="utf-8")
    return kmod.measure(sources)


def evaluate(root: Path) -> dict:
    """Compose the static verdict; K delta is reported but does not gate here."""
    layers = [compile_all(root), import_entry(root, "coding_agent.py")]
    return {"layers": [l.as_dict() for l in layers], "measured": measure_tree(root)}


def signatures(sources: dict[str, str]) -> dict[str, str]:
    """Map `file:qualname -> unparsed args` for every top-level def and class method."""
    out: dict[str, str] = {}
    for path, text in sources.items():
        if path.startswith("tests/"):
            continue
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue

        def add(node, prefix: str):
            out[f"{path}:{prefix}{node.name}"] = ast.unparse(node.args)

        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                add(node, "")
            elif isinstance(node, ast.ClassDef):
                for sub in node.body:
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        add(sub, f"{node.name}.")

    return out


def _has_tests(root: Path) -> bool:
    tdir = root / "tests"
    if not tdir.is_dir():
        return False
    return any(
        p.name.startswith("test_") or p.name.endswith("_test.py")
        for p in tdir.rglob("*.py")
    )


def run_behavior_tests(root: Path, timeout: int = 300) -> dict:
    """Run the tree's own offline pytest suite when tests/ has test files (Layer-2 check)."""
    if not _has_tests(root):
        return {
            "available": False, "ok": True, "exit_code": 0,
            "failed_names": [], "detail": "no tests under tests/",
        }
    basetemp = tempfile.mkdtemp(prefix="squeeze_pytest_")
    try:
        proc = subprocess.run(
            [
                sys.executable, "-m", "pytest", "-q", "-rf",
                "-p", "no:cacheprovider", "--basetemp", basetemp,
            ],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=timeout,
            env={**os.environ, "PYTHONPATH": str(root), "PYTHONDONTWRITEBYTECODE": "1"},
        )
    except subprocess.TimeoutExpired:
        return {
            "available": True, "ok": False, "exit_code": -1,
            "failed_names": ["timeout"], "detail": f"pytest timeout after {timeout}s",
        }
    finally:
        shutil.rmtree(basetemp, ignore_errors=True)
    output = (proc.stdout or "") + "\n" + (proc.stderr or "")
    failed: list[str] = []
    for line in output.splitlines():
        m = _FAILED_RE.match(line.strip())
        if m and m.group(1) not in failed:
            failed.append(m.group(1))
    lines = [ln.strip() for ln in output.strip().splitlines() if ln.strip()]
    summary = ""
    for line in reversed(lines):
        if re.search(r"\b\d+ (?:passed|failed|errors?|skipped|deselected)\b", line):
            summary = line
            break
    detail = (summary or (lines[-1] if lines else ""))[:300]
    return {
        "available": True, "ok": proc.returncode == 0, "exit_code": proc.returncode,
        "failed_names": failed[:20], "detail": detail,
    }


def test_regression(before: dict, now: dict) -> list[str]:
    """Errors introduced by a change relative to the baseline test snapshot (record-only helper)."""
    if not before.get("available") or not now.get("available"):
        return []
    if now.get("ok"):
        return []
    base_failed = set(before.get("failed_names") or [])
    now_failed = set(now.get("failed_names") or [])
    if before.get("ok"):
        names = sorted(now_failed) or [now.get("detail") or "pytest failed"]
        return [f"改动前通过、改动后失败: {', '.join(names[:4])}"]
    new = sorted(now_failed - base_failed)
    if new:
        return [f"改动后新增失败: {', '.join(new[:4])}"]
    if not now_failed and not base_failed:
        if (
            before.get("exit_code") != now.get("exit_code")
            or before.get("detail") != now.get("detail")
        ):
            return [f"测试结果劣化: {now.get('detail', '')}"]
    return []
