"""Layer-1 verification: syntax, import, and K. Runs on the server, no container.

Passing this layer only earns "no degradation observed at the static layer"; saying
"behaviour equivalent" requires the server evaluation (S5). The report reads these
flags, not the author's memory. Anchors: squeeze-v3-design.md §4.
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

from squeeze import k as kmod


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
