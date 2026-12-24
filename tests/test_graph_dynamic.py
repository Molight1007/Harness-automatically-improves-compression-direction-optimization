"""Dynamic-loading scan covers every program file, not only `__init__.py`."""

from __future__ import annotations

from squeeze import graph, prep, probe


def test_dynamic_literal_in_plain_file_keeps_target_and_dir_non_hard():
    sources = {
        "main.py": "from lib.a import f\n",
        "lib/a.py": "def f():\n    return 1\n",
        "extra/loader.py": (
            "import importlib\n\n\n"
            "def load():\n"
            "    return importlib.import_module('extra.target')\n"
        ),
        "extra/target.py": "def t():\n    return 2\n",
        "extra/other.py": "def o():\n    return 3\n",
        "unrelated.py": "def u():\n    return 4\n",
    }
    g = graph.build(sources)
    assert "extra/target.py" in g.dynamic_keep
    assert "extra" in g.dynamic_open_dirs
    assert any(r["path"] == "extra/loader.py" and r["resolved"] for r in g.dynamic_refs)
    idx = prep.build_index(sources, ["main.py"])
    # other.py sits in a directory with a dynamic site: not hard evidence, not orphan
    assert "extra/other.py" not in idx["orphan_files"]
    assert "extra/other.py" in idx["dynamic_open_files"]
    assert "unrelated.py" in idx["orphan_files"]
    assert probe._dynamic_guard("extra/other.py", g)


def test_unresolved_dynamic_site_keeps_caller_directory_alive():
    sources = {
        "main.py": "from lib.a import f\n",
        "lib/a.py": "def f():\n    return 1\n",
        "dyn/runner.py": (
            "import importlib\n\n\n"
            "def run(name):\n"
            "    return importlib.import_module(name)\n"
        ),
        "dyn/x.py": "def x():\n    return 2\n",
        "unrelated.py": "def u():\n    return 4\n",
    }
    g = graph.build(sources)
    assert {"dyn/runner.py", "dyn/x.py"} <= g.dynamic_keep
    assert "dyn" in g.dynamic_open_dirs
    idx = prep.build_index(sources, ["main.py"])
    assert "dyn/x.py" not in idx["orphan_files"]
    assert idx["orphan_files"] == ["unrelated.py"]
    assert any(r["path"] == "dyn/runner.py" and not r["resolved"] for r in idx["dynamic_refs"])


def test_package_init_glob_still_keeps_whole_directory():
    sources = {
        "main.py": "from tools import load\n",
        "tools/__init__.py": (
            "import importlib\n"
            "from pathlib import Path\n\n\n"
            "def load():\n"
            "    for p in Path('.').glob('*.py'):\n"
            "        importlib.import_module(p.stem)\n"
        ),
        "tools/bash.py": "def run():\n    return 1\n",
        "utils/__init__.py": "",
        "utils/helpers.py": "def h():\n    return 1\n",
    }
    g = graph.build(sources)
    assert "tools" in g.dynamic_dirs
    assert "utils" not in g.dynamic_open_dirs  # "__init__" string filter is not a module name
    idx = prep.build_index(sources, ["main.py"])
    assert not any(p.startswith("tools/") for p in idx["orphan_files"])
    assert "utils/helpers.py" in idx["orphan_files"]
    assert idx["dynamic_refs"] and any("*.py" in r["literals"] for r in idx["dynamic_refs"])


def test_package_init_considered_reachable_when_submodule_imported():
    sources = {
        "main.py": "from pkg.mod import f\n",
        "pkg/__init__.py": "X = 1\n",
        "pkg/mod.py": "def f():\n    return 1\n",
    }
    idx = prep.build_index(sources, ["main.py"])
    assert "pkg/__init__.py" not in idx["orphan_files"]
    assert idx["orphan_files"] == []


def test_plain_imports_unchanged_and_dead_file_is_orphan():
    sources = {
        "main.py": "from lib.a import f\n",
        "lib/a.py": "def f():\n    return 1\n",
        "dead.py": "def d():\n    return 0\n",
    }
    g = graph.build(sources)
    assert g.dynamic_refs == [] and g.dynamic_keep == set()
    idx = prep.build_index(sources, ["main.py"])
    assert idx["orphan_files"] == ["dead.py"]


def test_multiline_call_with_constant_concat_resolves_across_dirs():
    sources = {
        "main.py": "from pkg.loader import go\n",
        "pkg/loader.py": (
            "import importlib\n\n"
            "PREFIX = 'plugins'\n\n\n"
            "def go():\n"
            "    target = PREFIX + '.impl'\n"
            "    return importlib.import_module(\n"
            "        target,\n"
            "    )\n"
        ),
        "pkg/helper.py": "def h():\n    return 0\n",
        "plugins/impl.py": "def i():\n    return 1\n",
        "plugins/other.py": "def o():\n    return 2\n",
    }
    g = graph.build(sources)
    assert "plugins/impl.py" in g.dynamic_keep
    assert "plugins" in g.dynamic_open_dirs
    ref = next(r for r in g.dynamic_refs if r["path"] == "pkg/loader.py")
    assert ref["resolved"] and ref["literals"] == ["plugins.impl"] and ref["line"] == 8
    idx = prep.build_index(sources, ["main.py"])
    assert "plugins/impl.py" not in idx["orphan_files"]
    assert "plugins/other.py" not in idx["orphan_files"]  # same dir as a resolved target stays non-hard


def test_fstring_with_literal_prefix_resolves_and_join_glob_resolves():
    sources = {
        "main.py": "from tools import load_all\nfrom loader import find_all\n",
        "tools/__init__.py": (
            "import importlib\n\n\n"
            "def load_all(name):\n"
            "    mod = f'tools.{name}'\n"
            "    return importlib.import_module(mod)\n"
        ),
        "tools/bash.py": "def run():\n    return 1\n",
        "loader.py": (
            "import glob\nimport os\n\n\n"
            "def find_all():\n"
            "    return glob.glob(os.path.join('plugins', '*.py'))\n"
        ),
        "plugins/impl.py": "def i():\n    return 2\n",
    }
    g = graph.build(sources)
    by_path = {r["path"]: r for r in g.dynamic_refs}
    assert by_path["tools/__init__.py"]["resolved"]
    assert "tools/bash.py" in by_path["tools/__init__.py"]["hits"]
    assert by_path["loader.py"]["resolved"]
    assert by_path["loader.py"]["hits"] == ["plugins/impl.py"]


def test_unresolved_fstring_without_literal_prefix_stays_conservative():
    sources = {
        "main.py": "from dyn.runner import go\n",
        "dyn/runner.py": (
            "import importlib\n\n\n"
            "def go(prefix, name):\n"
            "    mod = f'{prefix}.{name}'\n"
            "    return importlib.import_module(\n"
            "        mod\n"
            "    )\n"
        ),
        "dyn/x.py": "def x():\n    return 2\n",
        "outside/y.py": "def y():\n    return 3\n",
    }
    g = graph.build(sources)
    ref = next(r for r in g.dynamic_refs if r["path"] == "dyn/runner.py")
    assert not ref["resolved"] and ref["hits"] == []
    assert "dyn" in g.dynamic_open_dirs and "outside" not in g.dynamic_open_dirs
    assert "outside/y.py" in prep.build_index(sources, ["main.py"])["orphan_files"]
