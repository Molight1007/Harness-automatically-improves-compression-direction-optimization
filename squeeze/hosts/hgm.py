"""HGM (Huxley-Godel Machine) host adapter for the squeeze block (Form A).

After a run finishes, `extract_final()` reads `hgm_metadata.jsonl` (records are multi-line JSON;
the last record is the final tree), picks the host's final agent, and materializes its source
tree: `run_dir/initial/src` + the node's parent-chain `model_patch.diff` applied in order with
`patch -p1` (same as HGM's eval container). The released HGM code has no final-selection step,
so the pick follows the paper's best-belief rule: argmax of the eps-quantile of the
Beta(1+n_success, 1+n_failure) posterior (eps=0.5 default, paper gives no executable definition);
nodes with num_evals=0 are excluded; `--node <commit_id>` overrides the pick.
Anchors: docs/squeeze-block-design.md §1.1, §2, §12.
"""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

from squeeze.hosts.common import (
    apply_patch_chain,
    copy_source_tree,
    load_json_stream,
    prune_pycache,
)


def strip_nested_agents(root: Path) -> list[str]:
    """Remove sub-dirs that carry their own coding_agent.py (stale agent snapshots, not the harness).

    The baseline initial src ships a nested `best_agent/` copy; compressing it would pollute K and
    targets. Returns removed relative paths (recorded in posthoc.json).
    """
    root = Path(root)
    removed: list[str] = []
    for entry in sorted(root.iterdir()):
        if entry.is_dir() and (entry / "coding_agent.py").is_file():
            shutil.rmtree(entry)
            removed.append(entry.name)
    return removed


def load_tree_nodes(run_dir: Path) -> list[dict]:
    """Return the nodes of the final tree (last record of hgm_metadata.jsonl)."""
    path = Path(run_dir) / "hgm_metadata.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"hgm_metadata.jsonl not found in {run_dir}")
    records = load_json_stream(path)
    if not records:
        raise ValueError("hgm_metadata.jsonl has no records")
    nodes = records[-1].get("nodes") or []
    if not nodes:
        raise ValueError("last hgm_metadata record has no nodes")
    return nodes


def node_counts(node: dict) -> tuple[int, int] | None:
    """(n_success, n_failure) rebuilt from mean_utility*num_evals; None when no evals (inf mean)."""
    num = int(node.get("num_evals") or 0)
    mean = node.get("mean_utility")
    if num <= 0 or mean is None:
        return None
    mean = float(mean)
    if not math.isfinite(mean):
        return None
    n_success = max(0, min(num, int(round(mean * num))))
    return n_success, num - n_success


def beta_cdf(x: float, a: int, b: int) -> float:
    """Regularized incomplete beta I_x(a, b) for integer a, b (binomial identity)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    n = a + b - 1
    total = 0.0
    for j in range(a, n + 1):
        total += math.comb(n, j) * (x**j) * ((1.0 - x) ** (n - j))
    return min(1.0, max(0.0, total))


def beta_quantile(p: float, a: int, b: int) -> float:
    """Quantile of Beta(a, b) by bisection on `beta_cdf` (stdlib only, integer shapes)."""
    if not 0.0 < p < 1.0:
        raise ValueError("p must be in (0, 1)")
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2.0
        if beta_cdf(mid, a, b) < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def choose_final(nodes: list[dict], node: str | None = None, eps: float = 0.5) -> tuple[dict, str]:
    """Pick the final node: explicit commit_id, else best-belief quantile argmax; ties -> more evals -> higher id."""
    if node:
        for n in nodes:
            if n.get("commit_id") == node:
                return n, f"explicit --node {node}"
        raise KeyError(f"node {node} not found in the final tree")
    scored = []
    for n in nodes:
        counts = node_counts(n)
        if counts is None:
            continue
        n_succ, n_fail = counts
        q = beta_quantile(eps, 1 + n_succ, 1 + n_fail)
        scored.append((q, int(n.get("num_evals") or 0), int(n.get("id") or 0), n))
    if not scored:
        raise ValueError("no evaluated node in the final tree")
    scored.sort(key=lambda t: (t[0], t[1], t[2]))
    return scored[-1][3], f"best-belief Beta quantile (eps={eps})"


def _public_node(node: dict) -> dict:
    mean = node.get("mean_utility")
    try:
        mean_out = float(mean) if mean is not None and math.isfinite(float(mean)) else None
    except (TypeError, ValueError):
        mean_out = None
    return {
        "id": node.get("id"),
        "commit_id": node.get("commit_id"),
        "parent_id": node.get("parent_id"),
        "num_evals": node.get("num_evals"),
        "mean_utility": mean_out,
    }


def extract_final(
    run_dir: Path,
    out_dir: Path,
    node: str | None = None,
    eps: float = 0.5,
    initial_src: Path | None = None,
) -> dict:
    """Pick the final node, rebuild its source tree at `<out>/candidate`, write `posthoc.json`."""
    run_dir = Path(run_dir).resolve()
    out_dir = Path(out_dir)
    nodes = load_tree_nodes(run_dir)
    picked, rule = choose_final(nodes, node=node, eps=eps)
    commit_id = str(picked.get("commit_id") or "")
    if not commit_id:
        raise ValueError("picked node has no commit_id")
    dest = out_dir / "candidate"
    info = materialize(run_dir, commit_id, dest, initial_src=initial_src)
    info["excluded_nested_agents"] = strip_nested_agents(dest)
    counts = node_counts(picked)
    info.update(
        {
            "host": "hgm",
            "run_dir": str(run_dir),
            "node": _public_node(picked),
            "n_success": counts[0] if counts else None,
            "n_failure": counts[1] if counts else None,
            "selection": rule,
            "nodes_total": len(nodes),
            "candidate_dir": str(dest),
        }
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "posthoc.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return info


def materialize(
    run_dir: Path, commit_id: str, dest: Path, initial_src: Path | None = None
) -> dict:
    """Copy `initial/src` to dest and apply the parent-chain `model_patch.diff` files in order."""
    run_dir = Path(run_dir)
    if commit_id == "initial":
        raise ValueError("cannot materialize the initial node as a final candidate")
    initial = Path(initial_src) if initial_src else run_dir / "initial" / "src"
    if not initial.is_dir():
        raise FileNotFoundError(f"initial src not found: {initial}")
    chain: list[Path] = []
    seen: set[str] = set()
    cur = commit_id
    while cur and cur != "initial":
        if cur in seen:
            raise ValueError(f"cycle in parent chain at {cur}")
        seen.add(cur)
        meta_path = run_dir / cur / "metadata.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"node metadata not found: {meta_path}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        patch = run_dir / cur / "model_patch.diff"
        if patch.exists() and patch.stat().st_size > 0:
            chain.append(patch)
        cur = str(meta.get("parent_commit") or "initial")
    chain.reverse()
    copy_source_tree(initial, Path(dest))
    apply_patch_chain(Path(dest), chain)
    pruned = prune_pycache(Path(dest))
    return {
        "commit_id": commit_id,
        "initial": str(initial),
        "patches": [str(p) for p in chain],
        "pruned_pycache_dirs": pruned,
    }
