#!/usr/bin/env python3
"""Estimate the RRSI noise band delta from two independent H0 evaluations.

Aligns with third_party/rrsi/rrsi/calibrate.py (repeated-evaluations branch):
delta = z * sd(null Delta S), and with two evaluations of the SAME harness
that null sd equals |S1 - S2|. A bootstrap-over-trials fallback is reported
for cases where only one evaluation exists.

Usage:
  python3 scripts/calibrate_delta.py <job_a> <job_b> [--n-tasks 89] [--k 2] [--z 2]
  python3 scripts/calibrate_delta.py <job_a> --single [--reps 2000]

A missing or crashed trial contributes 0 to the numerator and stays in the
denominator n_tasks * k, matching strict pass@1.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import random
import statistics
from pathlib import Path

N_TASKS_DEFAULT = 89
K_DEFAULT = 2
Z_DEFAULT = 2.0
REPS_DEFAULT = 2000


def load_trials(job_dir: str | Path) -> dict[str, list[float]]:
    """Return task -> trial rewards from a Harbor job directory."""
    per: dict[str, list[float]] = {}
    for path in sorted(glob.glob(str(Path(job_dir) / "*__*" / "result.json"))):
        try:
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        name = str(payload.get("task_name", "")).split("/")[-1]
        if not name:
            name = Path(path).parent.name.split("__")[0]
        verifier = payload.get("verifier_result") or {}
        rewards = verifier.get("rewards") or {}
        raw = rewards.get("reward")
        reward = float(raw) if isinstance(raw, (int, float)) and not isinstance(raw, bool) else 0.0
        per.setdefault(name, []).append(reward)
    if not per:
        raise SystemExit(f"no result.json found under {job_dir}")
    return per


def strict_score(per: dict[str, list[float]], n_tasks: int, k: int) -> float:
    """S_hat with the full n_tasks * k denominator."""
    total = sum(sum(rewards[:k]) for rewards in per.values())
    return total / (n_tasks * k)


def bootstrap_se(per: dict[str, list[float]], n_tasks: int, k: int,
                 reps: int, seed: int) -> float:
    """se(S_hat) by resampling trials within each task (RRSI calibrate.py)."""
    rng = random.Random(seed)
    groups = []
    for rewards in per.values():
        vals = rewards[:k] + [0.0] * max(0, k - len(rewards))
        groups.append(vals)
    vals = []
    for _ in range(reps):
        num = sum(rng.choice(g) for g in groups)
        vals.append(num / (n_tasks * k))
    return statistics.pstdev(vals) if len(vals) > 1 else 0.0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("job_a")
    ap.add_argument("job_b", nargs="?")
    ap.add_argument("--single", action="store_true",
                    help="use bootstrap-over-trials fallback (only job_a)")
    ap.add_argument("--n-tasks", type=int, default=N_TASKS_DEFAULT)
    ap.add_argument("--k", type=int, default=K_DEFAULT)
    ap.add_argument("--z", type=float, default=Z_DEFAULT)
    ap.add_argument("--reps", type=int, default=REPS_DEFAULT)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out")
    args = ap.parse_args()

    if args.n_tasks <= 0 or args.k <= 0 or args.z <= 0:
        raise SystemExit("--n-tasks / --k / --z must be positive")
    if not args.single and not args.job_b:
        raise SystemExit("job_b is required unless --single is set")

    per_a = load_trials(args.job_a)
    s_a = strict_score(per_a, args.n_tasks, args.k)
    se = bootstrap_se(per_a, args.n_tasks, args.k, args.reps, args.seed)
    delta_boot = args.z * math.sqrt(2) * se

    if args.single or not args.job_b:
        method = "bootstrap over trials of one base evaluation"
        delta = delta_boot
        detail = {"S": round(s_a, 6)}
    else:
        per_b = load_trials(args.job_b)
        s_b = strict_score(per_b, args.n_tasks, args.k)
        method = "two independent base evaluations"
        delta = args.z * abs(s_a - s_b)
        detail = {"S_a": round(s_a, 6), "S_b": round(s_b, 6),
                  "abs_diff": round(abs(s_a - s_b), 6)}

    result = {
        "method": method,
        "delta": round(delta, 6),
        "z": args.z,
        "n_tasks": args.n_tasks,
        "k": args.k,
        "denominator": args.n_tasks * args.k,
        "delta_bootstrap_fallback": round(delta_boot, 6),
        "se_bootstrap": round(se, 6),
        "reps": args.reps,
        "seed": args.seed,
        **detail,
    }
    text = json.dumps(result, indent=2, ensure_ascii=False)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
