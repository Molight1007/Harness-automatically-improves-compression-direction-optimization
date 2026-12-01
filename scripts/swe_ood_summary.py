#!/usr/bin/env python3
"""SWE-bench Verified OOD 汇总：对齐 third_party/rrsi/domains/coding/scripts/swe_summary.py。

用法：
  python3 scripts/swe_ood_summary.py <job_a>                 # 单臂
  python3 scripts/swe_ood_summary.py <job_a> <job_b>        # 两臂 + 逐题配对

分母固定 500：缺记录 / 报错 / 未运行的实例一律按未解决计，防止「在难题上崩溃」
的 harness 看起来更好。两臂时额外输出 paired 的 gains / loses / net，
与 RRSI swe_summary.py:69-74 同口径。
"""
from __future__ import annotations

import collections
import glob
import json
import sys
from pathlib import Path

N_TOTAL = 500


def load_results(job_dir: str | Path) -> dict[str, dict]:
    """从 Harbor 输出目录读取 <task>__<hash>/result.json。"""
    results: dict[str, dict] = {}
    for result_file in sorted(glob.glob(str(Path(job_dir) / "*__*" / "result.json"))):
        try:
            payload = json.loads(Path(result_file).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            print(f"警告：无法读取 {result_file}: {exc}", file=sys.stderr)
            continue
        name = str(payload.get("task_name", "")).split("/")[-1]
        if not name:
            name = Path(result_file).parent.name.split("__")[0]
        verifier = payload.get("verifier_result") or {}
        rewards = verifier.get("rewards") or {}
        raw = rewards.get("reward")
        exc_info = payload.get("exception_info") or {}
        if isinstance(exc_info, dict):
            exc_type = exc_info.get("exception_type")
        else:
            exc_type = str(exc_info) if exc_info else None
        agent = payload.get("agent_result") or {}
        tokens = (agent.get("n_input_tokens") or 0) + (agent.get("n_output_tokens") or 0)
        results[name] = {
            "resolved": isinstance(raw, (int, float)) and not isinstance(raw, bool) and raw == 1.0,
            "exception": exc_type if exc_info else None,
            "tokens": tokens,
        }
    return results


def summarize(job_dir: str | Path) -> dict:
    """单臂汇总，分母恒为 N_TOTAL。"""
    results = load_results(job_dir)
    n_trials = len(results)
    n_resolved = sum(1 for v in results.values() if v["resolved"])
    tokens = [v["tokens"] for v in results.values() if v["tokens"] > 0]
    return {
        "label": Path(job_dir).name,
        "n_total": N_TOTAL,
        "n_trials": n_trials,
        "n_resolved": n_resolved,
        "resolve_rate": n_resolved / N_TOTAL,
        "resolve_rate_over_ran": n_resolved / n_trials if n_trials else 0.0,
        "exceptions": dict(collections.Counter(
            v["exception"] for v in results.values() if v["exception"])),
        "total_tokens": sum(tokens),
        "avg_tokens_per_trial": sum(tokens) / len(tokens) if tokens else 0,
        "results": results,
    }


def paired_block(a: dict, b: dict) -> dict:
    """逐题配对：b 相对 a 的净胜题数（RRSI swe_summary.py:69-74）。"""
    common = sorted(set(a["results"]) & set(b["results"]))
    gains = sum(1 for t in common
                if b["results"][t]["resolved"] and not a["results"][t]["resolved"])
    loses = sum(1 for t in common
                if a["results"][t]["resolved"] and not b["results"][t]["resolved"])
    return {
        "n_common": len(common),
        "gains": gains,
        "loses": loses,
        "net": gains - loses,
        "a_resolve_rate_common": a["resolve_rate"],
        "b_resolve_rate_common": b["resolve_rate"],
    }


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) not in (1, 2):
        raise SystemExit("用法: swe_ood_summary.py <job_a> [job_b]")
    for job in args:
        if not Path(job).is_dir():
            raise SystemExit(f"jobs 目录不存在：{job}")

    summaries = [summarize(job) for job in args]
    if len(summaries) == 1:
        out = Path(args[0]) / "summary.json"
        payload = summaries[0]
    else:
        out = Path(args[0]).parent / "paired_summary.json"
        payload = {
            "arms": summaries,
            "paired": paired_block(summaries[0], summaries[1]),
        }
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                   encoding="utf-8")

    for s in summaries:
        print(f"{s['label']:12s} trials={s['n_trials']:3d}/{N_TOTAL} "
              f"resolved={s['n_resolved']:3d} rate={s['resolve_rate']:.4f} "
              f"(over ran {s['resolve_rate_over_ran']:.4f}) "
              f"tokens/trial={s['avg_tokens_per_trial'] / 1000:.0f}k "
              f"exceptions={s['exceptions']}")
        if s["n_trials"] < N_TOTAL * 0.9:
            print(f"警告：只跑了 {s['n_trials']}/{N_TOTAL} 个实例，"
                  f"分母仍为 {N_TOTAL}（未跑的计为未解决）", file=sys.stderr)
    if "paired" in payload:
        p = payload["paired"]
        print(f"paired on {p['n_common']} common instances: "
              f"gains {p['gains']}, loses {p['loses']} (net {p['net']:+d})")
    print(f"汇总已写入: {out}")


if __name__ == "__main__":
    main()
