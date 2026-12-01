"""Offline prompt-budget replay for the Terminus-2 harness.

Two jobs:
  1. validate the volume model — calibrate chars/token on half the trials and
     predict the other half, so the numbers below are not circular;
  2. measure the real effect of observation slimming by replaying the
     observations of whatever local trajectories exist.

No network, no LLM, no server. Run from the project root:
    python tools/replay_prompt_budget.py
"""
from __future__ import annotations

import ast
import csv
import glob
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "vendor/terminus2/terminus_2.py"
CSV_PATH = ROOT / ".tmp/h0_steps.csv"
TRACE_GLOB = "runs/live/h0_evolution/jobs/*/*/agent/trajectory.json"

# Cost per million tokens, matching the constants used in the 2026-11-25 audit.
PRICE_CACHE_HIT = 0.02
PRICE_INPUT = 1.0
PRICE_OUTPUT = 4.0

POLL = re.compile(
    r"^(?:sleep\s+[\d.]+\s*;?\s*)?"
    r"(?:echo\s*(?:''|\"\"|-n\s*''|done|ok|ready|READY)?\s*;?\s*)?$",
    re.I,
)


def is_wait_command(cmd: str) -> bool:
    text = cmd.strip()
    if not text or POLL.match(text):
        return True
    if re.fullmatch(r"(?:sleep\s+[\d.]+|true|:|printf\s+'')\s*;?", text):
        return True
    return bool(re.match(r"^sleep\s+[\d.]+\s*[|;&]", text))


def load_steps(path: Path) -> list[dict]:
    rows = list(csv.DictReader(path.open(encoding="utf-8-sig")))
    for row in rows:
        for key in ("prompt", "completion", "cached", "obs_chars", "action_chars",
                    "step", "total_steps"):
            row[key] = int(row[key] or 0)
    return rows


def by_trial(rows: list[dict]) -> dict[str, list[dict]]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[row["trial"]].append(row)
    for steps in groups.values():
        steps.sort(key=lambda r: r["step"])
    return groups


def calibrate(groups: dict[str, list[dict]], trials: list[str]) -> float:
    """Solve chars/token so the volume model reproduces the observed input."""
    actual = sum(r["prompt"] for t in trials for r in groups[t])
    fixed = sum(groups[t][0]["prompt"] * len(groups[t]) for t in trials)
    chars = sum(r["obs_chars"] + r["action_chars"] for t in trials for r in groups[t])
    repeats = sum(
        (r["obs_chars"] + r["action_chars"]) * (r["total_steps"] - r["step"])
        for t in trials for r in groups[t]
    )
    if actual <= fixed or chars <= 0:
        return 2.92
    return (chars + repeats) / (actual - fixed)


def keep_without_wait_run(steps: list[dict]) -> list[dict]:
    """Drop the interior of a wait run but keep its last step.

    The final step of a run is where the command's result arrives; deleting it
    would remove information the agent actually needed.
    """
    kept: list[dict] = []
    index = 0
    while index < len(steps):
        if not is_wait_command(steps[index]["cmd"]):
            kept.append(steps[index])
            index += 1
            continue
        end = index
        while end + 1 < len(steps) and is_wait_command(steps[end + 1]["cmd"]):
            end += 1
        kept.append(steps[end])
        index = end + 1
    return kept


def predict(groups: dict[str, list[dict]], trials: list[str], d: float,
            obs_keep: float = 1.0, drop_wait: bool = False) -> float:
    total = 0.0
    for trial in trials:
        steps = groups[trial]
        kept = keep_without_wait_run(steps) if drop_wait else list(steps)
        n = len(kept)
        total += steps[0]["prompt"] * n
        for index, row in enumerate(kept):
            content = (row["obs_chars"] * obs_keep + row["action_chars"]) / d
            total += content * (n - 1 - index) + content
    return total


def load_slim_class():
    """Lift the real slim methods out of the source (harbor is not installed)."""
    tree = ast.parse(SRC.read_text(encoding="utf-8"))
    cls = next(n for n in tree.body
               if isinstance(n, ast.ClassDef) and n.name == "Terminus2")
    wanted = {"_slim_text", "_select_output", "_is_noise_line",
              "_has_novel_line", "_take_head_lines", "_take_tail_lines"}
    body = []
    for node in cls.body:
        name = getattr(node, "name", None)
        if isinstance(node, ast.Assign):
            targets = {t.id for t in node.targets if isinstance(t, ast.Name)}
            if targets & {"_NOISE_PREFIXES", "_NOISE_RE", "_ERROR_LINE_RE"}:
                body.append(node)
        elif isinstance(node, ast.FunctionDef) and name in wanted:
            body.append(node)
    namespace = {"re": re}
    exec(compile(ast.Module(body=body, type_ignores=[]), str(SRC), "exec"), namespace)
    obj = type("Slim", (), namespace)()
    obj.options = SimpleNamespace(obs_keep_last_lines=3, obs_budget_bytes=8192)
    return obj


def measure_slim_ratio() -> tuple[float, int, int]:
    """Replay real observations: how much text survives dedupe + noise filter."""
    paths = sorted(glob.glob(str(ROOT / TRACE_GLOB)))
    if not paths:
        return 0.0, 0, 0
    slim = load_slim_class()
    before = after = 0
    for path in paths:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        previous = ""
        for step in data.get("steps") or []:
            if not step.get("metrics"):
                continue
            text = "".join(
                (r.get("content") or "")
                for r in (step.get("observation") or {}).get("results") or []
            )
            if not text:
                continue
            before += len(text)
            if slim._has_novel_line(text, previous):
                after += len(slim._slim_text(text, previous))
            previous = text
    return (after / before if before else 0.0), before, len(paths)


def cost(input_tokens: float, output_tokens: float, cache_ratio: float) -> float:
    hit = input_tokens * cache_ratio
    miss = input_tokens - hit
    return (hit * PRICE_CACHE_HIT + miss * PRICE_INPUT
            + output_tokens * PRICE_OUTPUT) / 1e6


def main() -> int:
    if not CSV_PATH.exists():
        print(f"missing {CSV_PATH}", file=sys.stderr)
        return 2
    rows = load_steps(CSV_PATH)
    groups = by_trial(rows)
    trials = sorted(groups)
    half = len(trials) // 2
    train, test = trials[:half], trials[half:]

    d_train = calibrate(groups, train)
    train_actual = sum(r["prompt"] for t in train for r in groups[t])
    train_pred = predict(groups, train, d_train)
    test_actual = sum(r["prompt"] for t in test for r in groups[t])
    test_pred = predict(groups, test, d_train)

    print("== 模拟器自检（一半标定，一半预测）==")
    print(f"chars/token      : {d_train:.2f}")
    print(f"train 误差       : {(train_pred / train_actual - 1) * 100:+.1f}%")
    print(f"holdout 误差     : {(test_pred / test_actual - 1) * 100:+.1f}%")

    actual_in = sum(r["prompt"] for r in rows)
    actual_out = sum(r["completion"] for r in rows)
    cache_ratio = sum(min(r["cached"], r["prompt"]) for r in rows) / actual_in
    print(f"\n全库 baseline    : 输入 {actual_in/1e6:.1f}M 输出 {actual_out/1e6:.1f}M"
          f" cache {cache_ratio*100:.1f}%")

    ratio, chars, n_trace = measure_slim_ratio()
    if n_trace:
        print(f"实测瘦身比       : {ratio:.2f}（{n_trace} 条轨迹 / {chars/1e6:.2f}M 字符）")
    else:
        ratio = 0.75
        print("实测瘦身比       : 无本地轨迹，回退 0.75")

    model_base = predict(groups, trials, d_train)
    print("\n== 策略对比（全库 261 trial / 7,046 步）==")
    header = f"{'策略':34s}{'输入M':>8}{'总M':>8}{'降幅':>7}{'成本':>7}"
    print(header)
    base_cost = cost(actual_in, actual_out, cache_ratio)
    plans = [
        ("S0 现状（模型基线 %.1fM）" % (model_base / 1e6), 1.0, False, actual_out),
        ("S1 瘦身（实测比）", ratio, False, actual_out),
        ("S2 调度（删等待步）", 1.0, True, actual_out * 0.963),
        ("S1 + S2", ratio, True, actual_out * 0.963),
    ]
    for name, keep, drop, out in plans:
        value = predict(groups, trials, d_train, keep, drop)
        total = value + out
        base_total = model_base + actual_out
        change = 1 - total / base_total
        print(f"{name:34s}{value/1e6:8.1f}{total/1e6:8.1f}"
              f"{change*100:6.1f}%{cost(value, out, cache_ratio):7.1f}")
    print(f"\n基线成本 {base_cost:.1f}（旧常数，cache {cache_ratio*100:.0f}%）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
