"""LLM per-block token cost estimate: total tokens per task attributable to each block.

LLM gives one number per candidate block (tokens_per_task) plus basis, no call-count field; the
program validates ids and turns it into a share used by score as t_hat. Estimates enter V only.
Anchors: docs/提示词压缩与块间相关定理_草案_20261222.md §1; 2026-12-22 chat decision.
"""

from __future__ import annotations

from pathlib import Path

from squeeze import elements, llm
from squeeze.v3util import ask_valid

_SYSTEM_COST = """你在估计一个 coding agent harness 里每个块「每道题平均花掉多少 token」（输入+输出合计）。只依据给出的块信息和源码摘录，不要编造块。
口径：
- tokens_per_task = 该块每道题平均带来的总 token 数：包括它的提示词/模板每次随请求发送、工具说明和参数说明每次随请求发送、该块发起的模型调用输入与输出、该块导致的多余调用。
- 只算模型请求 token，不算本地代码执行；不要输出调用次数，只给 token 总数（整数）。
- 估不准就给保守的 0，并在 basis 里写原因；全部块合计不应明显超过该题平均总 token（若给出基线）。
- basis 一句话说清依据（例如「工具说明约 600 字，每次请求都带，每题约 40 次请求」）。
只输出 JSON：
{"costs":[{"block_id":"B01","tokens_per_task":1200,"basis":"..."}]}"""


def _block_rows(map_data: dict, sources: dict[str, str]) -> str:
    atoms = {a["id"]: a for a in map_data.get("atoms", [])}
    rows = ["候选块（id | 层 | 名称 | K 行 | 可见 token 估算 | 符号 | 源码摘录）"]
    for b in map_data.get("blocks", []):
        if b.get("status") != "candidate" or b.get("layer") == "L0":
            continue
        atom_objs = [atoms[x] for x in b.get("atom_ids", []) if x in atoms]
        syms = ", ".join(f"{a['path']}:{a['symbol']}" for a in atom_objs)[:200]
        excerpt = elements.atom_text(atom_objs[0], sources)[:600] if atom_objs else ""
        excerpt = " ".join(excerpt.split())[:500]
        f = b.get("features", {})
        rows.append(
            f"- {b.get('id')} | {b.get('layer')} | {b.get('name', '')[:60]} | K={f.get('k_lines_nb', 0)} | "
            f"vis_tok={f.get('visible_tokens_est', 0)} | {syms} | {excerpt}"
        )
    return "\n".join(rows)


def _validator(candidate_ids: set[str]):
    def validate(data: dict) -> list[str]:
        errs: list[str] = []
        if not isinstance(data, dict):
            return ["顶层不是 JSON 对象"]
        costs = data.get("costs")
        if not isinstance(costs, list) or not costs:
            return ["costs 必须是非空数组"]
        seen: set[str] = set()
        for i, c in enumerate(costs):
            if not isinstance(c, dict):
                errs.append(f"costs[{i}] 不是对象")
                continue
            bid = str(c.get("block_id") or "").strip()
            if bid not in candidate_ids:
                errs.append(f"costs[{i}].block_id 不在候选块里: {bid}")
                continue
            if bid in seen:
                errs.append(f"块重复: {bid}")
                continue
            seen.add(bid)
            try:
                v = float(c.get("tokens_per_task"))
            except (TypeError, ValueError):
                errs.append(f"costs[{i}].tokens_per_task 必须是数字")
                continue
            if v < 0:
                errs.append(f"costs[{i}].tokens_per_task 不能为负")
        missing = sorted(candidate_ids - seen)
        if missing:
            errs.append(f"以下候选块缺 token 估计: {', '.join(missing[:12])}")
        return errs

    return validate


def build(
    client: llm.Client,
    map_data: dict,
    sources: dict[str, str],
    raw_dir: Path,
    baseline_tokens: float | None = None,
) -> dict:
    """Ask the model for per-block tokens_per_task and return the validated cost-estimate json."""
    blocks = [
        b for b in map_data.get("blocks", [])
        if b.get("status") == "candidate" and b.get("layer") != "L0"
    ]
    candidate_ids = {str(b["id"]) for b in blocks}
    if not candidate_ids:
        return {"schema": "cost_est_v1", "map_hash": str(map_data.get("map_hash") or ""),
                "normalization": "pool_share", "baseline_tokens": baseline_tokens,
                "total_tokens_per_task": 0.0, "costs": {}, "params": {"notes": "no candidate blocks"}}
    user = _block_rows(map_data, sources)
    if baseline_tokens and baseline_tokens > 0:
        user += f"\n\n实测基线：该 harness 每道题平均总 token 约 {int(baseline_tokens)}（输入+输出）。"
    user += "\n\n请按规则输出 costs JSON。"
    data = ask_valid(
        client, _SYSTEM_COST, user, tag="cost-est", raw_dir=raw_dir, stage="cost",
        validate=_validator(candidate_ids), max_tokens=6000,
    )
    return _finalize(data, baseline_tokens, map_hash=str(map_data.get("map_hash") or ""))


def _finalize(data: dict, baseline_tokens: float | None, map_hash: str = "") -> dict:
    """Turn raw LLM costs into {block_id: tokens_per_task/share}; baseline normalizes else pool share."""
    vals: dict[str, dict] = {}
    for c in data.get("costs", []):
        bid = str(c.get("block_id") or "").strip()
        vals[bid] = {
            "tokens_per_task": float(c.get("tokens_per_task") or 0),
            "basis": str(c.get("basis") or "").strip()[:200],
        }
    total = sum(v["tokens_per_task"] for v in vals.values())
    norm = "baseline" if baseline_tokens and baseline_tokens > 0 else "pool_share"
    for v in vals.values():
        raw_share = (v["tokens_per_task"] / float(baseline_tokens)) if norm == "baseline" \
            else ((v["tokens_per_task"] / total) if total > 0 else 0.0)
        v["share"] = round(max(0.0, min(1.0, raw_share)), 6)
    return {
        "schema": "cost_est_v1",
        "map_hash": str(map_hash or ""),
        "normalization": norm,
        "baseline_tokens": baseline_tokens,
        "total_tokens_per_task": round(total, 1),
        "costs": vals,
        "params": {"field": "tokens_per_task", "source": "llm_est", "note": "enters V only; never raises gamma"},
    }
