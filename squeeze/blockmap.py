"""LLM block map: group atoms into editable blocks, assign a layer, then audit by program.

LLM decides semantic grouping/layer/purpose; program checks atom coverage, disjointness,
layer enum, protected homogeneity and hard couplings, then adds features and a map hash.
Anchors: docs/Harness分层切块与分层优先级指标_设计v3_20261221.md §3.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

from squeeze import elements, llm, prep
from squeeze.v3util import StageError, ask_valid

_SYSTEM_MAP = """你在把一个 coding agent harness 切成「块」，并给每块指定一个主层。只依据给出的原子和源码，不要编造。
你会拿到：索引摘要；本分块可用的原子清单（id、kind、路径、行范围、K、程序层提示、是否保护）；带真实行号的源码。
规则：
1. 只能使用清单里的原子 id；本分块每个原子必须恰好属于一个块。
2. 块 = 能独立理解、独立修改的最小功能单元。强耦合的原子放同一块（例如工具实现和它的说明文本）。
3. 层只能取：L0 入口与配置、L1 控制流与编排、L2 提示词与上下文、L3 工具与动作面、L4 模型调用、L5 环境与仓库操作、L6 状态与辅助。层提示只是程序按路径猜的，可以改，但 purpose 里要写理由。
4. 标了 protected=true 的原子只能和其他保护原子放同一块，不能和非保护原子混；保护块不会被压缩。
5. purpose 用一句话说清这块负责什么。
只输出 JSON：
{"blocks":[{"name":"...","layer":"L2","purpose":"...","atoms":["a001","a002"]}]}"""


def _atom_rows(atoms: list[dict]) -> str:
    rows = ["原子清单（id | kind | path | 行 | K | 层提示 | protected | symbol）"]
    for a in atoms:
        ranges = ",".join(f"{x}-{y}" for x, y in a["ranges"])
        rows.append(
            f"- {a['id']} | {a['kind']} | {a['path']} | {ranges} | {a['k_lines_nb']} | "
            f"{a['layer_hint']} | {'yes' if a['protected'] else 'no'} | {a['symbol']}"
        )
    return "\n".join(rows)


def _chunk_validate(atom_ids: set[str], protected_ids: set[str], groups: list[list[str]]):
    def validate(data: dict) -> list[str]:
        errs: list[str] = []
        if not isinstance(data, dict):
            return ["顶层不是 JSON 对象"]
        blocks = data.get("blocks")
        if not isinstance(blocks, list) or not blocks:
            return ["blocks 必须是非空数组"]
        seen: set[str] = set()
        block_of: dict[str, int] = {}
        for i, b in enumerate(blocks):
            if not isinstance(b, dict):
                errs.append(f"blocks[{i}] 不是对象")
                continue
            if not str(b.get("name") or "").strip():
                errs.append(f"blocks[{i}] 缺 name")
            layer = str(b.get("layer") or "").strip().upper()
            if layer not in elements.LAYERS:
                errs.append(f"blocks[{i}].layer 必须是 L0..L6，收到 {layer or '空'}")
            ids = b.get("atoms")
            if not isinstance(ids, list) or not ids:
                errs.append(f"blocks[{i}] 缺非空 atoms 数组")
                continue
            clean = [str(x).strip() for x in ids if str(x).strip()]
            prot = [x in protected_ids for x in clean if x in atom_ids]
            if prot and any(prot) and not all(prot):
                errs.append(f"blocks[{i}] 混放了保护原子与非保护原子")
            for x in clean:
                if x not in atom_ids:
                    errs.append(f"blocks[{i}].atoms 含不在本分块清单的原子: {x}")
                elif x in seen:
                    errs.append(f"原子被多个块重复认领: {x}")
                else:
                    seen.add(x)
                    block_of[x] = i
        missing = sorted(atom_ids - seen)
        if missing:
            errs.append(f"以下原子未被任何块覆盖（每个原子必须恰好属于一块）: {', '.join(missing[:12])}")
        for g in groups:
            idxs = {block_of.get(x) for x in g if x in atom_ids}
            if len(idxs) > 1:
                errs.append(f"硬耦合组被拆到多个块: {g}")
        return errs

    return validate


def _block_text(atom_ids: list[str], by_id: dict[str, dict], sources: dict[str, str]) -> str:
    return "\n".join(elements.atom_text(by_id[x], sources) for x in atom_ids if x in by_id)


def _name_set(atom_ids: list[str], by_id: dict[str, dict]) -> set[str]:
    names: set[str] = set()
    for x in atom_ids:
        a = by_id.get(x)
        if not a:
            continue
        leaf = a["symbol"].rsplit(".", 1)[-1]
        if len(leaf) >= 4 and leaf not in elements.GENERIC_NAMES and not leaf.startswith("<"):
            names.add(leaf)
    return names


def _features(blocks: list[dict], by_id: dict[str, dict], sources: dict[str, str]) -> list[dict]:
    texts = {b["id"]: _block_text(b["atom_ids"], by_id, sources) for b in blocks}
    names = {b["id"]: _name_set(b["atom_ids"], by_id) for b in blocks}
    mentions = {b["id"]: 0 for b in blocks}
    ref_blocks = {b["id"]: 0 for b in blocks}
    edges: list[dict] = []
    for src in blocks:
        if not names[src["id"]]:
            continue
        for dst in blocks:
            if src["id"] == dst["id"]:
                continue
            pattern = "|".join(rf"\b{re.escape(n)}\b" for n in sorted(names[src["id"]]))
            cnt = len(re.findall(pattern, texts[dst["id"]]))
            if cnt:
                mentions[src["id"]] += cnt
                ref_blocks[src["id"]] += 1
                edges.append({
                    "from": dst["id"], "to": src["id"], "kind": "static_mention", "count": cnt,
                })
    for b in blocks:
        atoms = [by_id[x] for x in b["atom_ids"] if x in by_id]
        b["features"] = {
            "k_lines_nb": sum(a["k_lines_nb"] for a in atoms),
            "chars": sum(a["chars"] for a in atoms),
            "visible_chars": sum(a["visible_chars"] for a in atoms),
            "visible_tokens_est": sum(a["visible_tokens_est"] for a in atoms),
            "atom_count": len(atoms),
            "static_ref_blocks": ref_blocks[b["id"]],
            "static_mentions": mentions[b["id"]],
        }
    return edges


def _map_hash(atoms: list[dict], blocks: list[dict], edges: list[dict], hard_groups: list[list[str]]) -> str:
    payload = {
        "atoms": [
            {k: a[k] for k in ("id", "kind", "path", "symbol", "ranges", "k_lines_nb", "protected")}
            for a in atoms
        ],
        "blocks": [
            {
                "id": b["id"], "name": b["name"], "layer": b["layer"],
                "atom_ids": b["atom_ids"], "features": b["features"],
            }
            for b in blocks
        ],
        "edges": edges,
        "hard_groups": hard_groups,
    }
    blob = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def build(
    client: llm.Client,
    sources: dict[str, str],
    index: dict,
    chunks: list[dict],
    elements_data: dict,
    raw_dir: Path,
) -> dict:
    """Group atoms into layered blocks via LLM; returns the audited map with hash."""
    atoms: list[dict] = elements_data["atoms"]
    by_id = {a["id"]: a for a in atoms}
    hard_groups: list[list[str]] = elements_data["hard_groups"]

    atom_chunk: dict[str, str] = {}
    for ch in chunks:
        for f in ch.get("files", []):
            atom_chunk.setdefault(f, ch["id"])
    chunk_atoms: dict[str, list[dict]] = defaultdict(list)
    for a in atoms:
        cid = atom_chunk.get(a["path"])
        if cid:
            chunk_atoms[cid].append(a)
    assigned = {x["id"] for lst in chunk_atoms.values() for x in lst}
    orphan_atoms = [a["id"] for a in atoms if a["id"] not in assigned]

    brief = prep.brief_index(index)
    blocks: list[dict] = []
    failed_chunks: list[dict] = []
    for ch in chunks:
        ch_atoms = chunk_atoms.get(ch["id"]) or []
        if not ch_atoms:
            continue
        ids = {a["id"] for a in ch_atoms}
        prot_ids = {a["id"] for a in ch_atoms if a["protected"]}
        groups = [g for g in hard_groups if set(g) & ids]
        user = (
            brief
            + "\n\n"
            + _atom_rows(ch_atoms)
            + "\n\n源码分块：\n"
            + prep.render_chunk(ch, sources)
            + "\n\n请按规则输出 blocks JSON。"
        )
        validate = _chunk_validate(ids, prot_ids, groups)
        try:
            data = ask_valid(
                client, _SYSTEM_MAP, user, tag=f"map-{ch['id']}", raw_dir=raw_dir,
                stage="hmap", validate=validate, max_tokens=12000,
            )
        except StageError as exc:
            failed_chunks.append({"chunk": ch["id"], "error": str(exc)})
            continue
        for b in data.get("blocks", []):
            blocks.append({
                "name": str(b.get("name") or "").strip(),
                "layer": str(b.get("layer") or "").strip().upper(),
                "purpose": str(b.get("purpose") or "").strip(),
                "atom_ids": [str(x).strip() for x in b.get("atoms") or [] if str(x).strip()],
            })

    for i, b in enumerate(blocks, 1):
        b["id"] = f"B{i:02d}"
    edges = _features(blocks, by_id, sources)

    covered: set[str] = {x for b in blocks for x in b["atom_ids"] if x in by_id}
    uncovered = sorted(a["id"] for a in atoms if a["id"] not in covered)
    uncovered.extend(x for x in orphan_atoms if x not in uncovered and x not in covered)

    for b in blocks:
        atom_objs = [by_id[x] for x in b["atom_ids"] if x in by_id]
        b["protected"] = bool(atom_objs) and all(a["protected"] for a in atom_objs)
        b["status"] = "protected" if b["protected"] else "candidate"
        layer = b["layer"] if b["layer"] in elements.LAYERS else "L6"
        b["layer_name"] = elements.LAYERS.get(layer, "")

    block_of = {x: b["id"] for b in blocks for x in b["atom_ids"]}
    violated = [g for g in hard_groups if len({block_of.get(x) for x in g}) > 1]
    k_total = sum(a["k_lines_nb"] for a in atoms)
    k_blocks = sum(b["features"]["k_lines_nb"] for b in blocks)
    k_uncovered = sum(by_id[x]["k_lines_nb"] for x in uncovered if x in by_id)
    audit = {
        "atoms_total": len(atoms),
        "atoms_covered": len(covered),
        "uncovered_atoms": uncovered,
        "blocks_total": len(blocks),
        "protected_blocks": sum(1 for b in blocks if b["status"] == "protected"),
        "hard_groups_total": len(hard_groups),
        "hard_groups_violated": violated,
        "coverage_ok": not uncovered and not violated,
        "k_total": k_total,
        "k_in_blocks": k_blocks,
        "k_uncovered": k_uncovered,
        "accounting_ok": k_total == k_blocks + k_uncovered,
        "failed_chunks": failed_chunks,
    }
    map_hash = _map_hash(atoms, blocks, edges, hard_groups)
    return {
        "schema": "harness_map_v3",
        "layers": [{"id": k, "name": v} for k, v in elements.LAYERS.items()],
        "atoms": atoms,
        "hard_groups": hard_groups,
        "blocks": blocks,
        "edges": edges,
        "audit": audit,
        "map_hash": map_hash,
    }


def markdown(data: dict) -> str:
    lines = [
        "# Harness Map v3（块 × 层）", "",
        f"- map_hash: `{data.get('map_hash', '')}`",
        f"- 原子 {data['audit']['atoms_total']}，块 {data['audit']['blocks_total']}，"
        f"未覆盖原子 {len(data['audit']['uncovered_atoms'])}，覆盖检查 "
        f"{'通过' if data['audit']['coverage_ok'] else '未通过'}",
        "",
        "| 块 | 层 | 名称 | 原子数 | K | 可见 token 估 | 静态引用块数 | 状态 | 用途 |",
        "|---|---|---|---:|---:|---:|---:|---|---|",
    ]
    for b in data["blocks"]:
        f = b["features"]
        lines.append(
            f"| {b['id']} | {b['layer']} {b.get('layer_name', '')} | {b['name']} | "
            f"{f['atom_count']} | {f['k_lines_nb']} | {f['visible_tokens_est']} | "
            f"{f['static_ref_blocks']} | {b['status']} | {b['purpose']} |"
        )
    if data["audit"]["uncovered_atoms"]:
        lines += ["", "## 未覆盖原子", ", ".join(data["audit"]["uncovered_atoms"])]
    if data["audit"]["hard_groups_violated"]:
        lines += ["", "## 硬耦合违规", str(data["audit"]["hard_groups_violated"])]
    return "\n".join(lines) + "\n"
