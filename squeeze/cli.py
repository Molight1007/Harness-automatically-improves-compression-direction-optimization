"""Command line for the compression/optimization agent (v3 four-stage flow).

    python -m squeeze scan     <agent_dir> --out <run_dir>   # legacy static scan, no model
    python -m squeeze map      <agent_dir> --out <run_dir>   # S0: scope + harness map/workflow
    python -m squeeze audit    <agent_dir> --out <run_dir>   # S0+S1: + useless functions
    python -m squeeze findings <agent_dir> --out <run_dir>   # S0+S1+S2: + low-efficiency findings
    python -m squeeze compress <agent_dir> --out <run_dir>   # S0..S4: solve + apply (low gates)
    python -m squeeze block run --candidate <dir> --out <dir> # one-shot block: full S0..S4 on a copy, writes block.json
    python -m squeeze block posthoc --host hgm --run-dir R --out D # extract host's final agent, then run the block
    python -m squeeze report   <run_dir>
    python -m squeeze restore  <agent_dir> --backup <run_dir>/backup

map/audit/findings are read-only (no source edits). compress snapshots before editing; a failed
proposal rolls back alone and a failed final static check restores the whole tree. The model's diff
is normalized by programs before writing; one failed attempt is retried with feedback. Gates block
clear bugs and reject task/repo-specific hardcoding; an LLM review gate rejects changes that
reduce what the solving model can see or break live workflow steps. Evaluation decides later
whether a change is worth keeping. block run copies the candidate into <out>/worktree and runs
compress there (candidate dir untouched); it maps the outcome to compressed/unchanged/error.
Anchors: docs/squeeze-v3-design.md, docs/squeeze-block-design.md.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from squeeze import audit as audit_mod
from squeeze import blockmap, budget, costmap, elements, gates, harnessmap, impl as impl_mod, ledger, llm, normalize, patch, prep, promptrules, review, rewrite, solve
from squeeze import score as scoring
from squeeze import v3util, verify
from squeeze import graph as depgraph
from squeeze import k as kmod
from squeeze import probe


def _client() -> llm.Client | None:
    try:
        return llm.Client()
    except llm.LLMError as exc:
        print(f"model unavailable: {exc}", file=sys.stderr)
        return None


def _prepare(root: Path, out: Path, entries: list[str], max_chars: int):
    try:
        sources, excluded = prep.collect_scope(root)
    except Exception as exc:  # noqa: BLE001
        print(f"cannot read tree: {exc}", file=sys.stderr)
        return None
    if "coding_agent.py" not in sources:
        print("coding_agent.py not found in agent_dir", file=sys.stderr)
        return None
    missing = [e for e in entries if e not in sources]
    if missing:
        print(f"entry not found: {missing}", file=sys.stderr)
        return None
    out.mkdir(parents=True, exist_ok=True)
    index = prep.build_index(sources, entries, tests=prep.collect_tests(root))
    chunks = prep.make_chunks(index, sources, max_chars)
    prep.assert_coverage(chunks, sources)
    v3util.save_json(out / "00_excluded.json", excluded)
    v3util.save_json(out / "00_index.json", index)
    v3util.save_json(out / "00_chunks.json", {
        "max_chars": max_chars, "coverage_ok": True,
        "chunk_count": len(chunks), "chunks": chunks,
    })
    print(
        f"stage prep: {len(sources)} program files (excluded {len(excluded)}), "
        f"{len(chunks)} chunks, k_lines_nb={kmod.measure(sources)['k_lines_nb']}"
    )
    return sources, excluded, index, chunks


def _stage_s0(client, sources, index, chunks, out, raw_dir):
    data = harnessmap.build(client, sources, index, chunks, raw_dir)
    v3util.save_json(out / "00_harness_map.json", data)
    (out / "00_harness_map.md").write_text(harnessmap.markdown(data), encoding="utf-8")
    print(f"stage S0: {len(data['functions'])} functions, {len(data['workflow'])} workflow steps")
    return data


def _stage_s1(client, sources, s0, chunks, out, raw_dir, entries: list[str] | None = None):
    data = audit_mod.build(client, s0, chunks, sources, raw_dir, entries=entries)
    v3util.save_json(out / "01_function_audit.json", data)
    (out / "01_function_audit.md").write_text(audit_mod.markdown(data), encoding="utf-8")
    print(f"stage S1: {len(data['useless'])} useless function(s)")
    return data


def _stage_s2(client, sources, s1, out, raw_dir, s0=None):
    data = impl_mod.build(client, s1, sources, raw_dir, harness_map=s0)
    v3util.save_json(out / "02_impl_findings.json", data)
    (out / "02_impl_findings.md").write_text(impl_mod.markdown(data), encoding="utf-8")
    scores = data.get("function_scores") or {}
    if scores:
        v3util.save_json(out / "02_impl_scores.json", scores)
    dist: dict[str, int] = {}
    for v in scores.values():
        key = str(v.get("impl_score"))
        dist[key] = dist.get(key, 0) + 1
    print(
        f"stage S2: {len(scores)} scored function(s), "
        f"{len(data['inefficiencies'])} inefficiency finding(s), score_dist={dict(sorted(dist.items()))}"
    )
    return data


def _stage_s3(client, sources, s1, s2, out, raw_dir, hints, residuals=None):
    data = solve.build(client, s1, s2, sources, raw_dir, hints=hints, residuals=residuals)
    v3util.save_json(out / "03_solutions.json", data)
    (out / "03_solutions.md").write_text(solve.solutions_markdown(data), encoding="utf-8")
    (out / "design_flaws.md").write_text(solve.flaws_markdown(data.get("design_flaws", [])), encoding="utf-8")
    n_res = sum(1 for s in data["solutions"] if str(s.get("problem_id") or "").startswith("R"))
    print(
        f"stage S3: {len(data['solutions'])} solution(s), "
        f"{len(data['design_flaws'])} design flaw(s), {n_res} residual block solution(s)"
    )
    return data


def cmd_scan(args: argparse.Namespace) -> int:
    root = Path(args.agent_dir).resolve()
    sources = {
        p: t for p, t in prep.read_py(root).items()
        if not (p.startswith("tests/") or "/tests/" in p)
    }
    entries = list(args.entry)
    missing = [e for e in entries if e not in sources]
    if missing:
        print(f"entry not found: {missing}", file=sys.stderr)
        return 2
    g = depgraph.build(sources)
    cands = probe.scan(sources, entries, {p: len(t.splitlines()) for p, t in sources.items()})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        "root": str(root), "entries": entries, "files": len(sources),
        "k": kmod.measure(sources), "unresolved_imports": len(g.unresolved),
        "dynamic_dirs": sorted(g.dynamic_dirs),
        "candidates": [c.as_dict() for c in cands],
    }
    v3util.save_json(out / "scan.json", payload)
    print(f"files={len(sources)} candidates={len(cands)} k_lines_nb={payload['k']['k_lines_nb']}")
    return 0


def _read_only(args, last_stage: str) -> int:
    root = Path(args.agent_dir).resolve()
    out = Path(args.out)
    prepared = _prepare(root, out, list(args.entry), args.max_chars)
    if prepared is None:
        return 2
    sources, excluded, index, chunks = prepared
    client = _client()
    if client is None:
        return 3
    raw_dir = out / "raw"
    try:
        s0 = _stage_s0(client, sources, index, chunks, out, raw_dir)
        if last_stage == "s0":
            return 0
        s1 = _stage_s1(client, sources, s0, chunks, out, raw_dir, entries=list(args.entry))
        if last_stage == "s1":
            return 0
        _stage_s2(client, sources, s1, out, raw_dir, s0=s0)
        return 0
    except v3util.StageError as exc:
        print(f"stage failed: {exc}", file=sys.stderr)
        v3util.save_json(out / "result.json", {
            "status": "stage_failed", "error": str(exc), "meter": client.meter.as_dict(),
        })
        return 4
    except Exception as exc:  # noqa: BLE001 - record unexpected failures instead of leaving no result file
        import traceback

        traceback.print_exc()
        v3util.save_json(out / "result.json", {
            "status": "stage_error", "error": f"{type(exc).__name__}: {exc}",
            "meter": client.meter.as_dict(),
        })
        return 4


def cmd_hmap(args: argparse.Namespace) -> int:
    """v3 read-only: atoms -> LLM blocks+layers -> program-audited map (no source edits)."""
    root = Path(args.agent_dir).resolve()
    out = Path(args.out)
    prepared = _prepare(root, out, list(args.entry), args.max_chars)
    if prepared is None:
        return 2
    sources, _excluded, index, chunks = prepared
    client = _client()
    if client is None:
        return 3
    try:
        el = elements.build_elements(sources)
        v3util.save_json(out / "00_elements.json", el)
        data = blockmap.build(client, sources, index, chunks, el, out / "raw")
        v3util.save_json(out / "00_block_map.json", data)
        (out / "00_block_map.md").write_text(blockmap.markdown(data), encoding="utf-8")
    except v3util.StageError as exc:
        print(f"stage failed: {exc}", file=sys.stderr)
        v3util.save_json(out / "result.json", {"status": "stage_failed", "error": str(exc), "meter": client.meter.as_dict()})
        return 4
    except Exception as exc:  # noqa: BLE001 - record failures with the same contract
        v3util.save_json(out / "result.json", {"status": "stage_error", "error": f"{type(exc).__name__}: {exc}",
                                               "meter": client.meter.as_dict()})
        print(f"stage error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 4
    a = data["audit"]
    print(json.dumps({
        "status": "ok", "atoms": a["atoms_total"], "blocks": a["blocks_total"],
        "uncovered": len(a["uncovered_atoms"]), "hard_groups_violated": len(a["hard_groups_violated"]),
        "coverage_ok": a["coverage_ok"], "accounting_ok": a["accounting_ok"],
        "map_hash": data["map_hash"], "meter": client.meter.as_dict(),
    }, ensure_ascii=False))
    return 0 if a["coverage_ok"] else 1


def cmd_cost(args: argparse.Namespace) -> int:
    """v3 read-only: LLM per-block tokens_per_task estimate from a block map (writes 03_cost_est.json)."""
    root = Path(args.agent_dir).resolve()
    out = Path(args.out)
    map_path = Path(args.map) if args.map else out / "00_block_map.json"
    if not map_path.exists():
        print(f"block map not found: {map_path}", file=sys.stderr)
        return 2
    try:
        map_data = json.loads(map_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"cannot read block map: {exc}", file=sys.stderr)
        return 2
    client = _client()
    if client is None:
        return 3
    sources = {
        p: t for p, t in prep.read_py(root).items()
        if not (p.startswith("tests/") or "/tests/" in p)
    }
    try:
        data = costmap.build(
            client, map_data, sources, out / "raw", baseline_tokens=args.baseline_tokens,
        )
        v3util.save_json(out / "03_cost_est.json", data)
    except v3util.StageError as exc:
        print(f"stage failed: {exc}", file=sys.stderr)
        v3util.save_json(out / "result.json", {"status": "stage_failed", "error": str(exc), "meter": client.meter.as_dict()})
        return 4
    except Exception as exc:  # noqa: BLE001 - record failures with the same contract
        v3util.save_json(out / "result.json", {"status": "stage_error", "error": f"{type(exc).__name__}: {exc}",
                                               "meter": client.meter.as_dict()})
        print(f"stage error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 4
    print(json.dumps({
        "status": "ok", "blocks": len(data["costs"]), "total_tokens_per_task": data["total_tokens_per_task"],
        "normalization": data["normalization"], "meter": client.meter.as_dict(),
    }, ensure_ascii=False))
    return 0


def cmd_score(args: argparse.Namespace) -> int:
    """v3 read-only: layer-aware priority scoring from a block map (no model call)."""
    root = Path(args.agent_dir).resolve()
    out = Path(args.out)
    map_path = Path(args.map) if args.map else out / "00_block_map.json"
    if not map_path.exists():
        print(f"block map not found: {map_path}", file=sys.stderr)
        return 2
    try:
        map_data = json.loads(map_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        print(f"cannot read block map: {exc}", file=sys.stderr)
        return 2
    audit_data = None
    audit_path = Path(args.audit) if args.audit else out / "01_function_audit.json"
    if args.audit and not audit_path.exists():
        print(f"audit json not found: {audit_path}", file=sys.stderr)
        return 2
    if audit_path.exists():
        audit_data = json.loads(audit_path.read_text(encoding="utf-8"))
    findings = None
    findings_path = Path(args.findings) if args.findings else out / "02_impl_findings.json"
    if args.findings and not findings_path.exists():
        print(f"findings json not found: {findings_path}", file=sys.stderr)
        return 2
    if findings_path.exists():
        findings = json.loads(findings_path.read_text(encoding="utf-8"))
    baselines = {
        "k": args.baseline_k, "tokens": args.baseline_tokens, "seconds": args.baseline_seconds,
    }
    hard_ids = None
    if getattr(args, "entry", None):
        idx = prep.build_index(prep.read_py(root), list(args.entry))
        hard_ids = budget.hard_evidence(map_data, idx)
    gains = None
    if getattr(args, "gains", None):
        gains_path = Path(args.gains)
        if not gains_path.exists():
            print(f"gains json not found: {gains_path}", file=sys.stderr)
            return 2
        try:
            gains = json.loads(gains_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"cannot read gains json: {exc}", file=sys.stderr)
            return 2
    costs = None
    costs_path = Path(args.costs) if getattr(args, "costs", None) else out / "03_cost_est.json"
    if getattr(args, "costs", None) and not costs_path.exists():
        print(f"costs json not found: {costs_path}", file=sys.stderr)
        return 2
    if costs_path.exists():
        try:
            cj = json.loads(costs_path.read_text(encoding="utf-8"))
            if isinstance(cj, dict) and cj.get("map_hash") and cj.get("map_hash") != map_data.get("map_hash"):
                print("costs json map_hash mismatch; ignored", file=sys.stderr)
                cj = {}
            costs = cj.get("costs") if isinstance(cj, dict) else None
        except (OSError, json.JSONDecodeError) as exc:
            print(f"cannot read costs json: {exc}", file=sys.stderr)
            return 2
    metrics = None
    if getattr(args, "metrics", None):
        mpath_arg = Path(args.metrics)
        if not mpath_arg.exists():
            print(f"metrics json not found: {mpath_arg}", file=sys.stderr)
            return 2
        try:
            metrics = json.loads(mpath_arg.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            print(f"cannot read metrics json: {exc}", file=sys.stderr)
            return 2
    if gains is None and map_data is not None:
        spath = out / "03_solutions.json"
        if spath.exists():
            try:
                sj = json.loads(spath.read_text(encoding="utf-8"))
                if isinstance(sj, dict):
                    gains = budget.gains_from_solutions(map_data, sj.get("solutions") or [])
            except (OSError, json.JSONDecodeError):
                gains = None
    data = scoring.build_priority(
        map_data, root=root, baselines=baselines, audit=audit_data, findings=findings,
        goal=args.goal, alpha=args.alpha, gains=gains, hard_ids=hard_ids, costs=costs,
        metrics=metrics,
    )
    v3util.save_json(out / "05_priority.json", data)
    (out / "05_priority.md").write_text(scoring.markdown(data), encoding="utf-8")
    print(json.dumps({
        "status": "ok", "goal": args.goal, "alpha": data["params"]["alpha"],
        "issues": len(data.get("issues", [])), "candidates": len(data["candidates"]),
        "unassessed": len(data.get("unassessed", [])), "excluded": len(data["excluded"]),
        "priority_hash": data["freeze"]["priority_hash"], "normalization": data["params"]["normalization"],
    }, ensure_ascii=False))
    return 0


def cmd_map(args: argparse.Namespace) -> int:
    return _read_only(args, "s0")


def cmd_audit(args: argparse.Namespace) -> int:
    return _read_only(args, "s1")


def cmd_findings(args: argparse.Namespace) -> int:
    return _read_only(args, "s2")


def _restore_py(root: Path, before: dict[str, str]) -> None:
    after = prep.read_py(root)
    for p in set(after) - set(before):
        try:
            (root / p).unlink()
        except FileNotFoundError:
            pass
    for p, text in before.items():
        target = root / p
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists() or target.read_text(encoding="utf-8") != text:
            target.write_text(text, encoding="utf-8")


def _apply_one(
    root: Path, out: Path, client: llm.Client, sol: dict, idx: int,
    excluded_paths: set[str], problem: dict | None = None,
    behavior_base: dict | None = None,
) -> dict:
    sol = dict(sol)
    targets = [gates.normalize_target(t) for t in sol.get("targets", [])]
    res = {
        "problem_id": sol.get("problem_id", ""), "type": sol.get("type", ""),
        "targets": targets, "applied": False, "reason": "",
        "changed_files": [], "new_files": [], "attempts": 0,
        "normalized": [], "warnings": [], "target_spans": [], "delta_k": 0,
        "generalization": str(sol.get("generalization") or ""), "review": {},
        "signature_changes": [], "behavior_tests": {},
    }
    if not targets:
        res["reason"] = "方案没有 targets"
        return res
    sources_now = {
        p: t for p, t in prep.read_py(root).items()
        if not (p.startswith("tests/") or "/tests/" in p)
    }
    k_before = kmod.measure(sources_now)["k_lines_nb"]
    errs = gates.check_protected(targets, excluded_paths, sources_now)
    if errs:
        res["reason"] = "保护门: " + "；".join(errs[:4])
        return res
    targets = gates.refresh_targets(sources_now, targets)
    res["targets"] = targets
    sol["targets"] = targets
    locs = [
        f"{t['path']}:{t['start']}"
        for t in targets
        if not t.get("new") and int(t.get("start") or 0) > 0
    ]
    call_context = v3util.callsite_context(sources_now, locs, max_chars=2500, max_sites=4)
    allowed = {t["path"] for t in targets}
    feedback = ""
    for attempt in (1, 2, 3):
        res["attempts"] = attempt
        try:
            raw = rewrite.propose_diff(
                client, sources_now, sol, feedback=feedback, problem=problem,
                call_context=call_context,
            )
        except llm.LLMError as exc:
            res["reason"] = f"生成 diff 失败: {exc}"
            feedback = ""
            continue
        tag = f"s4-{idx:02d}" if attempt == 1 else f"s4-{idx:02d}-retry" + ("" if attempt == 2 else str(attempt - 1))
        v3util.dump_raw(out / "raw", f"{tag}", raw)
        diff = rewrite.extract_diff_multi(raw)
        (out / "raw").mkdir(parents=True, exist_ok=True)
        if not diff.strip():
            res["reason"] = "模型未返回可用 diff"
            feedback = "上一次没有返回可用的 ```diff 代码块。"
            continue
        (out / "raw" / f"s4-{idx:02d}-a{attempt}.diff").write_text(diff, encoding="utf-8")
        norm = normalize.normalize_diff(diff, sources_now)
        res["normalized"] = norm.report
        if norm.errors:
            res["reason"] = "规范化失败: " + "；".join(norm.errors[:3])
            feedback = res["reason"]
            continue
        extra = norm.paths - allowed
        if extra:
            res["reason"] = f"应用门: diff 触碰 targets 之外文件 {sorted(extra)[:4]}"
            feedback = res["reason"]
            continue
        res["warnings"] = gates.check_hunk_ranges(norm.diff, targets)
        res["target_spans"] = gates.target_spans(sources_now, targets)
        spec_errs = gates.check_specialization(sol, norm.diff)
        if spec_errs:
            res["reason"] = "泛化门: " + "；".join(spec_errs[:3])
            feedback = res["reason"]
            continue
        try:
            rev_ctx = review.build_context(sources_now, {**sources_now, **norm.texts}, targets)
            rev = review.review_change(
                client, sol, norm.diff, out / "raw", f"{idx:02d}-{attempt}",
                problem=problem, context=rev_ctx,
            )
        except v3util.StageError as exc:
            res["reason"] = f"审查门调用失败: {exc}"
            feedback = "审查步骤没有拿到合法结果，请重新给出这份改动。"
            continue
        res["review"] = rev
        if rev["verdict"] != "allow":
            res["reason"] = "审查门: " + (rev["reason"] or "未通过")
            hint = rev.get("suggested_fix") or ""
            feedback = res["reason"] + (("；建议改法：" + hint) if hint and hint.lower() != "none" else "")
            continue
        before_py = prep.read_py(root)
        try:
            normalize.write_texts(root, norm.texts)
        except Exception as exc:  # noqa: BLE001 - restore and retry with feedback
            _restore_py(root, before_py)
            res["reason"] = f"应用门: 写入失败 {exc}"
            feedback = res["reason"]
            continue
        after_py = prep.read_py(root)
        prod_after = {
            p: t for p, t in after_py.items()
            if not (p.startswith("tests/") or "/tests/" in p)
        }

        errs, warns = gates.check_target_changes(before_py, after_py, targets)
        res["warnings"].extend(warns)
        if not errs:
            errs.extend(gates.check_protected_intact(before_py, after_py))
        if not errs:
            perrs = promptrules.check_prompt_changes(before_py, after_py)
            if perrs:
                errs.append("提示词契约门: " + "；".join(perrs[:3]))
        if not errs:
            comp = verify.compile_all(root)
            if not comp.passed:
                errs.append(f"compile 失败: {comp.failed_files[:3]}")
        if not errs:
            imp = verify.import_entry(root, "coding_agent.py")
            if not imp.passed:
                errs.append(f"import 失败: {imp.detail}")
        if not errs:
            ok_tools, why_tools = gates.check_tools_load(root)
            if not ok_tools:
                errs.append(f"工具加载失败: {why_tools}")
        if not errs:
            removed = gates.removed_names(before_py, after_py)
            hits = gates.code_refs(prod_after, removed)
            gone = {p for p in before_py if p not in after_py}
            hits += gates.removed_file_refs(prod_after, gone)
            if hits:
                errs.append("断链门: 被删符号/文件仍有引用 " + "；".join(hits[:3]))
        sig_errs, sig_warns = gates.check_signature_gate(before_py, after_py, targets)
        res["signature_changes"] = gates.signature_changes(before_py, after_py)
        res["warnings"].extend(sig_warns)
        if not errs:
            errs.extend(sig_errs)
        if not errs and behavior_base and behavior_base.get("available"):
            test_res = verify.run_behavior_tests(root)
            res["behavior_tests"] = test_res
            reg = verify.test_regression(behavior_base, test_res)
            if reg:
                errs.append("行为回归门: " + "；".join(reg[:3]))
        if errs:
            _restore_py(root, before_py)
            res["reason"] = "；".join(errs)
            feedback = res["reason"]
            continue

        res["applied"] = True
        res["reason"] = ""
        res["delta_k"] = kmod.measure(prod_after)["k_lines_nb"] - k_before
        res["changed_files"] = sorted(
            {p for p in before_py if after_py.get(p) != before_py[p]} | (set(after_py) - set(before_py))
        )
        res["new_files"] = sorted(set(after_py) - set(before_py))
        break
    return res


def cmd_compress(args: argparse.Namespace) -> int:
    root = Path(args.agent_dir).resolve()
    out = Path(args.out)
    prepared = _prepare(root, out, list(args.entry), args.max_chars)
    if prepared is None:
        return 2
    sources, excluded, index, chunks = prepared
    before_k = kmod.measure(sources)["k_lines_nb"]
    before_visible = int(elements.build_elements(sources)["summary"].get("visible_tokens_est_total") or 0)
    client = _client()
    if client is None:
        return 3
    raw_dir = out / "raw"
    hints = ""
    if getattr(args, "hints_file", None):
        hints = Path(args.hints_file).read_text(encoding="utf-8")
    resume = bool(getattr(args, "resume", False))

    if getattr(args, "target_ratio", None) is not None and not (getattr(args, "with_map", False) or resume):
        print("--target-ratio 需要同时加 --with-map", file=sys.stderr)
        return 2
    map_data = None
    if resume:
        need = ("00_block_map.json", "00_harness_map.json", "01_function_audit.json",
                "02_impl_findings.json", "03_solutions.json")
        missing = [n for n in need if not (out / n).exists()]
        if missing:
            print(f"--resume 缺少已有产物: {', '.join(missing)}", file=sys.stderr)
            return 2
        # Resume reuses the saved block map so the saved ranking path is not silently skipped.
        map_data = json.loads((out / "00_block_map.json").read_text(encoding="utf-8"))
    elif getattr(args, "with_map", False):
        try:
            elems = elements.build_elements(sources)
            v3util.save_json(out / "00_elements.json", elems)
            map_data = blockmap.build(client, sources, index, chunks, elems, raw_dir / "map")
            v3util.save_json(out / "00_block_map.json", map_data)
            (out / "00_block_map.md").write_text(blockmap.markdown(map_data), encoding="utf-8")
            if getattr(args, "with_cost", False):
                cost_data = costmap.build(
                    client, map_data, sources, raw_dir / "cost",
                    baseline_tokens=getattr(args, "baseline_tokens", None),
                )
                v3util.save_json(out / "03_cost_est.json", cost_data)
        except v3util.StageError as exc:
            print(f"map stage failed: {exc}", file=sys.stderr)
            v3util.save_json(out / "04_result.json", {
                "status": "stage_failed", "error": str(exc), "before_k": before_k, "meter": client.meter.as_dict(),
            })
            return 4
        except Exception as exc:  # noqa: BLE001
            v3util.save_json(out / "04_result.json", {
                "status": "stage_error", "error": f"{type(exc).__name__}: {exc}",
                "before_k": before_k, "meter": client.meter.as_dict(),
            })
            print(f"map stage error: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 4

    residuals: list[dict] = []
    try:
        if resume:
            s0 = json.loads((out / "00_harness_map.json").read_text(encoding="utf-8"))
            s1 = json.loads((out / "01_function_audit.json").read_text(encoding="utf-8"))
            s2 = json.loads((out / "02_impl_findings.json").read_text(encoding="utf-8"))
            s3 = json.loads((out / "03_solutions.json").read_text(encoding="utf-8"))
            if map_data is not None:
                residuals = scoring.residual_blocks(map_data, audit=s1, findings=s2)
            print("resume: reused 00_block_map/00_harness_map/01/02/03 from --out; skipped S0-S3 calls")
        else:
            s0 = _stage_s0(client, sources, index, chunks, out, raw_dir)
            s1 = _stage_s1(client, sources, s0, chunks, out, raw_dir, entries=list(args.entry))
            s2 = _stage_s2(client, sources, s1, out, raw_dir, s0=s0)
            if map_data is not None:
                residuals = scoring.residual_blocks(map_data, audit=s1, findings=s2)
            s3 = _stage_s3(client, sources, s1, s2, out, raw_dir, hints, residuals=residuals)
    except v3util.StageError as exc:
        print(f"stage failed: {exc}", file=sys.stderr)
        v3util.save_json(out / "04_result.json", {
            "status": "stage_failed", "error": str(exc),
            "before_k": before_k, "meter": client.meter.as_dict(),
        })
        return 4
    except Exception as exc:  # noqa: BLE001 - record unexpected failures with the same result contract
        import traceback

        traceback.print_exc()
        v3util.save_json(out / "04_result.json", {
            "status": "stage_error", "error": f"{type(exc).__name__}: {exc}",
            "before_k": before_k, "meter": client.meter.as_dict(),
        })
        return 4

    n_sol = len(s3["solutions"])
    if args.dry_run or n_sol == 0:
        if args.dry_run:
            status = "dry_run"
        elif s3["design_flaws"]:
            status = "all_design_flaws"
        else:
            status = "nothing_to_solve"
        v3util.save_json(out / "04_result.json", {
            "status": status, "before_k": before_k, "after_k": before_k,
            "delta_k_lines_nb": 0, "solutions_total": n_sol,
            "applied": 0, "design_flaws": len(s3["design_flaws"]),
            "results": [], "meter": client.meter.as_dict(),
        })
        print(json.dumps({
            "status": status, "solutions": n_sol,
            "design_flaws": len(s3["design_flaws"]),
        }, ensure_ascii=False))
        return 0

    priority = None
    if map_data is not None:
        gains = budget.gains_from_solutions(map_data, s3.get("solutions", []))
        hard_ids = budget.hard_evidence(map_data, index)
        costs = None
        cpath = out / "03_cost_est.json"
        if cpath.exists():
            try:
                cj = json.loads(cpath.read_text(encoding="utf-8"))
                if isinstance(cj, dict) and cj.get("map_hash") and cj.get("map_hash") != map_data.get("map_hash"):
                    cj = {}
                costs = cj.get("costs") if isinstance(cj, dict) else None
            except (OSError, json.JSONDecodeError):
                costs = None
        metrics = None
        mpath = out / "trace_metrics.json"
        if mpath.exists():
            try:
                mj = json.loads(mpath.read_text(encoding="utf-8"))
                metrics = mj if isinstance(mj, dict) else None
            except (OSError, json.JSONDecodeError):
                metrics = None
        priority = scoring.build_priority(
            map_data, root=root,
            baselines={"k": before_k, "tokens": getattr(args, "baseline_tokens", None)},
            audit=s1, findings=s2,
            goal=getattr(args, "goal", "mix"), alpha=getattr(args, "alpha", 0.5),
            gains=gains, hard_ids=hard_ids, costs=costs, metrics=metrics,
            residuals=residuals,
        )
        v3util.save_json(out / "05_priority.json", priority)
        (out / "05_priority.md").write_text(scoring.markdown(priority), encoding="utf-8")

    delta_target = None
    if priority is not None:
        ordered = budget.order_solutions(s3["solutions"], priority, map_data)
    else:
        ordered = solve.plan_apply_order(s3["solutions"])
    if priority is not None and getattr(args, "target_ratio", None) is not None:
        delta_target = math.ceil(float(args.target_ratio) * before_k)

    patch.snapshot(root, out / "backup")
    before_tree = prep.read_py(root)
    behavior_base = verify.run_behavior_tests(root)
    excluded_paths = {e["path"] for e in excluded}
    uncovered = set(s0.get("uncovered_files", [])) | set(s1.get("uncovered_files", [])) | set(s2.get("uncovered_files", []))
    excluded_paths |= uncovered
    results: list[dict] = []
    applied_sols: list[dict] = []
    problem_by_id = {p["problem_id"]: p for p in solve._problems(s1, s2, residuals)}
    stopped = False

    def _skip_result(sol: dict, reason: str) -> dict:
        return {
            "problem_id": sol.get("problem_id", ""), "type": sol.get("type", ""),
            "block_id": str(sol.get("_block_id") or ""),
            "targets": sol.get("targets", []), "applied": False, "reason": reason,
            "changed_files": [], "new_files": [], "attempts": 0, "normalized": [], "warnings": [],
            "target_spans": [], "delta_k": 0, "generalization": str(sol.get("generalization") or ""),
            "review": {}, "signature_changes": [], "behavior_tests": {},
        }

    try:
        for i, sol in enumerate(ordered, 1):
            if stopped:
                res = _skip_result(sol, "budget_reached")
            else:
                skip_reason = str(sol.get("_skip_reason") or "")
                if not skip_reason and priority is not None:
                    conflict = budget.conflicts_with_applied(sol, applied_sols)
                    if conflict:
                        skip_reason = f"方案冲突：目标与已应用的 {conflict} 重叠"
                if skip_reason:
                    res = _skip_result(sol, skip_reason)
                else:
                    clean = {k: v for k, v in sol.items() if not str(k).startswith("_")}
                    problem = problem_by_id.get(str(sol.get("problem_id") or ""))
                    res = _apply_one(
                        root, out, client, clean, i, excluded_paths,
                        problem=problem, behavior_base=behavior_base,
                    )
                res["block_id"] = str(sol.get("_block_id") or "")
            results.append(res)
            ledger.append(out / "ledger.jsonl", {
                "stage": "S4", "problem_id": res["problem_id"], "type": res["type"],
                "block_id": res.get("block_id", ""),
                "targets": res["targets"], "applied": res["applied"], "reason": res["reason"],
                "attempts": res.get("attempts", 1),
            })
            if res.get("applied"):
                applied_sols.append(sol)
                if delta_target is not None:
                    now_k = kmod.measure(prep.read_py(root))["k_lines_nb"]
                    if now_k - before_k <= -delta_target:
                        stopped = True
    except Exception as exc:  # noqa: BLE001 - never leave a half-edited tree on unexpected errors
        patch.restore(root, out / "backup")
        v3util.save_json(out / "04_result.json", {
            "status": "error_reverted", "error": str(exc),
            "before_k": before_k, "meter": client.meter.as_dict(),
        })
        print(f"apply failed and tree restored: {exc}", file=sys.stderr)
        return 5

    after_tree = prep.read_py(root)
    edit_diff = gates.tree_diff(before_tree, after_tree)
    (out / "04_edit.patch").write_text(edit_diff, encoding="utf-8")

    after_eval = verify.evaluate(root)
    layers = after_eval["layers"]
    by_layer = {l["layer"]: l for l in layers}
    passed = bool(by_layer.get("compile", {}).get("passed")) and bool(by_layer.get("import", {}).get("passed"))
    applied = [r for r in results if r["applied"]]
    status = "applied" if applied else "nothing_applied"
    edit_diff_text = edit_diff
    if not passed:
        patch.restore(root, out / "backup")
        status = "reverted_static_failure"
        for r in results:
            if r.get("applied"):
                r["applied"] = False
                r["reverted"] = True
        applied = []
        after_eval = verify.evaluate(root)
        edit_diff_text = ""
        (out / "04_edit.patch").write_text("", encoding="utf-8")

    final_tests: dict = {}
    if passed and behavior_base.get("available"):
        final_tests = verify.run_behavior_tests(root)
        if applied and verify.test_regression(behavior_base, final_tests):
            patch.restore(root, out / "backup")
            status = "reverted_behavior_failure"
            for r in results:
                if r.get("applied"):
                    r["applied"] = False
                    r["reverted"] = True
            applied = []
            after_eval = verify.evaluate(root)
            edit_diff_text = ""
            (out / "04_edit.patch").write_text("", encoding="utf-8")

    overall: dict = {"verdict": "not_run", "reason": "无需整体审查（没有保留的改动或改动少于 2 条）",
                     "suggested_fix": "none", "skipped": False}
    if passed and len(applied) >= 2:
        applied_solutions = [sol for sol, r in zip(ordered, results) if r.get("applied")]
        try:
            overall = review.review_overall(client, applied_solutions, edit_diff_text, out / "raw")
        except Exception as exc:  # noqa: BLE001 - 审查没做完不能当成通过
            overall = {
                "verdict": "no_verdict", "reason": f"整体审查调用失败，未通过：{exc}",
                "suggested_fix": "none", "skipped": False,
            }
        if overall.get("verdict") != "allow":
            patch.restore(root, out / "backup")
            status = "reverted_overall_review"
            for r in results:
                if r.get("applied"):
                    r["applied"] = False
                    r["reverted"] = True
            applied = []
            after_eval = verify.evaluate(root)
            (out / "04_edit.patch").write_text("", encoding="utf-8")
    # Measure the tree actually kept (after any revert) so token deltas never report reverted edits.
    final_prod = {
        p: t for p, t in prep.read_py(root).items()
        if not (p.startswith("tests/") or "/tests/" in p)
    }
    after_visible = int(elements.build_elements(final_prod)["summary"].get("visible_tokens_est_total") or 0)
    layers = after_eval["layers"]
    v3util.save_json(out / "04_check.json", results)

    after_k = after_eval["measured"]["k_lines_nb"]
    removed = []
    for sol, res in zip(ordered, results):
        if not res["applied"]:
            continue
        for t in sol.get("targets", []):
            if t.get("new"):
                removed.append(str(t.get("path")))
            elif t.get("symbol"):
                removed.append(f"{t.get('path')}:{t.get('symbol')}")
    (out / "removed.txt").write_text("\n".join(removed) + ("\n" if removed else ""), encoding="utf-8")

    budget_info = None
    if delta_target is not None:
        budget_info = {
            "target_ratio": float(args.target_ratio), "delta_target": delta_target,
            "achieved_delta": after_k - before_k,
            "achieved_ratio": round((before_k - after_k) / before_k, 6) if before_k else 0.0,
            "reached": (before_k - after_k) >= delta_target,
            "stopped_early": bool(stopped),
        }

    result = {
        "status": status,
        "before_k": before_k,
        "after_k": after_k,
        "delta_k_lines_nb": after_k - before_k,
        "budget": budget_info,
        "before_visible_tokens_est": before_visible,
        "after_visible_tokens_est": after_visible,
        "delta_visible_tokens_est": after_visible - before_visible,
        "r_tvis": round((before_visible - after_visible) / before_visible, 6) if before_visible else 0.0,
        "solutions_total": n_sol,
        "applied": len(applied),
        "reverted": status in ("reverted_static_failure", "reverted_overall_review", "reverted_behavior_failure"),
        "design_flaws": len(s3["design_flaws"]),
        "overall_review": overall,
        "baseline_tests": behavior_base,
        "behavior_tests": final_tests,
        "apply_order": [str(s.get("problem_id") or "") for s in ordered],
        "results": results,
        "layers": layers,
        "meter": client.meter.as_dict(),
    }
    v3util.save_json(out / "04_result.json", result)
    print(json.dumps({
        "status": status, "applied": len(applied), "solutions": n_sol,
        "design_flaws": len(s3["design_flaws"]), "before_k": before_k,
        "after_k": after_k, "delta_k": after_k - before_k,
    }, ensure_ascii=False))
    return 0 if status in ("applied", "nothing_applied") else 1


def cmd_block_run(args: argparse.Namespace) -> int:
    from squeeze import block

    cfg = block.BlockConfig(
        entries=list(args.entry),
        max_chars=args.max_chars,
        dry_run=args.dry_run,
        hints_file=args.hints_file,
    )
    res = block.run_block(Path(args.candidate), Path(args.out), cfg)
    print(json.dumps(res.as_dict(), ensure_ascii=False))
    return 0 if res.status in ("compressed", "unchanged") else 1


def cmd_block_posthoc(args: argparse.Namespace) -> int:
    from squeeze import block
    from squeeze.hosts import hgm

    out = Path(args.out)
    try:
        info = hgm.extract_final(
            Path(args.run_dir),
            out,
            node=args.node,
            eps=args.eps,
            initial_src=Path(args.initial) if args.initial else None,
        )
    except Exception as exc:  # noqa: BLE001 - report extraction failure as JSON, no traceback wall
        print(json.dumps(
            {"host": args.host, "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False
        ))
        return 1
    cfg = block.BlockConfig(
        entries=list(args.entry),
        max_chars=args.max_chars,
        dry_run=args.dry_run,
    )
    res = block.run_block(out / "candidate", out, cfg)
    print(json.dumps({"posthoc": info, "block": res.as_dict()}, ensure_ascii=False))
    return 0 if res.status in ("compressed", "unchanged") else 1


def cmd_report(args: argparse.Namespace) -> int:
    out = Path(args.run_dir)
    path = out / "04_result.json"
    if not path.exists():
        print(f"no 04_result.json in {out}", file=sys.stderr)
        return 2
    data = json.loads(path.read_text(encoding="utf-8"))
    keep = {k: data.get(k) for k in (
        "status", "before_k", "after_k", "delta_k_lines_nb", "solutions_total",
        "applied", "design_flaws", "apply_order", "overall_review", "meter", "error",
    ) if k in data}
    print(json.dumps(keep, indent=2, ensure_ascii=False))
    for r in data.get("results", []):
        tag = "APPLIED" if r.get("applied") else "rejected"
        print(f"  [{tag}] {r.get('problem_id', '')} {r.get('type', '')} {r.get('reason', '')[:120]}")
    return 0


def cmd_restore(args: argparse.Namespace) -> int:
    patch.restore(Path(args.agent_dir).resolve(), Path(args.backup))
    print("restored")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="squeeze", description="Understand a coding-agent harness and reduce it safely.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("scan", help="legacy static candidates only, no model call")
    p.add_argument("agent_dir")
    p.add_argument("--out", required=True)
    p.add_argument("--entry", action="append", default=["coding_agent.py"])
    p.set_defaults(func=cmd_scan)

    for name, fn, help_text in (
        ("map", cmd_map, "S0: scope + chunks + harness function map/workflow (no source edits)"),
        ("audit", cmd_audit, "S0+S1: + function confirmation and useless-function findings"),
        ("findings", cmd_findings, "S0+S1+S2: + implementation notes and low-efficiency findings"),
        ("compress", cmd_compress, "full flow S0..S4 (LLM solve + diff apply + low gates)"),
    ):
        p = sub.add_parser(name, help=help_text)
        p.add_argument("agent_dir")
        p.add_argument("--out", required=True)
        p.add_argument("--entry", action="append", default=["coding_agent.py"])
        p.add_argument("--max-chars", type=int, default=30000)
        if name == "compress":
            p.add_argument("--dry-run", action="store_true", help="stop after S3 (no source edits)")
            p.add_argument("--hints-file", help="optional extra hints text for S3")
            p.add_argument("--with-map", action="store_true",
                           help="v3: build the layered block map before S0 and score blocks after S3")
            p.add_argument("--with-cost", action="store_true",
                           help="v3: with --with-map, also run the LLM token cost estimate (03_cost_est.json)")
            p.add_argument("--resume", action="store_true",
                           help="v3: reuse existing 00_block_map/00_harness_map/01/02/03 json in --out; only score+apply")
            p.add_argument("--baseline-tokens", type=float, default=None,
                           help="v3: measured tokens per task baseline for the cost estimate's share")
            p.add_argument("--target-ratio", type=float, default=None,
                           help="v3: stop once measured net K cut reaches ceil(r*K_before); requires --with-map")
            p.add_argument("--goal", choices=["k", "cost", "mix"], default="mix",
                           help="v3 ranking book for budget ordering")
            p.add_argument("--alpha", type=float, default=0.5,
                           help="v3 exploration sensitivity for no-evidence blocks")
        p.set_defaults(func=fn)

    p = sub.add_parser("hmap", help="v3: atom inventory + LLM layered block map + program audit (no source edits)")
    p.add_argument("agent_dir")
    p.add_argument("--out", required=True)
    p.add_argument("--entry", action="append", default=["coding_agent.py"])
    p.add_argument("--max-chars", type=int, default=30000)
    p.set_defaults(func=cmd_hmap)

    p = sub.add_parser("cost", help="v3: LLM per-block tokens_per_task estimate from a block map (no source edits)")
    p.add_argument("agent_dir")
    p.add_argument("--out", required=True)
    p.add_argument("--map", default=None, help="block map json (default <out>/00_block_map.json)")
    p.add_argument("--baseline-tokens", type=float, default=None,
                   help="measured tokens per task baseline; shares = tokens_per_task / baseline")
    p.set_defaults(func=cmd_cost)

    p = sub.add_parser("score", help="v3: deterministic layer-aware priority from a block map")
    p.add_argument("agent_dir")
    p.add_argument("--out", required=True)
    p.add_argument("--map", default=None, help="block map json (default <out>/00_block_map.json)")
    p.add_argument("--goal", choices=["k", "cost", "mix"], default="mix",
                   help="ranking book: mix (delete+rewrite on one equation), k (net K), or cost (token/time); all reported separately")
    p.add_argument("--alpha", type=float, default=0.5,
                   help="exploration sensitivity: no-evidence gamma = alpha*0.45 (0=ignore, 1=0.45)")
    p.add_argument("--gains", default=None,
                   help="optional JSON {block_id: {k_save, t_save_frac, l_save_frac, basis}} with LLM-estimated rewrite gains")
    p.add_argument("--metrics", default=None,
                   help="optional JSON {issue_id|block_id: {waste_frac: 0..1}} with measured runtime waste share")
    p.add_argument("--costs", default=None,
                   help="optional cost-estimate JSON (default <out>/03_cost_est.json from the cost command)")
    p.add_argument("--entry", action="append", default=None,
                   help="optional entry file(s) to derive hard-evidence blocks from unreachable files")
    p.add_argument("--audit", default=None, help="optional S1 audit json (default <out>/01_function_audit.json)")
    p.add_argument("--findings", default=None, help="optional S2 findings json (default <out>/02_impl_findings.json)")
    p.add_argument("--baseline-k", type=int, default=None, help="K_before baseline for k_hat normalization")
    p.add_argument("--baseline-tokens", type=int, default=None, help="tokens per task baseline")
    p.add_argument("--baseline-seconds", type=float, default=None, help="seconds per task baseline (currently no per-block estimate)")
    p.set_defaults(func=cmd_score)

    p = sub.add_parser("block", help="compression block: run squeeze once on a candidate tree")
    bsub = p.add_subparsers(dest="block_command", required=True)
    br = bsub.add_parser("run", help="full S0-S4 once on a copy of the candidate (writes block.json)")
    br.add_argument("--candidate", required=True)
    br.add_argument("--out", required=True)
    br.add_argument("--entry", action="append", default=["coding_agent.py"])
    br.add_argument("--max-chars", type=int, default=30000)
    br.add_argument("--dry-run", action="store_true")
    br.add_argument("--hints-file", default=None)
    br.set_defaults(func=cmd_block_run)

    ph = bsub.add_parser(
        "posthoc",
        help="Form A: materialize the host's chosen final agent from a finished run, then run the block",
    )
    ph.add_argument("--host", choices=["hgm"], required=True)
    ph.add_argument("--run-dir", required=True)
    ph.add_argument("--out", required=True)
    ph.add_argument("--node", default=None, help="commit_id override (skip best-belief pick)")
    ph.add_argument("--eps", type=float, default=0.5, help="best-belief posterior quantile (default 0.5)")
    ph.add_argument("--initial", default=None, help="override initial src dir (default <run-dir>/initial/src)")
    ph.add_argument("--entry", action="append", default=["coding_agent.py"])
    ph.add_argument("--max-chars", type=int, default=30000)
    ph.add_argument("--dry-run", action="store_true")
    ph.set_defaults(func=cmd_block_posthoc)

    p = sub.add_parser("report", help="print a run summary")
    p.add_argument("run_dir")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("restore", help="restore a snapshot")
    p.add_argument("agent_dir")
    p.add_argument("--backup", required=True)
    p.set_defaults(func=cmd_restore)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
