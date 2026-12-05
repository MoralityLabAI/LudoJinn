"""RQ-23: General Revision-Aware Research Memory DAG & Dependency-Preserving Compactification.

Extends `gamejinn.neon02.notebook_pilot` with:
  - Immutable revision IDs & multi-parent dependency DAGs (`refs`)
  - Branch forks & merges (`branch`, `op="merge"`)
  - Superseded facts that remain causally relevant (pinned revision still referenced by a live branch)
  - Tombstones (`op="tombstone"`) revoking invalidated entries
  - Conflicting experiment receipts (resolved by verifier authority: `stress_oracle > smoke_probe > estimate`)
  - Dynamically resolved references (`dyn_ref_key` resolved against current active branch head)
  - Failed experiments whose invalidated assumptions eliminate downstream candidates
  - Untagged natural-language lab notebook rendering (removing explicit JSON `ref:` syntax so models
    and learned/heuristic extractors must infer causal relevance from prose!)

Formal connection to Compactification-Theory & LoopedTransformers:
  The exact symbolic dependency certificate is the minimal policy-relative quotient / boundary-factor
  memory required to preserve exact answer invariance across all reachable queries on the causal DAG,
  dropping irrelevant distractor state while preserving superseded-but-causally-referenced ancestors.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import random
import re
from typing import Any

AUTHORITY_RANK = {"stress_oracle": 3, "smoke_probe": 2, "estimate": 1}


def build_dag_notebook(seed: int, *, distractors: int = 80, include_all_features: bool = True) -> dict[str, Any]:
    """Generate a rich revision-aware research DAG with forks, merges, tombstones, conflicts,
    superseded-but-referenced anchors, dynamic pointers, and failed-experiment elimination."""
    rng = random.Random(seed)
    events: list[dict[str, Any]] = []

    # 1. Base immutable anchor `rev_base_0` (will later be superseded on `main` by `rev_base_override`,
    #    yet REMAINS causally referenced by `branch_a`!)
    v_base0 = rng.randint(120, 380)
    events.append({"id": "rev_base_0", "branch": "main", "key": "base_cost", "op": "set", "value": v_base0, "authority": "stress_oracle"})

    # 2. Branch fork `branch_a`: pinned to `rev_base_0` + delta_a
    delta_a = rng.randint(-40, 45)
    events.append({"id": "rev_a1", "branch": "branch_a", "key": "branch_a_score", "op": "add", "refs": ["rev_base_0"], "delta": delta_a, "authority": "stress_oracle"})

    # 3. Conflicting receipts on `branch_b` for key `cand_metric`: smoke probe gives wrong fast value, stress oracle gives true value!
    v_smoke_wrong = rng.randint(500, 700)
    v_stress_true = rng.randint(60, 190)
    events.append({"id": "rev_b_smoke", "branch": "branch_b", "key": "cand_metric", "op": "receipt", "value": v_smoke_wrong, "authority": "smoke_probe"})
    events.append({"id": "rev_b_stress", "branch": "branch_b", "key": "cand_metric", "op": "receipt", "value": v_stress_true, "authority": "stress_oracle"})
    # Another later lower-authority estimate arrives AFTER stress_oracle — MUST NOT override stress_oracle!
    events.append({"id": "rev_b_est", "branch": "branch_b", "key": "cand_metric", "op": "receipt", "value": rng.randint(800, 999), "authority": "estimate"})

    # 4. Tombstone & failed experiment invalidation
    v_bad_cache = rng.randint(200, 400)
    events.append({"id": "rev_exp_fail", "branch": "branch_b", "key": "cache_bonus", "op": "set", "value": v_bad_cache, "authority": "smoke_probe"})
    events.append({"id": "rev_tombstone", "branch": "branch_b", "key": "cache_bonus", "op": "tombstone", "refs": ["rev_exp_fail"], "reason": "failed_stress_invariant_dropped_to_zero", "authority": "stress_oracle"})

    # 5. Dynamic pointer key `active_metric_key` -> points to `cand_metric` (resolved dynamically at query time!)
    events.append({"id": "rev_ptr_0", "branch": "main", "key": "active_metric_key", "op": "set_ptr", "target_key": "stale_metric", "authority": "estimate"})
    events.append({"id": "rev_ptr_1", "branch": "main", "key": "active_metric_key", "op": "set_ptr", "target_key": "cand_metric", "authority": "stress_oracle"})

    # 6. Merge revision combining `rev_a1` (which depends on superseded `rev_base_0`!) + dynamic ref `active_metric_key` + tombstoned `cache_bonus` (contributes 0 because tombstoned!)
    merge_bias = rng.randint(5, 25)
    events.append({
        "id": "rev_merge_final",
        "branch": "main",
        "key": "final_budget",
        "op": "merge",
        "refs": ["rev_a1", "rev_tombstone"],
        "dyn_ref_key": "active_metric_key",
        "bias": merge_bias,
        "authority": "stress_oracle",
    })

    # 7. Interleave distractors AND a late override of `base_cost` on `main` (superseding `rev_base_0` on head!)
    distractor_events = []
    for i in range(distractors):
        distractor_events.append({
            "id": f"dist_{i:04d}",
            "branch": f"noise_{i % 4}",
            "key": f"telemetry_{i % 11}",
            "op": "set",
            "value": rng.randint(10, 9999),
            "authority": "estimate",
        })
    # Place `rev_base_override` late in the log so `latest_only` overwrites `base_cost` and destroys `rev_base_0`!
    override_ev = {
        "id": "rev_base_override",
        "branch": "main",
        "key": "base_cost",
        "op": "set",
        "value": rng.randint(1200, 1900),
        "authority": "stress_oracle",
    }

    # Interleave distractors carefully preserving causal order of core events!
    stream = []
    stride = max(1, distractors // max(1, len(events)))
    d_idx = 0
    for ev in events:
        stream.append(ev)
        for _ in range(stride):
            if d_idx < len(distractor_events):
                stream.append(distractor_events[d_idx])
                d_idx += 1
    while d_idx < len(distractor_events):
        stream.append(distractor_events[d_idx])
        d_idx += 1
    stream.append(override_ev)

    expected = (v_base0 + delta_a) + v_stress_true + 0 + merge_bias
    return {
        "seed": seed,
        "query_key": "final_budget",
        "events": stream,
        "expected_answer": expected,
        "causal_breakdown": {
            "rev_base_0_superseded_but_referenced": v_base0,
            "delta_a": delta_a,
            "v_stress_true_via_dyn_ptr": v_stress_true,
            "tombstoned_cache_bonus": 0,
            "merge_bias": merge_bias,
        },
    }


def evaluate_dag(events: list[dict[str, Any]], query_key: str) -> int:
    """Exact deterministic evaluator for revision-aware research memory DAGs."""
    by_id: dict[str, dict] = {}
    # Track highest-authority head per key (ties broken by latest timestamp)
    best_head: dict[str, dict] = {}
    for ev in events:
        by_id[ev["id"]] = ev
        k = ev["key"]
        rank = AUTHORITY_RANK.get(ev.get("authority", "estimate"), 1)
        prev = best_head.get(k)
        prev_rank = AUTHORITY_RANK.get(prev.get("authority", "estimate"), 1) if prev else -1
        if rank >= prev_rank:
            best_head[k] = ev

    def eval_id(rid: str, visiting: set[str]) -> int:
        if rid in visiting:
            raise ValueError(f"Cycle detected at {rid}")
        if rid not in by_id:
            raise KeyError(f"Missing referenced revision: {rid}")
        visiting.add(rid)
        ev = by_id[rid]
        op = ev["op"]
        if op in ("set", "receipt"):
            val = int(ev["value"])
        elif op == "tombstone":
            val = 0
        elif op == "add":
            val = sum(eval_id(r, set(visiting)) for r in ev.get("refs", [])) + int(ev["delta"])
        elif op == "merge":
            total = sum(eval_id(r, set(visiting)) for r in ev.get("refs", [])) + int(ev.get("bias", 0))
            dyn_k = ev.get("dyn_ref_key")
            if dyn_k:
                ptr_ev = best_head[dyn_k]
                target_k = ptr_ev["target_key"]
                total += eval_id(best_head[target_k]["id"], set(visiting))
            val = total
        else:
            raise ValueError(f"Unknown op: {op}")
        return val

    if query_key not in best_head:
        raise KeyError(f"Missing query key: {query_key}")
    return eval_id(best_head[query_key]["id"], set())


def extract_symbolic_certificate(events: list[dict[str, Any]], query_key: str) -> list[dict[str, Any]]:
    """Exact policy-relative quotient / boundary-factor dependency certificate over the causal DAG."""
    by_id: dict[str, dict] = {}
    best_head: dict[str, dict] = {}
    for ev in events:
        by_id[ev["id"]] = ev
        k = ev["key"]
        rank = AUTHORITY_RANK.get(ev.get("authority", "estimate"), 1)
        prev = best_head.get(k)
        prev_rank = AUTHORITY_RANK.get(prev.get("authority", "estimate"), 1) if prev else -1
        if rank >= prev_rank:
            best_head[k] = ev

    wanted: set[str] = set()

    def walk(rid: str):
        if rid in wanted:
            return
        ev = by_id[rid]
        wanted.add(rid)
        for r in ev.get("refs", []):
            walk(r)
        dyn_k = ev.get("dyn_ref_key")
        if dyn_k and dyn_k in best_head:
            ptr_ev = best_head[dyn_k]
            wanted.add(ptr_ev["id"])
            tk = ptr_ev["target_key"]
            if tk in best_head:
                walk(best_head[tk]["id"])

    walk(best_head[query_key]["id"])
    return [ev for ev in events if ev["id"] in wanted]


def render_untagged_prose_notebook(nb: dict[str, Any], *, target_tokens: int = 4096) -> dict[str, Any]:
    """Render a DAG notebook as UNTAGGED natural-language lab log prose (NO explicit JSON ref schema!)
    padded cleanly to `target_tokens` so LLMs and learned extractors must infer causal dependencies from text."""
    entries: list[tuple[str, str]] = []  # (event_id, natural_language_line)
    for ev in nb["events"]:
        eid = ev["id"]
        br = ev["branch"]
        auth = ev.get("authority", "estimate")
        op = ev["op"]
        if op == "set":
            line = f"Log entry ({eid}, branch {br}, source={auth}): recorded `{ev['key']}` equal to {ev['value']}."
        elif op == "receipt":
            line = f"Experiment receipt ({eid}, branch {br}, authority={auth}): measured `{ev['key']}` = {ev['value']}."
        elif op == "add":
            line = f"Derived update ({eid}, branch {br}, authority={auth}): set `{ev['key']}` by taking snapshot {ev['refs'][0]} and adding {ev['delta']}."
        elif op == "tombstone":
            line = f"Invalidation notice ({eid}, branch {br}, authority={auth}): revoked `{ev['key']}` from {ev['refs'][0]} ({ev.get('reason')}); treat its contribution as 0."
        elif op == "set_ptr":
            line = f"Routing note ({eid}, branch {br}, authority={auth}): `{ev['key']}` now points to metric `{ev['target_key']}`."
        elif op == "merge":
            line = (
                f"Merge synthesis ({eid}, branch {br}, authority={auth}): compute `{ev['key']}` as the sum of "
                f"snapshot {ev['refs'][0]}, tombstoned entry {ev['refs'][1]}, the highest-authority measurement of "
                f"whichever metric `{ev['dyn_ref_key']}` points to, plus merge bias {ev['bias']}."
            )
        else:
            line = f"Note ({eid}): {json.dumps(ev)}"
        entries.append((eid, line))

    # Add harmless natural-language filler telemetry blocks to reach target_tokens (~18 tok/line)
    cur_chars = sum(len(x[1]) + 1 for x in entries)
    target_chars = max(cur_chars, int(target_tokens * 3.6))
    pad_i = 0
    padded_lines = [x[1] for x in entries]
    if cur_chars < target_chars:
        # Insert filler evenly between core entries so causal lines stay distributed across the full context window!
        n_pad = (target_chars - cur_chars) // 160
        gap = max(1, len(padded_lines))
        per_slot = max(1, n_pad // gap)
        new_lines = []
        for ln in padded_lines:
            new_lines.append(ln)
            for _ in range(per_slot):
                if pad_i >= n_pad:
                    break
                new_lines.append(
                    f"Ambient profiling tick {pad_i:05d}: shader cache warm, allocator steady at {220 + (pad_i % 37)} MB, "
                    f"audio mixer latency {4 + (pad_i % 5)}.{(pad_i * 7) % 10} ms, no causal state changes."
                )
                pad_i += 1
        padded_lines = new_lines

    full_text = "\n".join(padded_lines)
    # Build all 6 comparable memory views for LLM/symbolic evaluation!
    sym_cert_ids = {ev["id"] for ev in extract_symbolic_certificate(nb["events"], nb["query_key"])}
    sym_cert_text = "\n".join(ln for eid, ln in entries if eid in sym_cert_ids)

    # Latest-only (naive key-head compaction: loses superseded `rev_base_0` AND drops pointer/authority!)
    latest_by_key = {}
    for ev in nb["events"]:
        latest_by_key[ev["key"]] = ev["id"]
    latest_ids = set(latest_by_key.values())
    latest_text = "\n".join(ln for eid, ln in entries if eid in latest_ids)

    # Ordinary periodic summary (keeps only recent tail + top-level key averages — misses older pinned branch_a!)
    summary_text = "\n".join(padded_lines[-12:])

    # Keyword retrieval (top-8 lines matching query terms `final_budget`, `base_cost`, `active_metric_key`, `cand_metric`)
    q_terms = ("final_budget", "base_cost", "active_metric_key", "cand_metric", "branch_a", "cache_bonus")
    scored = sorted(
        [(sum(1 for t in q_terms if t in ln), idx, ln) for idx, ln in enumerate(padded_lines)],
        key=lambda x: (-x[0], x[1]),
    )
    retrieval_text = "\n".join(x[2] for x in sorted(scored[:8], key=lambda x: x[1]))

    # Learned/heuristic untagged prose extractor (infers revision IDs `rev_*` + multi-hop mentions iteratively WITHOUT DAG metadata!)
    extracted_lines = _heuristic_prose_certificate_extract(padded_lines, query_key=nb["query_key"])
    learned_cert_text = "\n".join(extracted_lines)

    return {
        "seed": nb["seed"],
        "query_key": nb["query_key"],
        "expected_answer": nb["expected_answer"],
        "views": {
            "full_context": full_text,
            "latest_only": latest_text,
            "ordinary_summary": summary_text,
            "keyword_retrieval": retrieval_text,
            "symbolic_certificate": sym_cert_text,
            "learned_untagged_extractor": learned_cert_text,
        },
        "view_bytes": {k: len(v.encode("utf-8")) for k, v in {
            "full_context": full_text,
            "latest_only": latest_text,
            "ordinary_summary": summary_text,
            "keyword_retrieval": retrieval_text,
            "symbolic_certificate": sym_cert_text,
            "learned_untagged_extractor": learned_cert_text,
        }.items()},
    }


def _heuristic_prose_certificate_extract(lines: list[str], *, query_key: str, max_hops: int = 4) -> list[str]:
    """Inference-only multi-hop prose extractor: starts from lines mentioning `query_key`,
    then iteratively follows backticked keys (`...`) and revision IDs (`rev_[a-z0-9_]+`) mentioned in prose."""
    picked_idx: set[int] = set()
    frontier_tokens: set[str] = {query_key}
    for _ in range(max_hops):
        new_tokens: set[str] = set()
        for idx, ln in enumerate(lines):
            if idx in picked_idx:
                continue
            if any(tok in ln for tok in frontier_tokens):
                picked_idx.add(idx)
                for m in re.findall(r"`([a-zA-Z0-9_]+)`", ln):
                    new_tokens.add(m)
                for m in re.findall(r"\b(rev_[a-z0-9_]+)\b", ln):
                    new_tokens.add(m)
        if not new_tokens - frontier_tokens:
            break
        frontier_tokens |= new_tokens
    return [lines[i] for i in sorted(picked_idx)]


def run_symbolic_dag_benchmark(count: int = 64) -> dict[str, Any]:
    """Run exact symbolic verification across `count` rich DAG notebooks comparing full, certificate, and latest-only."""
    rows = []
    for seed in range(count):
        nb = build_dag_notebook(seed, distractors=40 + (seed % 60))
        evs = nb["events"]
        qk = nb["query_key"]
        exp = nb["expected_answer"]
        full_ok = evaluate_dag(evs, qk) == exp
        cert = extract_symbolic_certificate(evs, qk)
        cert_ok = evaluate_dag(cert, qk) == exp
        # Latest-only (last event per key ignoring immutable refs & authority!)
        last_by_key = {}
        for ev in evs:
            last_by_key[ev["key"]] = ev
        latest_evs = [ev for ev in evs if last_by_key[ev["key"]]["id"] == ev["id"]]
        try:
            latest_ok = evaluate_dag(latest_evs, qk) == exp
        except (KeyError, ValueError):
            latest_ok = False
        full_b = len(json.dumps(evs, separators=(",", ":")).encode("utf-8"))
        cert_b = len(json.dumps(cert, separators=(",", ":")).encode("utf-8"))
        rows.append({
            "seed": seed,
            "full_pass": full_ok,
            "certificate_pass": cert_ok,
            "latest_only_pass": latest_ok,
            "full_events": len(evs),
            "certificate_events": len(cert),
            "full_bytes": full_b,
            "certificate_bytes": cert_b,
        })
    tot_full_b = sum(r["full_bytes"] for r in rows)
    tot_cert_b = sum(r["certificate_bytes"] for r in rows)
    return {
        "schema": "NEON-LUDO-02/rq23-symbolic-dag-benchmark/v1",
        "kind": "symbolic_dag_verification_distinct_from_llm_eval",
        "count": count,
        "full_pass": sum(r["full_pass"] for r in rows),
        "certificate_pass": sum(r["certificate_pass"] for r in rows),
        "latest_only_pass": sum(r["latest_only_pass"] for r in rows),
        "byte_reduction_pct": round(100.0 * (1.0 - tot_cert_b / max(1, tot_full_b)), 2),
        "mean_full_events": round(sum(r["full_events"] for r in rows) / count, 1),
        "mean_certificate_events": round(sum(r["certificate_events"] for r in rows) / count, 1),
        "rows": rows[:8],
    }
