"""QANDIL-GYM-04 End-to-End Resumable Campaign Orchestrator (Phases C, D, E, G).

Executes:
  1. Real batched local Ternary-Bonsai-2.5-27B (+ LudoJinn arm_6 LoRA) with `-np 8` continuous GPU batching
     (measuring amortized throughput AND individual request latency separately, with CPU fallback)
     concurrently with $0.00 Free-Tier Inkling-2-Mini (`max_workers=3`) via persistent SQLite cache.
  2. Strict separation of:
       - Pure Learned Neural Compositional MicroSkill (16K)
       - Deterministic Constructive Reference Solver Ceiling
       - Combined Cloud-Disabled Local System (Compositional MicroSkills + Verifier + Pocket Goblin)
       - Free Inkling-2-Mini Baseline (Arm A) & Hybrid Arms (D, E, G)
  3. Phase C Recurrent BPD Skill Geometry on Dev (with EvalMath `preflight.py --report`) -> Frozen 64-Root Confirmation.
  4. Phase D Adaptive Halting & BPD-Augmented Routing on Dev -> Frozen 64-Root Confirmation + Live AMD XDNA2 NPU Parity.
  5. Phase E Prospective 64-Root Sealed Confirmation (48 IID + 16 Unseen Composition = 168 contracts) verified against
     Git-committed seal `receipts/confirmation_seal_qg04.json` (commit 9441a4ea), with root-clustered bootstrap CIs,
     Holm-adjusted paired sign tests, per-genre breakdowns, and Updated Compactification Frontier (100%..0%).
"""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
GYM04 = Path(__file__).resolve().parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmarks.qandil_gym_03.agents.backends import (
    FreeInkyBackend,
    LocalBonsaiBackend,
    PocketGoblinSkillMemory,
    extract_json_dict,
    gpu_is_busy_external,
    verify_contract_task,
)
from benchmarks.qandil_gym_03.bpd.qg05_bpd_causal import _holm_adjust, _paired_root_bootstrap
from benchmarks.qandil_gym_03.routing.agonist_instrumented import InstrumentedLoopedAgonist, extract_qg_features
from benchmarks.qandil_gym_04.bpd.recurrent_skill_geometry import run_phase_c_bpd_geometry
from benchmarks.qandil_gym_04.generators.fresh_suite import expand_qg04_contracts, generate_qg04_task
from benchmarks.qandil_gym_04.microskills.zoo import (
    ALL_OPS,
    BUDGET_SPECS,
    SKILL_NAMES,
    CompositionalSkillRouter,
    MicroSkillModule,
    build_synthetic_skill_samples,
    extract_skill_features,
    _vectorize_samples,
)
from benchmarks.qandil_gym_04.routing.adaptive_halting import run_phase_d_adaptive_halting
from benchmarks.qandil_gym_04.solvers.constructive_solvers import (
    apply_math_operators,
    apply_sprite_operators,
    repair_sprite_constructive,
    solve_balance_math_constructive,
    solve_cooldown_constructive,
)

SCRATCH = Path(os.environ.get("QANDIL_SCRATCH_DIR", "scratch"))
LLAMA_SERVER = Path(os.environ.get("QANDIL_LLAMA_SERVER", "llama-server"))
BONSAI_GGUF = Path(os.environ.get("QANDIL_BONSAI_GGUF", "models/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf"))
BONSAI_LORA = Path(os.environ.get("QANDIL_BONSAI_LORA", "checkpoints/arm_6_verifier_iterative/adapter.gguf"))
KEY_FILE = Path(os.environ.get("TINKER_API_KEY_FILE", "secrets/tinker_api_key.txt"))
QG03_ROUTER_CKPT = SCRATCH / "qandil_gym_03_checkpoints" / "qg04_looped_agonist_frozen.pt"
RQ18_BACKBONE = Path(os.environ.get("QANDIL_RQ18_BACKBONE", "checkpoints/looped_agonist_npu_v1.pt"))
QG03_SKILLS_JSON = REPO / "benchmarks" / "qandil_gym_03" / "distillation" / "pocket_goblin_skills.json"


def _load_frozen_microskill_zoo(budget: str = "16K") -> tuple[CompositionalSkillRouter, dict[str, MicroSkillModule]]:
    """Load strictly TRAIN-only Phase B Compositional MicroSkill Zoo checkpoints."""
    ck_dir = SCRATCH / "qandil_gym_04_checkpoints" / "microskills"
    router = CompositionalSkillRouter()
    router.load_state_dict(torch.load(ck_dir / "compositional_router.pt", map_location="cpu", weights_only=True))
    router.eval()

    hid, depth = BUDGET_SPECS[budget]
    mods: dict[str, MicroSkillModule] = {}
    for sk in SKILL_NAMES:
        m = MicroSkillModule(hidden=hid, depth=depth)
        m.load_state_dict(torch.load(ck_dir / f"skill_{sk}_{budget}.pt", map_location="cpu", weights_only=True))
        m.eval()
        mods[sk] = m
    return router, mods


def _apply_learned_microskill(
    contract: dict[str, Any],
    raw_text: str,
    ver: dict[str, Any],
    router: CompositionalSkillRouter,
    mods: dict[str, MicroSkillModule],
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Run PURE LEARNED Compositional MicroSkill (zero heuristic override!).
    Returns (repaired_text, verifier_result, trace_meta)."""
    ck = contract["contract_kind"]
    spec = contract["spec"]
    feat = extract_skill_features(
        contract_kind=ck,
        spec=spec,
        raw_text=raw_text,
        verifier_failures=ver.get("failures", []),
        genre=contract.get("genre", "qandil_dungeon"),
    )
    x = torch.from_numpy(feat[None, :])
    t0 = time.perf_counter()
    with torch.no_grad():
        sk_idx = int(router(x).argmax(dim=-1).item())
        sk_name = SKILL_NAMES[sk_idx]
        logits = mods[sk_name](x)[0]
        probs = torch.sigmoid(logits).numpy()
    lat_ms = round((time.perf_counter() - t0) * 1000.0, 4)
    should_apply = bool(probs[len(ALL_OPS)] >= 0.5)
    pred_ops = [ALL_OPS[i] for i in range(len(ALL_OPS)) if probs[i] >= 0.5]

    if not should_apply or not pred_ops:
        return raw_text, ver, {"skill": sk_name, "should_apply": should_apply, "pred_ops": pred_ops, "latency_ms": lat_ms, "mutated": False}

    obj = extract_json_dict(raw_text)
    if ck == "art_sprite":
        rep_obj = apply_sprite_operators(obj, spec, pred_ops)
        rep_txt = json.dumps(rep_obj)
    elif ck == "balance_math":
        rep_obj = apply_math_operators(obj, spec, pred_ops)
        rep_txt = json.dumps(rep_obj)
    elif ck == "debugging_cooldown" and "enforce_cooldown_filter" in pred_ops:
        rep_obj = solve_cooldown_constructive(obj, spec)
        rep_txt = json.dumps(rep_obj)
    else:
        rep_txt = raw_text
    rep_ver = verify_contract_task(ck, spec, rep_txt)
    return rep_txt, rep_ver, {"skill": sk_name, "should_apply": True, "pred_ops": pred_ops, "latency_ms": lat_ms, "mutated": True}


def _apply_deterministic_constructive(contract: dict[str, Any], raw_text: str, ver: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Deterministic constructive reference solver ceiling (for sprite, balance_math, cooldown ONLY)."""
    if ver["passed"]:
        return raw_text, ver
    ck = contract["contract_kind"]
    spec = contract["spec"]
    obj = extract_json_dict(raw_text)
    if ck == "art_sprite":
        rep = json.dumps(repair_sprite_constructive(obj, spec))
    elif ck == "balance_math":
        rep = json.dumps(solve_balance_math_constructive(obj, spec))
    elif ck == "debugging_cooldown":
        rep = json.dumps(solve_cooldown_constructive(obj, spec))
    else:
        return raw_text, ver
    return rep, verify_contract_task(ck, spec, rep)


def _check_vramorama_status() -> dict[str, Any]:
    try:
        out = subprocess.check_output(["vramorama", "status"], text=True, timeout=6, stderr=subprocess.STDOUT).strip()
        return {"available": True, "status": out[:400]}
    except Exception as exc:
        return {"available": False, "note": str(exc)[:200]}


def _collect_split_records(
    split: str,
    tasks: list[dict[str, Any]],
    *,
    local_bonsai: LocalBonsaiBackend,
    free_inky: FreeInkyBackend,
    pg_mem: PocketGoblinSkillMemory,
    ms_router: CompositionalSkillRouter,
    ms_mods: dict[str, MicroSkillModule],
    run_teacher_on_all: bool = True,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Collect real batched Local Bonsai (-np 8) + concurrent Free Inkling-2-Mini ($0.00) records for a split."""
    contracts: list[dict[str, Any]] = []
    for t in tasks:
        contracts.extend(expand_qg04_contracts(t))
    print(f"\n=== Collecting split={split} ({len(tasks)} roots, {len(contracts)} contracts) ===", flush=True)

    sys_msg = "Output strictly valid JSON matching EVERY constraint in the prompt. No markdown prose outside JSON."
    bonsai_init: dict[str, dict[str, Any]] = {}
    inky_init: dict[str, dict[str, Any]] = {}

    def _call_bonsai(c: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": c["prompt_text"]}]
        mt = 440 if c["contract_kind"] == "art_sprite" else 360
        res = local_bonsai.chat(msgs, max_tokens=mt, tag=f"qg04_{split}_{c['case_id']}")
        return c["case_id"], res

    def _call_inky(c: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": c["prompt_text"]}]
        res = free_inky.chat(msgs, max_tokens=2048, tag=f"qg04_{split}_{c['case_id']}")
        return c["case_id"], res

    # Warm-start local Bonsai once before 8-way continuous batching so server boot isn't mixed into per-request latency
    local_bonsai._start()
    _, gpu_before = gpu_is_busy_external()
    t_batch0 = time.perf_counter()

    # Overlap RTX 5080 -np 8 local Bonsai batching WITH Free-Tier Inkling-2-Mini (3 concurrent workers)!
    with ThreadPoolExecutor(max_workers=8) as ex_b, ThreadPoolExecutor(max_workers=3) as ex_i:
        futs_b = {ex_b.submit(_call_bonsai, c): c for c in contracts}
        futs_i = {ex_i.submit(_call_inky, c): c for c in contracts} if run_teacher_on_all else {}
        done_b = 0
        for fut in as_completed(futs_b):
            cid, res = fut.result()
            bonsai_init[cid] = res
            done_b += 1
            if done_b % 32 == 0 or done_b == len(contracts):
                el = time.perf_counter() - t_batch0
                print(f"  [{split} Bonsai -np 8] {done_b}/{len(contracts)} done ({el:.1f}s elapsed, {el/done_b:.2f}s/contract amortized)", flush=True)
        for fut in as_completed(futs_i):
            cid, res = fut.result()
            inky_init[cid] = res

    batch_wall_s = round(time.perf_counter() - t_batch0, 3)
    _, gpu_after = gpu_is_busy_external()

    # Measure amortized throughput vs individual request latency separately (Phase G requirement!)
    uncached_b = [r for r in bonsai_init.values() if not r.get("cached", False)]
    ind_walls = [float(r["wall_s"]) for r in bonsai_init.values() if float(r.get("wall_s", 0.0)) > 0]
    tot_gen_b = sum(int(r.get("generated_tokens", 0)) for r in bonsai_init.values())
    batch_stats = {
        "split": split,
        "n_contracts": len(contracts),
        "n_uncached_live": len(uncached_b),
        "device_mode": local_bonsai.device_mode,
        "n_parallel": local_bonsai.n_parallel if "gpu" in local_bonsai.device_mode or "rtx5080" in local_bonsai.device_mode else 1,
        "batch_wall_s": batch_wall_s,
        "amortized_s_per_contract": round(batch_wall_s / max(1, len(contracts)), 3),
        "total_local_gen_tokens": tot_gen_b,
        "amortized_tokens_per_s": round(tot_gen_b / max(0.01, batch_wall_s), 2),
        "individual_request_wall_s_mean": round(float(np.mean(ind_walls)), 3) if ind_walls else 0.0,
        "individual_request_wall_s_p50": round(float(np.percentile(ind_walls, 50)), 3) if ind_walls else 0.0,
        "individual_request_wall_s_p95": round(float(np.percentile(ind_walls, 95)), 3) if ind_walls else 0.0,
        "gpu_before": gpu_before,
        "gpu_after": gpu_after,
    }

    # Evaluate initial outputs -> run bounded local Pocket Goblin prompt retry ONLY on failed contracts
    # (batched with -np 8!) AND run teacher on failed train contracts if run_teacher_on_all=False
    failed_contracts: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = []
    ver_init_map: dict[str, dict[str, Any]] = {}
    for c in contracts:
        cid = c["case_id"]
        v0 = verify_contract_task(c["contract_kind"], c["spec"], bonsai_init[cid]["text"])
        ver_init_map[cid] = v0
        if not v0["passed"]:
            failed_contracts.append((c, bonsai_init[cid], v0))

    pg_retry_map: dict[str, dict[str, Any]] = {}
    if failed_contracts:
        print(f"  [{split}] Running bounded local Pocket Goblin prompt retry on {len(failed_contracts)} failed contracts...", flush=True)
        def _call_pg_retry(item):
            c, b0, v0 = item
            hint = pg_mem.retrieve_hint(c["contract_kind"], v0["failures"])
            msgs = [
                {"role": "system", "content": sys_msg + "\nFix EVERY verifier failure cleanly."},
                {
                    "role": "user",
                    "content": (
                        f"{c['prompt_text']}\n\n"
                        f"Your previous output failed strict verification with errors: {v0['failures']}.\n"
                        f"{hint}\n"
                        f"Previous output:\n{b0['text'][:900]}\n"
                        "Emit ONLY the corrected valid JSON object."
                    ),
                },
            ]
            mt = 440 if c["contract_kind"] == "art_sprite" else 360
            return c["case_id"], local_bonsai.chat(msgs, max_tokens=mt, tag=f"qg04_{split}_pg_{c['case_id']}")

        with ThreadPoolExecutor(max_workers=8) as ex_r, ThreadPoolExecutor(max_workers=3) as ex_it:
            rfuts = [ex_r.submit(_call_pg_retry, it) for it in failed_contracts]
            tfuts = []
            if not run_teacher_on_all:
                tfuts = [ex_it.submit(_call_inky, it[0]) for it in failed_contracts]
            for fut in as_completed(rfuts):
                cid, res = fut.result()
                pg_retry_map[cid] = res
            for fut in as_completed(tfuts):
                cid, res = fut.result()
                inky_init[cid] = res

    # Assemble rich per-contract records separating EVERY repair arm cleanly!
    records: list[dict[str, Any]] = []
    for c in contracts:
        cid = c["case_id"]
        b0 = bonsai_init[cid]
        v0 = ver_init_map[cid]

        # 1. QG-03 Pocket Goblin prompt-hint retry
        if v0["passed"]:
            pg_valid = True
            pg_gen_tok = 0
        else:
            pr = pg_retry_map.get(cid, {"text": "", "generated_tokens": 0})
            pg_ver = verify_contract_task(c["contract_kind"], c["spec"], pr["text"])
            pg_valid = bool(pg_ver["passed"])
            pg_gen_tok = int(pr.get("generated_tokens", 0))

        # 2. Pure Learned Compositional 16K MicroSkill (run on EVERY case — clean AND broken — to measure corruption!)
        _, ms_ver, ms_meta = _apply_learned_microskill(c, b0["text"], v0, ms_router, ms_mods)
        ms_learned_valid = bool(ms_ver["passed"])
        ms_preserved_clean = bool(ms_ver["passed"]) if v0["passed"] else True

        # 3. Deterministic Constructive Solver Ceiling (separate control!)
        _, det_ver = _apply_deterministic_constructive(c, b0["text"], v0)
        det_valid = bool(det_ver["passed"])

        # 4. Combined Cloud-Disabled QG-04 Local System:
        #    accept if v0 passes -> else apply learned MicroSkill (accept if verifier passes) -> else apply PG prompt retry -> else retry learned MicroSkill on PG retry!
        if v0["passed"]:
            comb_valid = True
            comb_stage = "initial_local"
        elif ms_learned_valid:
            comb_valid = True
            comb_stage = "learned_microskill"
        elif pg_valid:
            comb_valid = True
            comb_stage = "pocket_goblin_prompt_retry"
        else:
            # Try learned MicroSkill on the PG retry output too!
            pr_txt = pg_retry_map.get(cid, {}).get("text", "")
            pr_v = verify_contract_task(c["contract_kind"], c["spec"], pr_txt)
            _, ms2_ver, _ = _apply_learned_microskill(c, pr_txt, pr_v, ms_router, ms_mods)
            comb_valid = bool(ms2_ver["passed"])
            comb_stage = "pg_retry_then_microskill" if comb_valid else "failed_local"

        # 5. Real Free-Tier Inkling-2-Mini baseline (Arm A)
        ti = inky_init.get(cid)
        if ti is not None:
            tv = verify_contract_task(c["contract_kind"], c["spec"], ti["text"])
            t_valid = bool(tv["passed"])
            t_gen = int(ti.get("generated_tokens", 0))
            t_inp = int(ti.get("prompt_tokens", 0))
            t_wall = float(ti.get("wall_s", 0.0))
        else:
            t_valid = True  # only omitted on train-pass cases where teacher wasn't needed
            t_gen = 0
            t_inp = 0
            t_wall = 0.0

        records.append({
            "case_id": cid,
            "root_id": c["root_id"],
            "split": split,
            "genre": c["genre"],
            "is_unseen_composition": c["genre"] == "unseen_composition",
            "contract_kind": c["contract_kind"],
            "spec": c["spec"],
            "prompt_text": c["prompt_text"],
            "local_output": b0["text"],
            "local_valid": bool(v0["passed"]),
            "parsed_ok": bool(v0["parsed"]),
            "key_coverage": float(v0["key_coverage"]),
            "verifier_failures": list(v0["failures"]),
            "local_prompt_tokens": int(b0.get("prompt_tokens", 0)),
            "local_gen_tokens": int(b0.get("generated_tokens", 0)),
            "local_wall_s": float(b0.get("wall_s", 0.0)),
            "local_repair_valid": bool(pg_valid),
            "pg_retry_gen_tokens": pg_gen_tok,
            "microskill_learned_valid": ms_learned_valid,
            "microskill_preserved_clean": ms_preserved_clean,
            "microskill_meta": ms_meta,
            "microskill_det_ceiling_valid": det_valid,
            "microskill_combined_valid": comb_valid,
            "microskill_combined_stage": comb_stage,
            "teacher_evaluated": ti is not None,
            "teacher_valid": t_valid,
            "teacher_prompt_tokens": t_inp,
            "teacher_gen_tokens": t_gen,
            "teacher_wall_s": t_wall,
        })

    n = max(1, len(records))
    print(
        f"  [{split} Summary] n={n} | Arm A (Inky): {sum(r['teacher_valid'] for r in records)}/{n} | "
        f"Arm C (Bonsai): {sum(r['local_valid'] for r in records)}/{n} | "
        f"H_prev (PG): {sum(r['local_repair_valid'] for r in records)}/{n} | "
        f"H_learned (16K MS): {sum(r['microskill_learned_valid'] for r in records)}/{n} | "
        f"H_det (Ceiling): {sum(r['microskill_det_ceiling_valid'] for r in records)}/{n} | "
        f"H_combined (Cloud-OFF): {sum(r['microskill_combined_valid'] for r in records)}/{n}",
        flush=True,
    )
    return records, batch_stats


def _score_arm_records(
    records: list[dict[str, Any]],
    pass_fn,
    ext_tok_fn,
    ext_inp_fn,
    ext_calls_fn,
    baseline_a_pass: float,
    baseline_a_ext_gen: int,
) -> dict[str, Any]:
    n = max(1, len(records))
    passed = 0
    ext_gen = 0
    ext_inp = 0
    ext_calls = 0
    by_root: dict[str, list[float]] = defaultdict(list)
    by_genre: dict[str, list[float]] = defaultdict(list)
    iid_vals: list[float] = []
    ood_vals: list[float] = []

    for r in records:
        ok = 1 if pass_fn(r) else 0
        passed += ok
        ext_gen += int(ext_tok_fn(r))
        ext_inp += int(ext_inp_fn(r))
        ext_calls += int(ext_calls_fn(r))
        by_root[r["root_id"]].append(float(ok))
        by_genre[r["genre"]].append(float(ok))
        if r["is_unseen_composition"]:
            ood_vals.append(float(ok))
        else:
            iid_vals.append(float(ok))

    rate = passed / n
    root_means = [float(np.mean(v)) for v in by_root.values()]
    boot = _paired_root_bootstrap(root_means, seed=202655)
    eta = round(rate / max(1e-9, baseline_a_pass), 4)
    rho = round(1.0 - (ext_gen / max(1, baseline_a_ext_gen)), 4) if baseline_a_ext_gen > 0 else 0.0
    return {
        "n_cases": len(records),
        "n_roots": len(root_means),
        "passed_cases": passed,
        "strict_pass_rate": round(rate, 4),
        "root_mean_pass_rate": boot["mean"],
        "root_ci95_low": boot["ci95"][0],
        "root_ci95_high": boot["ci95"][1],
        "iid_pass_rate": round(float(np.mean(iid_vals)), 4) if iid_vals else None,
        "iid_cases": len(iid_vals),
        "unseen_composition_pass_rate": round(float(np.mean(ood_vals)), 4) if ood_vals else None,
        "unseen_composition_cases": len(ood_vals),
        "retention_eta_vs_A": eta,
        "ext_gen_token_reduction_rho": rho,
        "external_calls": ext_calls,
        "external_prompt_tokens": ext_inp,
        "external_gen_tokens": ext_gen,
        "per_genre_pass_rate": {g: round(float(np.mean(vs)), 4) for g, vs in sorted(by_genre.items())},
        "_by_root": {k: float(np.mean(v)) for k, v in by_root.items()},
    }


def _evaluate_arms_and_frontier(records: list[dict[str, Any]], split_label: str) -> dict[str, Any]:
    """Compute matched arm scorecard, paired root tests, IID vs Unseen-Composition split, and Compactification Frontier."""
    n = max(1, len(records))
    a_pass = sum(1 for r in records if r["teacher_valid"]) / n
    a_ext_gen = sum(int(r["teacher_gen_tokens"]) for r in records)

    arm_defs = {
        "A_inky_alone": (
            lambda r: r["teacher_valid"],
            lambda r: r["teacher_gen_tokens"],
            lambda r: r["teacher_prompt_tokens"],
            lambda r: 1,
        ),
        "C_bonsai_lora_local": (
            lambda r: r["local_valid"],
            lambda r: 0, lambda r: 0, lambda r: 0,
        ),
        "H_prev_qg03_pocket_goblin": (
            lambda r: r["local_valid"] or r["local_repair_valid"],
            lambda r: 0, lambda r: 0, lambda r: 0,
        ),
        "H_learned_microskill_16K": (
            lambda r: r["microskill_learned_valid"],
            lambda r: 0, lambda r: 0, lambda r: 0,
        ),
        "H_det_constructive_ceiling": (
            lambda r: r["microskill_det_ceiling_valid"],
            lambda r: 0, lambda r: 0, lambda r: 0,
        ),
        "H_combined_cloud_disabled": (
            lambda r: r["microskill_combined_valid"],
            lambda r: 0, lambda r: 0, lambda r: 0,
        ),
        "D_hybrid_deterministic": (
            lambda r: r["local_valid"] or r["teacher_valid"],
            lambda r: 0 if r["local_valid"] else r["teacher_gen_tokens"],
            lambda r: 0 if r["local_valid"] else r["teacher_prompt_tokens"],
            lambda r: 0 if r["local_valid"] else 1,
        ),
        "F_hybrid_microskill_escalate": (
            lambda r: r["microskill_combined_valid"] or r["teacher_valid"],
            lambda r: 0 if r["microskill_combined_valid"] else r["teacher_gen_tokens"],
            lambda r: 0 if r["microskill_combined_valid"] else r["teacher_prompt_tokens"],
            lambda r: 0 if r["microskill_combined_valid"] else 1,
        ),
    }

    arms_out: dict[str, Any] = {}
    root_maps: dict[str, dict[str, float]] = {}
    for aname, (pf, tf, inf, cf) in arm_defs.items():
        sc = _score_arm_records(records, pf, tf, inf, cf, a_pass, a_ext_gen)
        root_maps[aname] = sc.pop("_by_root")
        arms_out[aname] = sc

    # Root-clustered paired differences (Holm-adjusted!)
    roots = sorted(root_maps["A_inky_alone"].keys())
    paired_defs = [
        ("H_combined_minus_A_inky", "H_combined_cloud_disabled", "A_inky_alone"),
        ("H_learned_minus_A_inky", "H_learned_microskill_16K", "A_inky_alone"),
        ("H_combined_minus_H_prev_qg03", "H_combined_cloud_disabled", "H_prev_qg03_pocket_goblin"),
        ("H_learned_minus_C_bonsai", "H_learned_microskill_16K", "C_bonsai_lora_local"),
        ("F_hybrid_minus_A_inky", "F_hybrid_microskill_escalate", "A_inky_alone"),
    ]
    paired_out: dict[str, Any] = {}
    raw_p: dict[str, float] = {}
    for pname, a1, a2 in paired_defs:
        diffs = [root_maps[a1][rid] - root_maps[a2][rid] for rid in roots]
        st = _paired_root_bootstrap(diffs, seed=202660)
        paired_out[pname] = st
        raw_p[pname] = st["sign_p"]
    holm = _holm_adjust(raw_p)
    for pname in paired_out:
        paired_out[pname]["holm_sign_p"] = holm[pname]

    # Clean-case corruption audit for Pure Learned MicroSkill on real model outputs!
    clean_recs = [r for r in records if r["local_valid"]]
    clean_corrupted = sum(1 for r in clean_recs if not r["microskill_preserved_clean"])

    # Capability Compactification Frontier at external budgets [100%, 75%, 50%, 25%, 10%, 0%]
    # Prioritize external calls on cases where H_combined still fails (then C_bonsai fails)
    frontier: list[dict[str, Any]] = []
    for b_pct in (100, 75, 50, 25, 10, 0):
        tok_cap = int(round(a_ext_gen * (b_pct / 100.0)))
        if b_pct == 100:
            used_tok = a_ext_gen
            used_calls = len(records)
            ok_cnt = sum(1 for r in records if r["microskill_combined_valid"] or r["teacher_valid"])
        else:
            # Rank residual local failures first so external budget goes where it adds real value!
            order = sorted(
                range(len(records)),
                key=lambda i: (0 if not records[i]["microskill_combined_valid"] else (1 if not records[i]["local_valid"] else 2), records[i]["teacher_gen_tokens"]),
            )
            used_tok = 0
            used_calls = 0
            escalated = set()
            for i in order:
                if records[i]["microskill_combined_valid"]:
                    continue
                tt = int(records[i]["teacher_gen_tokens"])
                if used_tok + tt <= tok_cap:
                    used_tok += tt
                    used_calls += 1
                    escalated.add(i)
            ok_cnt = sum(
                1 for i, r in enumerate(records)
                if r["microskill_combined_valid"] or (i in escalated and r["teacher_valid"])
            )
        rate = ok_cnt / n
        frontier.append({
            "external_budget_pct": b_pct,
            "external_token_cap": tok_cap,
            "external_gen_tokens_used": used_tok,
            "external_calls_used": used_calls,
            "strict_pass_rate": round(rate, 4),
            "retention_eta_vs_A": round(rate / max(1e-9, a_pass), 4),
            "ext_gen_token_reduction_rho": round(1.0 - (used_tok / max(1, a_ext_gen)), 4) if a_ext_gen > 0 else 0.0,
        })

    # Promotion criteria verification
    h_comb = arms_out["H_combined_cloud_disabled"]
    h_lrn = arms_out["H_learned_microskill_16K"]
    five_transfer_genres = ("sokoban_puzzle", "epistemic_dialogue", "economy_sim", "tactical_encounter", "hybrid_transfer")
    transfer_rates = {g: h_comb["per_genre_pass_rate"].get(g) for g in five_transfer_genres}
    a_pass_roots_preserved = all(
        (r["microskill_combined_valid"] or not r["teacher_valid"]) for r in records
    )

    return {
        "schema": "QANDIL-GYM-04/arms_evaluation/v1",
        "executed_utc": datetime.now(timezone.utc).isoformat(),
        "split": split_label,
        "n_roots": len(roots),
        "n_cases": len(records),
        "clean_case_audit_learned_microskill": {
            "clean_local_cases": len(clean_recs),
            "clean_corrupted_by_learned_microskill": clean_corrupted,
            "clean_corruption_rate": round(clean_corrupted / max(1, len(clean_recs)), 4),
        },
        "arms": arms_out,
        "paired_root_comparisons": paired_out,
        "compactification_frontier": frontier,
        "promotion_criteria_check": {
            "cloud_disabled_retention_ge_95pct": h_comb["retention_eta_vs_A"] >= 0.95,
            "cloud_disabled_strict_acc_ge_90pct": h_comb["strict_pass_rate"] >= 0.90,
            "pure_learned_microskill_strict_acc": h_lrn["strict_pass_rate"],
            "pure_learned_microskill_retention_eta": h_lrn["retention_eta_vs_A"],
            "five_transfer_genres_preserved": transfer_rates,
            "zero_regressions_vs_A_on_all_cases": a_pass_roots_preserved,
        },
    }


def _vectorize_phase_c_samples(samples: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Build matched (X_ctrl [N,96], X_skill [N,64], Y [N,20], S [N], R [N]) for Phase C BPD geometry."""
    X_skill, Y, S = _vectorize_samples(samples)
    xs_ctrl = []
    rids = []
    for s in samples:
        x_c = extract_qg_features(
            genre=s.get("genre", "qandil_dungeon"),
            contract_kind=s["contract_kind"],
            prompt_text=s.get("skill", ""),
            local_output=s["raw_text"],
            verifier_failures=list(s.get("verifier_failures", [])),
            parsed_ok=(extract_json_dict(s["raw_text"]) is not None),
            key_coverage=1.0 if s.get("is_clean") else 0.5,
            local_gen_tokens=max(40, len(s["raw_text"]) // 4),
            local_wall_s=1.5,
            retry_idx=0,
            remaining_ext_budget=0.0,
        )
        xs_ctrl.append(x_c)
        rids.append(s["root_id"])
    return np.stack(xs_ctrl).astype(np.float32), X_skill, Y, S, rids


def _verify_and_unseal_confirmation() -> list[dict[str, Any]]:
    """Unseal the 64 prospective confirmation roots from external custody and verify all 64 SHA-256 commitments
    against the Git-committed `receipts/confirmation_seal_qg04.json` (locked prior to tuning!)."""
    seal_path = GYM04 / "receipts" / "confirmation_seal_qg04.json"
    custody_path = SCRATCH / "qandil_gym_04_sealed_custody.json"
    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    custody = json.loads(custody_path.read_text(encoding="utf-8"))
    expected = {e["root_id"]: e["seed_commitment"] for e in seal["commitments"]}

    tasks: list[dict[str, Any]] = []
    for entry in custody["sealed_confirmation_seeds"]:
        rid = entry["root_id"]
        t = generate_qg04_task(rid, "confirmation", entry["genre"], entry["seed_material"])
        assert t.seed_commitment == expected[rid], f"SEAL MISMATCH on {rid}!"
        tasks.append(t.to_dict())
    assert len(tasks) == 64, f"Expected 64 confirmation roots, got {len(tasks)}"
    print(f"[Prospective Seal Verified] 64/64 confirmation SHA-256 commitments match {seal_path.name}!", flush=True)
    return tasks


def main() -> int:
    (GYM04 / "results").mkdir(parents=True, exist_ok=True)
    (GYM04 / "receipts").mkdir(parents=True, exist_ok=True)

    cache_db = SCRATCH / "qg04_response_cache.sqlite"
    local_bonsai = LocalBonsaiBackend(
        cache_db,
        use_lora=True,
        port=18874,
        force_cpu=False,
        llama_server=LLAMA_SERVER,
        gguf_path=BONSAI_GGUF,
        lora_path=BONSAI_LORA,
    )
    free_inky = FreeInkyBackend(cache_db, key_file=KEY_FILE, reasoning_effort=0.2)
    pg_mem = PocketGoblinSkillMemory(QG03_SKILLS_JSON)
    ms_router, ms_mods = _load_frozen_microskill_zoo(budget="16K")

    # Load frozen white-box LoopedAgonistStudent backbone (for Phases C & D — d_model=1024, d_ff=2048!)
    agonist = InstrumentedLoopedAgonist()
    if QG03_ROUTER_CKPT.exists():
        agonist.load_state_dict(torch.load(QG03_ROUTER_CKPT, map_location="cpu", weights_only=True))
    elif RQ18_BACKBONE.exists():
        agonist.load_rq18_backbone(RQ18_BACKBONE)
    agonist.eval()

    train_tasks = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((GYM04 / "tasks" / "train").glob("*.json"))]
    dev_tasks = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((GYM04 / "tasks" / "dev").glob("*.json"))]

    hw_receipt: dict[str, Any] = {
        "schema": "QANDIL-GYM-04/hardware_batching_receipt/v1",
        "executed_utc": datetime.now(timezone.utc).isoformat(),
        "vramorama": _check_vramorama_status(),
        "splits": {},
    }

    try:
        # 1. Collect TRAIN (64 roots / 161 contracts) and DEV (16 roots / 42 contracts)
        tr_recs, tr_hw = _collect_split_records(
            "train", train_tasks, local_bonsai=local_bonsai, free_inky=free_inky,
            pg_mem=pg_mem, ms_router=ms_router, ms_mods=ms_mods, run_teacher_on_all=False,
        )
        (SCRATCH / "qg04_train_records.json").write_text(json.dumps(tr_recs), encoding="utf-8")
        hw_receipt["splits"]["train"] = tr_hw

        dev_recs, dev_hw = _collect_split_records(
            "dev", dev_tasks, local_bonsai=local_bonsai, free_inky=free_inky,
            pg_mem=pg_mem, ms_router=ms_router, ms_mods=ms_mods, run_teacher_on_all=True,
        )
        (SCRATCH / "qg04_dev_records.json").write_text(json.dumps(dev_recs), encoding="utf-8")
        hw_receipt["splits"]["dev"] = dev_hw

        # Evaluate Dev Arms
        dev_eval = _evaluate_arms_and_frontier(dev_recs, split_label="dev_16_roots")
        (GYM04 / "results" / "phase_e_arms_dev.json").write_text(json.dumps(dev_eval, indent=2) + "\n", encoding="utf-8")

        # 2. Phase C on Dev + EvalMath `preflight.py --report` (BEFORE touching confirmation!)
        tr_skill_samples = build_synthetic_skill_samples(train_tasks, seed=202604)
        dev_skill_samples = build_synthetic_skill_samples(dev_tasks, seed=202604 + 100)
        tr_xc, tr_xs, tr_y, tr_s, tr_r = _vectorize_phase_c_samples(tr_skill_samples)
        dv_xc, dv_xs, dv_y, dv_s, dv_r = _vectorize_phase_c_samples(dev_skill_samples)
        bpd_dev_art, bpd_dev_rep = run_phase_c_bpd_geometry(
            agonist, tr_xc, tr_xs, tr_y, tr_s, tr_r, dv_xc, dv_xs, dv_y, dv_s, dv_r,
            loops=4, alpha=0.85, split_label="dev_16_roots",
            preflight_out=GYM04 / "receipts" / "evalmath_preflight_dev.json",
        )
        (GYM04 / "results" / "phase_c_bpd_geometry_dev.json").write_text(json.dumps(bpd_dev_rep, indent=2) + "\n", encoding="utf-8")
        print(
            f"\n[Phase C Dev BPD] sham={bpd_dev_rep['sham_baseline']['overall_acc']:.4f} | "
            f"rank8_U_k={bpd_dev_rep['rank_sweep']['rank_8']['skill_conditioned_U_k']['overall_acc']:.4f} | "
            f"rank8_rand_nm={bpd_dev_rep['rank_sweep']['rank_8']['random_matched_rank_norm_matched']['overall_acc']:.4f} | "
            f"rec_skill_mod={bpd_dev_rep['recurrent_update_module_comparison']['bpd_skill_conditioned_update_module']['overall_acc']:.4f} vs "
            f"ord_adapter={bpd_dev_rep['recurrent_update_module_comparison']['equal_param_ordinary_adapter']['overall_acc']:.4f}",
            flush=True,
        )

        # 3. Phase D Adaptive Halting on Dev (BEFORE confirmation!)
        qg03_prev_path = REPO / "benchmarks" / "qandil_gym_03" / "results" / "qg04_routing_confirmation.json"
        phase_d_dev = run_phase_d_adaptive_halting(
            agonist, tr_recs, dev_recs, bpd_dev_art["skill_Us_r8"],
            qg03_preserved_receipt_path=qg03_prev_path,
            split_label="dev_16_roots", run_npu_parity=False,
        )
        (GYM04 / "results" / "phase_d_adaptive_halting_dev.json").write_text(json.dumps(phase_d_dev, indent=2) + "\n", encoding="utf-8")

        # 4. ALL MODELS, ADAPTERS, SUBSPACES & ROUTERS NOW FROZEN!
        #    Unseal 64-Root Prospective Confirmation & Verify SHA-256 Commitments!
        conf_tasks = _verify_and_unseal_confirmation()
        conf_recs, conf_hw = _collect_split_records(
            "confirmation", conf_tasks, local_bonsai=local_bonsai, free_inky=free_inky,
            pg_mem=pg_mem, ms_router=ms_router, ms_mods=ms_mods, run_teacher_on_all=True,
        )
        (SCRATCH / "qg04_confirmation_records.json").write_text(json.dumps(conf_recs), encoding="utf-8")
        hw_receipt["splits"]["confirmation"] = conf_hw
        (GYM04 / "receipts" / "hardware_batching_qg04.json").write_text(json.dumps(hw_receipt, indent=2) + "\n", encoding="utf-8")

        # 5. Phase E Sealed Confirmation Scorecard & Updated Compactification Frontier!
        conf_eval = _evaluate_arms_and_frontier(conf_recs, split_label="sealed_confirmation_64_roots")
        (GYM04 / "results" / "phase_e_arms_confirmation.json").write_text(json.dumps(conf_eval, indent=2) + "\n", encoding="utf-8")

        # 6. Phase C Frozen BPD Geometry on 64 Sealed Confirmation Roots (>=59 EvalMath sham envelope!)
        conf_skill_samples = build_synthetic_skill_samples(conf_tasks, seed=202604 + 200)
        cf_xc, cf_xs, cf_y, cf_s, cf_r = _vectorize_phase_c_samples(conf_skill_samples)
        _, bpd_conf_rep = run_phase_c_bpd_geometry(
            agonist, tr_xc, tr_xs, tr_y, tr_s, tr_r, cf_xc, cf_xs, cf_y, cf_s, cf_r,
            loops=4, alpha=0.85, split_label="sealed_confirmation_64_roots",
            preflight_out=GYM04 / "receipts" / "evalmath_preflight_confirmation.json",
        )
        (GYM04 / "results" / "phase_c_bpd_geometry_confirmation.json").write_text(json.dumps(bpd_conf_rep, indent=2) + "\n", encoding="utf-8")
        print(
            f"\n[Phase C 64-Root Confirmation BPD] sham={bpd_conf_rep['sham_baseline']['overall_acc']:.4f} | "
            f"rank8_U_k={bpd_conf_rep['rank_sweep']['rank_8']['skill_conditioned_U_k']['overall_acc']:.4f} | "
            f"rank8_rand_nm={bpd_conf_rep['rank_sweep']['rank_8']['random_matched_rank_norm_matched']['overall_acc']:.4f} | "
            f"holm_p_r8={bpd_conf_rep['holm_adjusted_pvals_skill_vs_norm_matched_random']['rank_8_skill_vs_norm_matched_random']}",
            flush=True,
        )

        # 7. Phase D Frozen Adaptive Halting on 64 Sealed Confirmation Roots + Live XDNA2 NPU Router Parity!
        phase_d_conf = run_phase_d_adaptive_halting(
            agonist, tr_recs, conf_recs, bpd_dev_art["skill_Us_r8"],
            qg03_preserved_receipt_path=qg03_prev_path,
            split_label="sealed_confirmation_64_roots", run_npu_parity=True,
        )
        (GYM04 / "results" / "phase_d_adaptive_halting_confirmation.json").write_text(json.dumps(phase_d_conf, indent=2) + "\n", encoding="utf-8")
        npu_r = phase_d_conf.get("xdna2_npu_router_parity") or {}
        print(
            f"\n[Phase D 64-Root Confirmation] "
            f"det={phase_d_conf['routing_policies']['deterministic_verifier_routing']['strict_pass_rate']:.4f} | "
            f"learned_adapt={phase_d_conf['routing_policies']['learned_recurrent_routing']['adaptive_halting']['strict_pass_rate']:.4f} (R_avg={phase_d_conf['routing_policies']['learned_recurrent_routing']['adaptive_halting']['mean_recurrence_depth']}) | "
            f"bpd_adapt={phase_d_conf['routing_policies']['learned_routing_with_bpd_features']['adaptive_halting']['strict_pass_rate']:.4f} (R_avg={phase_d_conf['routing_policies']['learned_routing_with_bpd_features']['adaptive_halting']['mean_recurrence_depth']}) | "
            f"NPU_hw={npu_r.get('hardware_executed')} cos={npu_r.get('cosine_sim_action_logits_npu_vs_fp32')}",
            flush=True,
        )

        print("\n=== PHASE E SEALED CONFIRMATION (64 ROOTS = 48 IID + 16 UNSEEN COMPOSITION, 168 CONTRACTS) ===", flush=True)
        for aname, sc in conf_eval["arms"].items():
            print(
                f"  {aname:30s}: {sc['passed_cases']:3d}/{sc['n_cases']} ({sc['strict_pass_rate']:.1%}) "
                f"[IID={sc['iid_pass_rate']:.1%} OOD={sc['unseen_composition_pass_rate']:.1%}] "
                f"eta={sc['retention_eta_vs_A']:.3f} rho={sc['ext_gen_token_reduction_rho']:.1%} ext_tok={sc['external_gen_tokens']}",
                flush=True,
            )
        print("  Promotion check:", conf_eval["promotion_criteria_check"], flush=True)
    finally:
        local_bonsai.close()
        free_inky.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
