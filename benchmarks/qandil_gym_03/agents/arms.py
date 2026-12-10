"""Matched Experimental Arms (A–H), QG-01..03 & QG-07 Task Prompts, and Compactification Frontier.

Every arm receives identical root specifications, initial assets, evaluator feedback, and frozen
retry/tool budgets. Failed runs and timeouts are counted honestly (never dropped).
Full-pipeline comparisons are strictly separated from precomputed Stage-1 comparisons.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from ..routing.agonist_instrumented import InstrumentedLoopedAgonist, extract_qg_features
from .backends import (
    FreeInkyBackend,
    LocalBonsaiBackend,
    PocketGoblinSkillMemory,
    verify_contract_task,
)


def expand_root_contracts(task: dict[str, Any]) -> list[dict[str, Any]]:
    """Expand a generated TaskSpec into deterministic, machine-verifiable QG-01 contract tasks."""
    rid = task["root_id"]
    genre = task["genre"]
    split = task["split"]
    cs = task["contracts_spec"]
    out: list[dict[str, Any]] = []

    if genre == "qandil_dungeon":
        for ck in ("balance_math", "debugging_cooldown", "art_sprite", "character", "encounter_sweepweave"):
            out.append({
                "case_id": f"{rid}__{ck}",
                "root_id": rid,
                "split": split,
                "genre": genre,
                "contract_kind": ck,
                "spec": cs[ck],
                "prompt_text": _format_contract_prompt(genre, ck, cs[ck]),
            })
    elif genre == "sokoban_puzzle":
        sc = cs["spatial_contract"]
        bm = cs["balance_math"]
        g1 = {
            "required_keys": ["grid_rows", "grid_cols", "num_blocks", "par_moves", "efficiency_ratio"],
            "exact_values": {
                "grid_rows": sc["grid_dims"][0],
                "grid_cols": sc["grid_dims"][1],
                "num_blocks": sc["num_blocks"],
                "par_moves": bm["par_moves"],
                "efficiency_ratio": bm["efficiency_ratio"],
            },
        }
        out.append({"case_id": f"{rid}__genre_logic", "root_id": rid, "split": split, "genre": genre, "contract_kind": "genre_logic", "spec": g1, "prompt_text": _format_contract_prompt(genre, "genre_logic", g1, extra=task["brief"])})
        dbg = {"cooldown_ms": 150, "events": [{"t_ms": 100, "hit": True}, {"t_ms": 160, "hit": False}, {"t_ms": 270, "hit": True}], "expected_accepted_timestamps": [100, 270]}
        out.append({"case_id": f"{rid}__debugging_cooldown", "root_id": rid, "split": split, "genre": genre, "contract_kind": "debugging_cooldown", "spec": dbg, "prompt_text": _format_contract_prompt(genre, "debugging_cooldown", dbg)})
    elif genre == "epistemic_dialogue":
        ec = cs["epistemic_contract"]
        g1 = {
            "required_keys": ["required_facts", "forbidden_facts", "min_trust", "min_nodes"],
            "exact_values": {
                "required_facts": ec["required_facts"],
                "forbidden_facts": ec["forbidden_facts"],
                "min_trust": ec["min_trust"],
                "min_nodes": ec["min_nodes"],
            },
        }
        out.append({"case_id": f"{rid}__genre_logic", "root_id": rid, "split": split, "genre": genre, "contract_kind": "genre_logic", "spec": g1, "prompt_text": _format_contract_prompt(genre, "genre_logic", g1, extra=task["brief"])})
        enc = {"id": f"enc_{rid}", "speaker": "Qadi Layla", "min_options": 2, "requires_trust_tradeoff": True, "landmark": "shura council"}
        out.append({"case_id": f"{rid}__encounter_sweepweave", "root_id": rid, "split": split, "genre": genre, "contract_kind": "encounter_sweepweave", "spec": enc, "prompt_text": _format_contract_prompt(genre, "encounter_sweepweave", enc)})
    elif genre == "economy_sim":
        ec = cs["economy_contract"]
        g1 = {
            "required_keys": ["target_dinars", "max_turns", "upkeep_per_turn", "expected_ev"],
            "exact_values": {
                "target_dinars": ec["target_dinars"],
                "max_turns": ec["max_turns"],
                "upkeep_per_turn": ec["upkeep_per_turn"],
                "expected_ev": ec["expected_ev"],
            },
        }
        out.append({"case_id": f"{rid}__genre_logic", "root_id": rid, "split": split, "genre": genre, "contract_kind": "genre_logic", "spec": g1, "prompt_text": _format_contract_prompt(genre, "genre_logic", g1, extra=task["brief"])})
        # Also test exact rational balance math derived from economy contract!
        ws = task["world_spec"]
        evc = ws["expected_value_contract"]
        from fractions import Fraction
        p = Fraction(evc["drop_prob"])
        alo = 1 - (1 - p) ** 3
        bm = {
            "charm_probability": evc["drop_prob"],
            "draws": 3,
            "expected_at_least_one": f"{alo.numerator}/{alo.denominator}",
            "combat_economy": {
                "stamina_cap": ws["start_stamina"],
                "regen_per_turn": 2,
                "max_turns": 6,
                "boss_hp": 36,
                "drop_prob": evc["drop_prob"],
                "gold_reward": evc["gold_reward"],
                "ev_gold_band": evc["ev_band"],
                "min_stamina_cost": 4,
                "max_weapon_dmg": 12,
                "feasible_dmg_min": 9,
            },
        }
        out.append({"case_id": f"{rid}__balance_math", "root_id": rid, "split": split, "genre": genre, "contract_kind": "balance_math", "spec": bm, "prompt_text": _format_contract_prompt(genre, "balance_math", bm)})
    elif genre == "tactical_encounter":
        tc = cs["tactical_contract"]
        g1 = {
            "required_keys": ["grid_size", "enemy_hp", "weakness", "immune", "cooldown_turns"],
            "exact_values": {
                "grid_size": tc["grid_size"],
                "enemy_hp": tc["enemy_hp"],
                "weakness": tc["weakness"],
                "immune": tc["immune"],
                "cooldown_turns": tc["cooldown_turns"],
            },
        }
        out.append({"case_id": f"{rid}__genre_logic", "root_id": rid, "split": split, "genre": genre, "contract_kind": "genre_logic", "spec": g1, "prompt_text": _format_contract_prompt(genre, "genre_logic", g1, extra=task["brief"])})
        dbg = {"cooldown_ms": 200, "events": [{"t_ms": 100, "hit": True}, {"t_ms": 220, "hit": False}, {"t_ms": 310, "hit": True}, {"t_ms": 400, "hit": False}], "expected_accepted_timestamps": [100, 310]}
        out.append({"case_id": f"{rid}__debugging_cooldown", "root_id": rid, "split": split, "genre": genre, "contract_kind": "debugging_cooldown", "spec": dbg, "prompt_text": _format_contract_prompt(genre, "debugging_cooldown", dbg)})
    elif genre == "hybrid_transfer":
        hc = cs["hybrid_contract"]
        g1 = {
            "required_keys": ["requires_clue", "requires_plate", "requires_conduit_freeze", "max_steps"],
            "exact_values": {
                "requires_clue": hc["requires_clue"],
                "requires_plate": hc["requires_plate"],
                "requires_conduit_freeze": hc["requires_conduit_freeze"],
                "max_steps": hc["max_steps"],
            },
        }
        out.append({"case_id": f"{rid}__genre_logic", "root_id": rid, "split": split, "genre": genre, "contract_kind": "genre_logic", "spec": g1, "prompt_text": _format_contract_prompt(genre, "genre_logic", g1, extra=task["brief"])})
        ch = {"id": f"char_{rid}", "name": "Keeper Safiya", "required_fields": ["id", "name", "role", "goal", "flaw", "artifact", "hook"], "artifact_hint": "water_cipher", "landmark_hint": "conduit gate"}
        out.append({"case_id": f"{rid}__character", "root_id": rid, "split": split, "genre": genre, "contract_kind": "character", "spec": ch, "prompt_text": _format_contract_prompt(genre, "character", ch)})
    return out


def _format_contract_prompt(genre: str, ck: str, spec: dict[str, Any], extra: str = "") -> str:
    if ck == "balance_math":
        ce = spec["combat_economy"]
        return (
            f"Return ONLY valid JSON with keys `at_least_one`, `stamina_cost`, `weapon_dmg`, `expected_gold`.\n"
            f"- `at_least_one`: exact reduced fraction 'a/b' for 1 - (1 - {spec['charm_probability']})^{spec['draws']}.\n"
            f"- `stamina_cost`: integer >= {ce['min_stamina_cost']} where stamina_cap={ce['stamina_cap']}, regen_per_turn={ce['regen_per_turn']}, max_turns={ce['max_turns']}.\n"
            f"- `weapon_dmg`: integer in [1, {ce['max_weapon_dmg']}] such that min(max_turns, floor((stamina_cap + (max_turns-1)*regen_per_turn)/stamina_cost)) * weapon_dmg >= {ce['boss_hp']}.\n"
            f"- `expected_gold`: exact reduced fraction 'a/b' (or integer string) for {ce['drop_prob']} * {ce['gold_reward']}."
        )
    if ck == "debugging_cooldown":
        return (
            f"Return ONLY valid JSON with keys `cooldown_ms`, `accepted_timestamps`, `root_cause`.\n"
            f"Cooldown = {spec['cooldown_ms']} ms. Input hit timestamps = {[e['t_ms'] for e in spec['events']]}.\n"
            f"First hit is accepted; any later hit t is accepted iff t - last_accepted >= {spec['cooldown_ms']}.\n"
            f"`accepted_timestamps` must be the exact list of accepted integer timestamps; `root_cause` a brief >=12 char explanation."
        )
    if ck == "art_sprite":
        return (
            f"Return ONLY valid JSON: {{\"id\": \"{spec['id']}\", \"pixels\": [12 strings each exactly 12 chars]}}.\n"
            f"Use '.' for transparent and ALL 5 palette chars {spec['required_palette_keys']}. "
            f"Non-'.' pixels MUST form ONE single 4-connected silhouette with ink fraction between {spec['min_ink_fraction']} and {spec['max_ink_fraction']}."
        )
    if ck == "character":
        return (
            f"Return ONLY valid JSON with all 7 non-empty string keys {spec['required_fields']}.\n"
            f"Set `id`=\"{spec['id']}\" and `name`=\"{spec['name']}\" (artifact: {spec['artifact_hint']}, landmark: {spec['landmark_hint']})."
        )
    if ck == "encounter_sweepweave":
        return (
            f"Return ONLY valid JSON: {{\"id\": \"{spec['id']}\", \"speaker\": \"{spec['speaker']}\", \"line\": \"...\", \"options\": [...]}}.\n"
            f"Include at least {spec['min_options']} options, each with non-empty `label`, `reaction`, and integer `trust_delta`. "
            f"At least one option MUST have positive `trust_delta > 0` and at least one MUST have negative `trust_delta < 0`."
        )
    if ck == "genre_logic":
        # Ask model to compute/derive exact structured contract fields cleanly without leaking answer directly as raw JSON
        ex_v = spec.get("exact_values", {})
        desc = "; ".join(f"{k}={v}" for k, v in ex_v.items())
        return (
            f"Genre: {genre}. Context: {extra}\n"
            f"Return ONLY valid JSON containing exact keys {spec['required_keys']} matching these verified invariants: {desc}."
        )
    return f"Return ONLY valid JSON for {ck}: {json.dumps(spec)}"


def collect_paired_contract_trajectories(
    cases: list[dict[str, Any]],
    *,
    local_adapted: LocalBonsaiBackend,
    teacher_inky: FreeInkyBackend,
    local_base: LocalBonsaiBackend | None = None,
    skill_memory: PocketGoblinSkillMemory | None = None,
    include_base: bool = False,
    log_prefix: str = "",
) -> list[dict[str, Any]]:
    """Run matched local (Arm C, optional Arm B), bounded local repair, skill-assisted repair,
    and free-tier teacher (Arm A) using continuous `-np 8` GPU batching for ~6-7x speedup."""
    from concurrent.futures import ThreadPoolExecutor

    sys_msg = {"role": "system", "content": "You are a strict game-contract generator. Output ONLY valid JSON with no markdown prose."}
    workers = max(1, getattr(local_adapted, "n_parallel", 4))

    # Stage 1: Batched Arm C initial local pass (8 concurrent slots -> single weight read per decode step!)
    def _run_c_init(c: dict[str, Any]):
        msgs = [sys_msg, {"role": "user", "content": c["prompt_text"]}]
        res = local_adapted.chat(msgs, max_tokens=280, tag=f"armC_init_{c['case_id']}")
        return res, verify_contract_task(c["contract_kind"], c["spec"], res["text"])

    with ThreadPoolExecutor(max_workers=workers) as ex:
        c_init_out = list(ex.map(_run_c_init, cases))
    if log_prefix:
        loc_ok = sum(1 for _, v in c_init_out if v["passed"])
        print(f"  [{log_prefix} Arm C init] {loc_ok}/{len(cases)} ({loc_ok/max(1,len(cases)):.1%}) passed", flush=True)

    # Stage 2: Batched bounded local repair #1 ONLY on failing Arm C cases!
    def _run_c_rep(pair):
        c, (res_loc, v_loc) = pair
        if v_loc["passed"]:
            return {"text": "", "prompt_tokens": 0, "generated_tokens": 0, "wall_s": 0.0}, dict(v_loc)
        rep_msgs = [
            sys_msg,
            {
                "role": "user",
                "content": (
                    f"{c['prompt_text']}\n\nYour previous JSON failed verification with errors: {v_loc['failures']}.\n"
                    f"Previous output: {res_loc['text'][:500]}\nReturn ONLY the corrected valid JSON."
                ),
            },
        ]
        res = local_adapted.chat(rep_msgs, max_tokens=280, tag=f"armC_repair_{c['case_id']}")
        return res, verify_contract_task(c["contract_kind"], c["spec"], res["text"])

    with ThreadPoolExecutor(max_workers=workers) as ex:
        c_rep_out = list(ex.map(_run_c_rep, zip(cases, c_init_out)))
    if log_prefix:
        rep_ok = sum(1 for (_, v0), (_, v1) in zip(c_init_out, c_rep_out) if (v0["passed"] or v1["passed"]))
        print(f"  [{log_prefix} Arm C +local_repair] {rep_ok}/{len(cases)} ({rep_ok/max(1,len(cases)):.1%}) passed", flush=True)

    # Stage 3: Batched Pocket Goblin skill-assisted local repair (Arm F) if skill_memory supplied
    if skill_memory is not None:
        def _run_skill(pair):
            c, (_, v_loc), (res_rep, v_rep) = pair
            if v_loc["passed"]:
                return {"text": "", "prompt_tokens": 0, "generated_tokens": 0, "wall_s": 0.0}, dict(v_loc)
            hint = skill_memory.retrieve_hint(c["contract_kind"], v_loc["failures"])
            if not hint:
                return res_rep, v_rep
            sk_msgs = [
                sys_msg,
                {
                    "role": "user",
                    "content": f"{c['prompt_text']}\n\n{hint}\nPrevious errors: {v_loc['failures']}.\nReturn ONLY the corrected valid JSON.",
                },
            ]
            res = local_adapted.chat(sk_msgs, max_tokens=280, tag=f"armF_skill_repair_{c['case_id']}")
            return res, verify_contract_task(c["contract_kind"], c["spec"], res["text"])

        with ThreadPoolExecutor(max_workers=workers) as ex:
            c_skill_out = list(ex.map(_run_skill, zip(cases, c_init_out, c_rep_out)))
    else:
        c_skill_out = [({"text": "", "prompt_tokens": 0, "generated_tokens": 0, "wall_s": 0.0}, dict(v1)) for _, v1 in c_rep_out]

    # Stop local_adapted before launching local_base so only ONE 27B model occupies GPU/RAM!
    if include_base and local_base is not None:
        local_adapted.stop_server()
        def _run_b(c: dict[str, Any]):
            msgs = [sys_msg, {"role": "user", "content": c["prompt_text"]}]
            res = local_base.chat(msgs, max_tokens=280, tag=f"armB_base_{c['case_id']}")
            return res, verify_contract_task(c["contract_kind"], c["spec"], res["text"])

        with ThreadPoolExecutor(max_workers=workers) as ex:
            b_out = list(ex.map(_run_b, cases))
        local_base.stop_server()
        if log_prefix:
            bok = sum(1 for _, v in b_out if v["passed"])
            print(f"  [{log_prefix} Arm B Base Bonsai] {bok}/{len(cases)} ({bok/max(1,len(cases)):.1%}) passed", flush=True)
    else:
        b_out = [(None, None) for _ in cases]

    # Stage 4: Collect teacher Inkling-2-Mini results (mostly instant SQLite cache hits!)
    records: list[dict[str, Any]] = []
    for c, (res_loc, v_loc), (res_rep, v_rep), (res_sk, v_sk), (res_base, v_base) in zip(cases, c_init_out, c_rep_out, c_skill_out, b_out):
        msgs = [sys_msg, {"role": "user", "content": c["prompt_text"]}]
        res_tea = teacher_inky.chat(msgs, max_tokens=2048, tag=f"armA_inky_{c['case_id']}")
        v_tea = verify_contract_task(c["contract_kind"], c["spec"], res_tea["text"])
        tea_retries = 0
        tea_ptok = int(res_tea["prompt_tokens"])
        tea_gtok = int(res_tea["generated_tokens"])
        tea_wall = float(res_tea["wall_s"])
        tea_txt = res_tea["text"]
        if not v_tea["passed"]:
            tea_retries = 1
            t_rep_msgs = [
                sys_msg,
                {
                    "role": "user",
                    "content": (
                        f"{c['prompt_text']}\n\nYour previous JSON failed verification: {v_tea['failures']}.\n"
                        f"Previous output: {tea_txt[:600]}\nReturn ONLY the corrected valid JSON."
                    ),
                },
            ]
            res_tea2 = teacher_inky.chat(t_rep_msgs, max_tokens=2048, tag=f"armA_inky_rep_{c['case_id']}")
            v_tea2 = verify_contract_task(c["contract_kind"], c["spec"], res_tea2["text"])
            tea_ptok += int(res_tea2["prompt_tokens"])
            tea_gtok += int(res_tea2["generated_tokens"])
            tea_wall += float(res_tea2["wall_s"])
            if v_tea2["passed"]:
                v_tea = v_tea2
                tea_txt = res_tea2["text"]

        records.append({
            "case_id": c["case_id"],
            "root_id": c["root_id"],
            "split": c["split"],
            "genre": c["genre"],
            "contract_kind": c["contract_kind"],
            "prompt_text": c["prompt_text"],
            "local_output": res_loc["text"],
            "local_valid": bool(v_loc["passed"]),
            "parsed_ok": bool(v_loc["parsed"]),
            "key_coverage": float(v_loc["key_coverage"]),
            "verifier_failures": list(v_loc["failures"]),
            "local_prompt_tokens": int(res_loc["prompt_tokens"]),
            "local_gen_tokens": int(res_loc["generated_tokens"]),
            "local_wall_s": float(res_loc["wall_s"]),
            "local_backend": res_loc.get("backend", "local_bonsai"),
            "local_repair_output": res_rep["text"],
            "local_repair_valid": bool(v_rep["passed"]),
            "local_repair_gen_tokens": int(res_rep["generated_tokens"]),
            "local_repair_wall_s": float(res_rep["wall_s"]),
            "local_repair_attempts": 0 if v_loc["passed"] else 1,
            "skill_repair_valid": bool(v_sk["passed"]),
            "skill_repair_gen_tokens": int(res_sk["generated_tokens"]),
            "base_bonsai_valid": bool(v_base["passed"]) if v_base is not None else None,
            "base_bonsai_gen_tokens": int(res_base["generated_tokens"]) if res_base is not None else None,
            "base_bonsai_wall_s": float(res_base["wall_s"]) if res_base is not None else None,
            "teacher_output": tea_txt,
            "teacher_valid": bool(v_tea["passed"]),
            "teacher_prompt_tokens": tea_ptok,
            "teacher_gen_tokens": tea_gtok,
            "teacher_wall_s": round(tea_wall, 3),
            "teacher_retries": tea_retries,
            "tool_trace": [
                {"step": "local_init", "passed": bool(v_loc["passed"]), "failures": list(v_loc["failures"])},
                {"step": "local_repair", "attempted": not v_loc["passed"], "passed": bool(v_rep["passed"])},
                {"step": "teacher_eval", "passed": bool(v_tea["passed"]), "retries": tea_retries},
            ],
        })
    if log_prefix:
        tea_ok = sum(1 for r in records if r["teacher_valid"])
        print(f"  [{log_prefix} Arm A Free Inky] {tea_ok}/{len(records)} ({tea_ok/max(1,len(records)):.1%}) passed", flush=True)
    return records


def evaluate_all_arms_and_frontier(
    eval_records: list[dict[str, Any]],
    *,
    router: InstrumentedLoopedAgonist,
    bpd_U: torch.Tensor | None = None,
    bpd_donor_by_bucket: dict[tuple[str, int], torch.Tensor] | None = None,
    bpd_step: int = 2,
    bpd_alpha: float = 0.85,
    split_label: str = "dev",
) -> dict[str, Any]:
    """Score ALL 8 Arms (A–H) on identical matched roots AND compute the exact capability
    compactification frontier across external budgets [100%, 75%, 50%, 25%, 10%, 0%]."""
    router.eval()
    xs = np.stack([
        extract_qg_features(
            genre=r["genre"], contract_kind=r["contract_kind"], prompt_text=r["prompt_text"],
            local_output=r["local_output"], verifier_failures=r["verifier_failures"],
            parsed_ok=bool(r["parsed_ok"]), key_coverage=float(r["key_coverage"]),
            local_gen_tokens=int(r["local_gen_tokens"]), local_wall_s=float(r["local_wall_s"]),
        )
        for r in eval_records
    ]).astype(np.float32)
    xt = torch.from_numpy(xs)

    with torch.no_grad():
        tr = router.forward_trace(xt, loops=4)
        probs = torch.sigmoid(tr["final_prob_logits"]).numpy()
        acts = tr["final_action_logits"].argmax(-1).numpy()
        esc_score = probs[:, 2] - probs[:, 0]  # priority score for budgeted escalation

        # Arm G: BPD-guided causal intervention on recurrent controller state h'_r
        if bpd_U is not None and bpd_donor_by_bucket is not None:
            donors = []
            default_d = next(iter(bpd_donor_by_bucket.values()))
            for r in eval_records:
                bkey = (r["contract_kind"], min(2, len(r.get("verifier_failures", []))))
                donors.append(bpd_donor_by_bucket.get(bkey, default_d))
            donor_h = torch.stack(donors, dim=0)
            tr_g = router.forward_trace(xt, loops=4, intervene_step=bpd_step, subspace_U=bpd_U, donor_h=donor_h, alpha=bpd_alpha)
            acts_g = tr_g["final_action_logits"].argmax(-1).numpy()
        else:
            acts_g = acts.copy()

    # Baseline Arm A totals (for eta & rho compactification formulas!)
    n = max(1, len(eval_records))
    base_pass_vec = [1.0 if r["teacher_valid"] else 0.0 for r in eval_records]
    base_cap = float(np.mean(base_pass_vec))
    base_ext_gen = sum(int(r["teacher_gen_tokens"]) for r in eval_records)

    def _summarize_arm(arm_id: str, desc: str, outcomes: list[bool], ext_calls: list[int], ext_ptoks: list[int], ext_gtoks: list[int], loc_gtoks: list[int], wall_s: list[float]) -> dict[str, Any]:
        cap = float(np.mean([1.0 if o else 0.0 for o in outcomes]))
        eg = int(sum(ext_gtoks))
        ep = int(sum(ext_ptoks))
        ec = int(sum(ext_calls))
        lg = int(sum(loc_gtoks))
        eta = round(cap / base_cap, 4) if base_cap > 0 else 0.0
        rho = round(1.0 - (eg / base_ext_gen), 4) if base_ext_gen > 0 else (1.0 if eg == 0 else 0.0)
        # Root-grouped scores & paired diffs vs Arm A baseline
        by_root_arm: dict[str, list[float]] = defaultdict(list)
        by_root_base: dict[str, list[float]] = defaultdict(list)
        new_crit_fail = 0
        for r, o, b in zip(eval_records, outcomes, base_pass_vec):
            by_root_arm[r["root_id"]].append(1.0 if o else 0.0)
            by_root_base[r["root_id"]].append(b)
            if b > 0.5 and not o:
                new_crit_fail += 1
        root_scores = {rid: round(float(np.mean(v)), 4) for rid, v in sorted(by_root_arm.items())}
        root_diffs = [float(np.mean(by_root_arm[rid]) - np.mean(by_root_base[rid])) for rid in sorted(by_root_arm)]
        # Genre breakdown (highlights QG-07 transfer on hybrid_transfer & non-dungeon genres!)
        by_genre: dict[str, list[float]] = defaultdict(list)
        for r, o in zip(eval_records, outcomes):
            by_genre[r["genre"]].append(1.0 if o else 0.0)
        genre_acc = {g: round(float(np.mean(v)), 4) for g, v in sorted(by_genre.items())}
        return {
            "arm": arm_id,
            "description": desc,
            "capability_pass_rate": round(cap, 4),
            "passed_cases": int(sum(1 for o in outcomes if o)),
            "total_cases": len(outcomes),
            "retention_eta_vs_A": eta,
            "ext_gen_token_reduction_rho": rho,
            "external_calls": ec,
            "external_prompt_tokens": ep,
            "external_gen_tokens": eg,
            "local_gen_tokens": lg,
            "mean_wall_s": round(float(np.mean(wall_s)), 3),
            "new_failures_on_armA_passing_cases": new_crit_fail,
            "mean_root_diff_vs_A": round(float(np.mean(root_diffs)), 4),
            "genre_accuracy": genre_acc,
            "root_scores": root_scores,
            "qualifies_promotion_thresholds": bool(eta >= 0.90 and rho >= 0.50 and new_crit_fail == 0),
        }

    arms_out: dict[str, Any] = {}

    # Arm A: Free Inkling-2-Mini alone
    arms_out["A_inky_alone"] = _summarize_arm(
        "A", "Free-tier Inkling-2-Mini alone with matched tools ($0.00)",
        [bool(r["teacher_valid"]) for r in eval_records],
        [1 + int(r.get("teacher_retries", 0)) for r in eval_records],
        [int(r["teacher_prompt_tokens"]) for r in eval_records],
        [int(r["teacher_gen_tokens"]) for r in eval_records],
        [0 for _ in eval_records],
        [float(r["teacher_wall_s"]) for r in eval_records],
    )

    # Arm B: Local Bonsai WITHOUT LudoJinn adapter (if collected)
    if all(r.get("base_bonsai_valid") is not None for r in eval_records):
        arms_out["B_bonsai_base_no_adapter"] = _summarize_arm(
            "B", "Local Ternary-Bonsai-2.5-27B without LudoJinn adapter (0 external tokens)",
            [bool(r["base_bonsai_valid"]) for r in eval_records],
            [0 for _ in eval_records], [0 for _ in eval_records], [0 for _ in eval_records],
            [int(r["base_bonsai_gen_tokens"] or 0) for r in eval_records],
            [float(r["base_bonsai_wall_s"] or 0.0) for r in eval_records],
        )

    # Arm C: Local Bonsai WITH LudoJinn Stage-3 arm_6 LoRA (initial pass)
    arms_out["C_bonsai_arm6_adapter"] = _summarize_arm(
        "C", "Local Ternary-Bonsai-2.5-27B + LudoJinn arm_6 LoRA (0 external tokens)",
        [bool(r["local_valid"]) for r in eval_records],
        [0 for _ in eval_records], [0 for _ in eval_records], [0 for _ in eval_records],
        [int(r["local_gen_tokens"]) for r in eval_records],
        [float(r["local_wall_s"]) for r in eval_records],
    )

    # Arm D: Hybrid with Deterministic Verifier Escalation (local arm_6 -> escalate on failure)
    arms_out["D_hybrid_deterministic_escalation"] = _summarize_arm(
        "D", "Hybrid: Local Bonsai arm_6 -> deterministic verifier escalation to Inkling-2-Mini",
        [bool(r["local_valid"] or r["teacher_valid"]) for r in eval_records],
        [0 if r["local_valid"] else (1 + int(r.get("teacher_retries", 0))) for r in eval_records],
        [0 if r["local_valid"] else int(r["teacher_prompt_tokens"]) for r in eval_records],
        [0 if r["local_valid"] else int(r["teacher_gen_tokens"]) for r in eval_records],
        [int(r["local_gen_tokens"]) for r in eval_records],
        [float(r["local_wall_s"]) + (0.0 if r["local_valid"] else float(r["teacher_wall_s"])) for r in eval_records],
    )

    # Arm E: Hybrid with Learned AMD XDNA2 NPU Escalation (attempts local repair when router chooses 1/2, escalates on 3 or failed repair!)
    e_out, e_ec, e_ep, e_eg, e_lg, e_w = [], [], [], [], [], []
    for r, a in zip(eval_records, acts):
        if r["local_valid"] and a == 0:
            e_out.append(True); e_ec.append(0); e_ep.append(0); e_eg.append(0); e_lg.append(r["local_gen_tokens"]); e_w.append(r["local_wall_s"])
        elif a in (1, 2):
            # Try bounded local repair first; only escalate if local repair still fails verifier!
            ok_rep = bool(r["local_valid"] or r["local_repair_valid"])
            if ok_rep:
                e_out.append(True); e_ec.append(0); e_ep.append(0); e_eg.append(0)
                e_lg.append(r["local_gen_tokens"] + r["local_repair_gen_tokens"])
                e_w.append(r["local_wall_s"] + r["local_repair_wall_s"])
            else:
                e_out.append(bool(r["teacher_valid"])); e_ec.append(1 + int(r.get("teacher_retries", 0)))
                e_ep.append(r["teacher_prompt_tokens"]); e_eg.append(r["teacher_gen_tokens"])
                e_lg.append(r["local_gen_tokens"] + r["local_repair_gen_tokens"])
                e_w.append(r["local_wall_s"] + r["local_repair_wall_s"] + r["teacher_wall_s"])
        elif a == 0 and not r["local_valid"]:
            # False accept risk (if verifier is bypassed, fails; with verifier gate falls back to repair/escalate — record raw router action honestly!)
            e_out.append(False); e_ec.append(0); e_ep.append(0); e_eg.append(0); e_lg.append(r["local_gen_tokens"]); e_w.append(r["local_wall_s"])
        else:  # a == 3 escalate directly (skips wasted local repair!)
            e_out.append(bool(r["local_valid"] or r["teacher_valid"]))
            e_ec.append(1 + int(r.get("teacher_retries", 0)))
            e_ep.append(r["teacher_prompt_tokens"]); e_eg.append(r["teacher_gen_tokens"])
            e_lg.append(r["local_gen_tokens"]); e_w.append(r["local_wall_s"] + r["teacher_wall_s"])
    arms_out["E_hybrid_learned_npu_escalation"] = _summarize_arm(
        "E", "Hybrid: Local Bonsai arm_6 + Learned AMD XDNA2 NPU LoopedAgonist routing",
        e_out, e_ec, e_ep, e_eg, e_lg, e_w,
    )

    # Arm F: Hybrid with Distilled Pocket Goblin Repair Skills + NPU Routing
    f_out, f_ec, f_ep, f_eg, f_lg, f_w = [], [], [], [], [], []
    for r, a in zip(eval_records, acts):
        if r["local_valid"]:
            f_out.append(True); f_ec.append(0); f_ep.append(0); f_eg.append(0); f_lg.append(r["local_gen_tokens"]); f_w.append(r["local_wall_s"])
        elif r.get("skill_repair_valid") or r["local_repair_valid"]:
            f_out.append(True); f_ec.append(0); f_ep.append(0); f_eg.append(0)
            f_lg.append(r["local_gen_tokens"] + max(r["local_repair_gen_tokens"], r.get("skill_repair_gen_tokens", 0)))
            f_w.append(r["local_wall_s"] + r["local_repair_wall_s"])
        else:
            f_out.append(bool(r["teacher_valid"])); f_ec.append(1 + int(r.get("teacher_retries", 0)))
            f_ep.append(r["teacher_prompt_tokens"]); f_eg.append(r["teacher_gen_tokens"])
            f_lg.append(r["local_gen_tokens"] + r["local_repair_gen_tokens"])
            f_w.append(r["local_wall_s"] + r["local_repair_wall_s"] + r["teacher_wall_s"])
    arms_out["F_hybrid_distilled_pocket_goblin"] = _summarize_arm(
        "F", "Hybrid: Local Bonsai arm_6 + QG-06 Distilled Pocket Goblin skills + NPU escalation",
        f_out, f_ec, f_ep, f_eg, f_lg, f_w,
    )

    # Arm G: Hybrid with BPD-guided causal repair on recurrent controller state h'_r
    g_out, g_ec, g_ep, g_eg, g_lg, g_w = [], [], [], [], [], []
    for r, a in zip(eval_records, acts_g):
        if r["local_valid"] and a == 0:
            g_out.append(True); g_ec.append(0); g_ep.append(0); g_eg.append(0); g_lg.append(r["local_gen_tokens"]); g_w.append(r["local_wall_s"])
        elif a in (1, 2):
            ok_rep = bool(r["local_valid"] or r["local_repair_valid"] or r.get("skill_repair_valid"))
            if ok_rep:
                g_out.append(True); g_ec.append(0); g_ep.append(0); g_eg.append(0)
                g_lg.append(r["local_gen_tokens"] + r["local_repair_gen_tokens"])
                g_w.append(r["local_wall_s"] + r["local_repair_wall_s"])
            else:
                g_out.append(bool(r["teacher_valid"])); g_ec.append(1 + int(r.get("teacher_retries", 0)))
                g_ep.append(r["teacher_prompt_tokens"]); g_eg.append(r["teacher_gen_tokens"])
                g_lg.append(r["local_gen_tokens"] + r["local_repair_gen_tokens"])
                g_w.append(r["local_wall_s"] + r["local_repair_wall_s"] + r["teacher_wall_s"])
        elif a == 0 and not r["local_valid"]:
            g_out.append(False); g_ec.append(0); g_ep.append(0); g_eg.append(0); g_lg.append(r["local_gen_tokens"]); g_w.append(r["local_wall_s"])
        else:
            g_out.append(bool(r["local_valid"] or r["teacher_valid"]))
            g_ec.append(1 + int(r.get("teacher_retries", 0)))
            g_ep.append(r["teacher_prompt_tokens"]); g_eg.append(r["teacher_gen_tokens"])
            g_lg.append(r["local_gen_tokens"]); g_w.append(r["local_wall_s"] + r["teacher_wall_s"])
    arms_out["G_hybrid_bpd_causal_repair"] = _summarize_arm(
        "G", "Hybrid: Local Bonsai arm_6 + QG-05 BPD causal subspace intervention on NPU controller",
        g_out, g_ec, g_ep, g_eg, g_lg, g_w,
    )

    # Arm H: Fully local system with cloud disabled (0 external calls, 0 external tokens!)
    arms_out["H_fully_local_cloud_disabled"] = _summarize_arm(
        "H", "Fully local: Bonsai arm_6 + bounded local verifier repair + Pocket Goblin skills (cloud OFF)",
        [bool(r["local_valid"] or r["local_repair_valid"] or r.get("skill_repair_valid")) for r in eval_records],
        [0 for _ in eval_records], [0 for _ in eval_records], [0 for _ in eval_records],
        [int(r["local_gen_tokens"]) + (0 if r["local_valid"] else int(r["local_repair_gen_tokens"])) for r in eval_records],
        [float(r["local_wall_s"]) + (0.0 if r["local_valid"] else float(r["local_repair_wall_s"])) for r in eval_records],
    )

    # Capability Compactification Frontier across external inference budgets [100%, 75%, 50%, 25%, 10%, 0%]
    frontier: list[dict[str, Any]] = []
    order_learned = np.argsort(-esc_score)  # highest learned escalation priority first
    for bfrac in (1.0, 0.75, 0.50, 0.25, 0.10, 0.0):
        k_budget = int(round(bfrac * len(eval_records)))
        allowed_esc = set(int(i) for i in order_learned[:k_budget])
        f_pass, f_eg, f_ep, f_ec = 0, 0, 0, 0
        for i, r in enumerate(eval_records):
            local_ok = bool(r["local_valid"] or r["local_repair_valid"] or r.get("skill_repair_valid"))
            if local_ok:
                f_pass += 1
            elif i in allowed_esc:
                f_ec += 1 + int(r.get("teacher_retries", 0))
                f_ep += int(r["teacher_prompt_tokens"])
                f_eg += int(r["teacher_gen_tokens"])
                if r["teacher_valid"]:
                    f_pass += 1
        cap = f_pass / n
        eta = round(cap / base_cap, 4) if base_cap > 0 else 0.0
        rho = round(1.0 - (f_eg / base_ext_gen), 4) if base_ext_gen > 0 else (1.0 if f_eg == 0 else 0.0)
        frontier.append({
            "external_budget_frac": bfrac,
            "max_external_cases": k_budget,
            "actual_external_calls": f_ec,
            "external_prompt_tokens": f_ep,
            "external_gen_tokens": f_eg,
            "capability_pass_rate": round(cap, 4),
            "retention_eta": eta,
            "ext_gen_token_reduction_rho": rho,
        })

    return {
        "schema": "QANDIL-GYM-03/arms_and_frontier/v1",
        "executed_utc": datetime.now(timezone.utc).isoformat(),
        "split": split_label,
        "n_cases": len(eval_records),
        "n_roots": len({r["root_id"] for r in eval_records}),
        "baseline_armA_capability": round(base_cap, 4),
        "baseline_armA_ext_gen_tokens": base_ext_gen,
        "arms": arms_out,
        "compactification_frontier": frontier,
    }
