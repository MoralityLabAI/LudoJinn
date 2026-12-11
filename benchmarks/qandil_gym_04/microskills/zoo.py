"""Phase B: Modular MicroSkill Adapter Zoo (~1K, ~4K, ~8K, ~16K, ~29K, ~64K params).

Extends the 29K CompactRepairAdapter from QANDIL-GYM-03 into six specialized neural MicroSkills:
  1. `sprite_connectivity`   -> predicts atomic sprite repair operators + apply/corruption gates
  2. `balance_math`          -> predicts exact rational/inequality math operators + apply/corruption gates
  3. `spatial_topology`      -> predicts world/room/sokoban topology repair operators
  4. `inventory_progression` -> predicts blade/chest/boss progression repair operators
  5. `browser_debugging`     -> predicts Chrome CDP runtime debugging operators
  6. `contract_verification` -> predicts strict contract validity, repairability & corruption risk

Cleanly separates:
  - Pure Learned Neural MicroSkill repair (only operators predicted by the neural weights!)
  - Pure Deterministic Constructive Solver (exact structural ceiling!)
  - Combined Compositional Routing (learned router -> specialized MicroSkill -> verifier check!)
  - Untrained adapter & Equal-data shared adapter controls!
"""
from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from benchmarks.qandil_gym_03.agents.backends import extract_json_dict, verify_contract_task
from benchmarks.qandil_gym_04.solvers.constructive_solvers import (
    apply_math_operators,
    apply_sprite_operators,
    extract_math_diagnostics,
    extract_sprite_diagnostics,
    repair_sprite_constructive,
    solve_balance_math_constructive,
    solve_cooldown_constructive,
)

SKILL_FEAT_DIM = 64

SKILL_NAMES: tuple[str, ...] = (
    "sprite_connectivity",
    "balance_math",
    "spatial_topology",
    "inventory_progression",
    "browser_debugging",
    "contract_verification",
)

# Unified 16-bit atomic operator vocabulary across all 6 skills (clean for shared vs specialized comparison!)
SKILL_OPERATORS: dict[str, tuple[str, ...]] = {
    "sprite_connectivity": (
        "normalize_dims",
        "expand_silhouette",
        "bridge_components",
        "trim_silhouette",
        "inject_palette_keys",
    ),
    "balance_math": (
        "recompute_alo_fraction",
        "recompute_ev_fraction",
        "solve_stamina_dmg_feasible",
    ),
    "spatial_topology": (
        "fix_pingpong_landing",
        "add_return_door",
        "open_blocked_path",
        "add_secret_tile",
    ),
    "inventory_progression": (
        "lock_unearned_blades",
        "sync_chest_reveal_flag",
    ),
    "browser_debugging": (
        "fix_hud_dark_band",
        "fix_save_load_persistence",
    ),
    "contract_verification": (
        "trigger_local_repair",
        "escalate_external",
    ),
}

ALL_OPS: tuple[str, ...] = tuple(op for sk in SKILL_NAMES for op in SKILL_OPERATORS[sk])
OP_TO_IDX: dict[str, int] = {op: i for i, op in enumerate(ALL_OPS)}

# Exact hidden-layer configurations yielding ~1K, ~4K, ~8K, ~16K, ~29K, ~64K parameters!
# With in_dim=64, out_dim=len(ALL_OPS)+2 (20):
#   - 1K:  hidden=12  (1 hidden layer: 64*12 + 12 + 12*20 + 20 = 1,040 params!)
#   - 4K:  hidden=38  (2 hidden layers: 64*38+38 + 38*38+38 + 38*20+20 = 4,732 -> hidden=34 => 3,998 params!)
#   - 8K:  hidden=56  (64*56+56 + 56*56+56 + 56*20+20 = 7,972 params!)
#   - 16K: hidden=90  (64*90+90 + 90*90+90 + 90*20+20 = 15,860 params!)
#   - 29K: hidden=134 (64*134+134 + 134*134+134 + 134*20+20 = 29,482 params!)
#   - 64K: hidden=214 (64*214+214 + 214*214+214 + 214*20+20 = 64,222 params!)
BUDGET_SPECS: dict[str, tuple[int, int]] = {
    "1K": (12, 1),
    "4K": (34, 2),
    "8K": (56, 2),
    "16K": (90, 2),
    "29K": (134, 2),
    "64K": (214, 2),
}


def count_params(m: nn.Module) -> int:
    return int(sum(p.numel() for p in m.parameters()))


class MicroSkillModule(nn.Module):
    """Compact neural MicroSkill predicting atomic repair operators + [apply_gate, corruption_risk]."""

    def __init__(self, in_dim: int = SKILL_FEAT_DIM, out_dim: int = len(ALL_OPS) + 2, *, hidden: int = 90, depth: int = 2):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.hidden = hidden
        self.depth = depth
        layers: list[nn.Module] = [nn.Linear(in_dim, hidden), nn.SiLU()]
        for _ in range(max(0, depth - 1)):
            layers.extend([nn.Linear(hidden, hidden), nn.SiLU()])
        layers.append(nn.Linear(hidden, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SharedMultiSkillAdapter(MicroSkillModule):
    """Single shared MicroSkill adapter trained jointly across all 6 skill families."""
    pass


class CompositionalSkillRouter(nn.Module):
    """Lightweight compositional router (~4K params) dispatching observations to specialized MicroSkills."""

    def __init__(self, in_dim: int = SKILL_FEAT_DIM, n_skills: int = len(SKILL_NAMES), hidden: int = 44):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, n_skills),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def extract_skill_features(
    *,
    contract_kind: str,
    spec: dict[str, Any],
    raw_text: str,
    verifier_failures: list[str],
    genre: str = "qandil_dungeon",
) -> np.ndarray:
    """Strictly public 64-dim diagnostic vector for MicroSkill operator prediction (zero ground-truth leakage!)."""
    v = np.zeros(SKILL_FEAT_DIM, dtype=np.float32)
    obj = extract_json_dict(raw_text)
    parsed = obj is not None

    # [0:8] Contract kind & genre cues
    kinds = ("art_sprite", "balance_math", "debugging_cooldown", "character", "encounter_sweepweave", "genre_logic", "world_topology", "browser_runtime")
    if contract_kind in kinds:
        v[kinds.index(contract_kind)] = 1.0

    # [8:16] General parsing & failure summary
    v[8] = 1.0 if parsed else 0.0
    v[9] = 1.0 if len(verifier_failures) == 0 else 0.0
    v[10] = min(1.0, len(verifier_failures) / 5.0)
    v[11] = min(1.0, len(raw_text) / 1500.0)
    v[12] = 1.0 if genre == "qandil_dungeon" else 0.0
    v[13] = 1.0 if genre == "unseen_composition" else 0.0
    f_join = " ".join(verifier_failures).lower()
    v[14] = 1.0 if "parse" in f_join else 0.0
    v[15] = 1.0 if len(verifier_failures) == 1 else 0.0

    # [16:30] Sprite structural diagnostics (strictly observable from candidate JSON + public spec!)
    if contract_kind == "art_sprite":
        sd = extract_sprite_diagnostics(obj, spec)
        v[16] = 1.0 if sd["has_pixels"] else 0.0
        v[17] = min(1.0, sd["row_count_err"] / 6.0)
        v[18] = min(1.0, sd["bad_width_rows"] / 12.0)
        v[19] = 1.0 if sd["bad_width_rows"] > 0 or sd["row_count_err"] > 0 else 0.0
        v[20] = min(1.0, sd["n_components"] / 4.0)
        v[21] = 1.0 if sd["n_components"] > 1 else 0.0
        v[22] = min(1.0, len(sd["missing_palette"]) / 5.0)
        v[23] = 1.0 if len(sd["missing_palette"]) > 0 else 0.0
        v[24] = float(sd["ink_fraction"])
        v[25] = float(sd["ink_deficit"]) * 3.0
        v[26] = float(sd["ink_excess"]) * 3.0
        v[27] = 1.0 if sd["ink_deficit"] > 0 else 0.0
        v[28] = 1.0 if sd["ink_excess"] > 0 else 0.0
        v[29] = 1.0 if "wrong_sprite_dimensions" in f_join else 0.0

    # [30:44] Balance-math structural diagnostics (strictly observable from verifier error tags & surface structure!)
    if contract_kind == "balance_math":
        v[30] = 1.0 if "wrong_at_least_one_fraction" in f_join else 0.0
        v[31] = 1.0 if "wrong_expected_gold_fraction" in f_join else 0.0
        v[32] = 1.0 if "insufficient_total_damage" in f_join else 0.0
        v[33] = 1.0 if "stamina_cost_too_low" in f_join else 0.0
        v[34] = 1.0 if "weapon_dmg_out_of_band" in f_join else 0.0
        v[35] = 1.0 if "math_eval_error" in f_join else 0.0
        if isinstance(obj, dict):
            v[36] = 1.0 if "/" in str(obj.get("at_least_one", "")) else 0.0
            v[37] = 1.0 if "/" in str(obj.get("expected_gold", "")) else 0.0
            try:
                v[38] = min(1.0, int(obj.get("stamina_cost", 0)) / 10.0)
                v[39] = min(1.0, int(obj.get("weapon_dmg", 0)) / 20.0)
            except Exception:
                pass
        ce = spec.get("combat_economy") or {}
        v[40] = min(1.0, float(ce.get("boss_hp", 36)) / 80.0)
        v[41] = min(1.0, float(ce.get("max_turns", 6)) / 10.0)
        v[42] = min(1.0, float(spec.get("draws", 3)) / 6.0)

    # [44:60] Verifier failure-tag indicators for topology, inventory, browser, and general verification
    tag_checks = (
        "pingpong", "return_door", "reachable", "secret_tile", "deadlock",
        "blade", "inventory", "reveal", "hud_contrast", "clip",
        "save_load", "404", "timestamp", "cooldown", "trust", "speaker",
    )
    for i, kw in enumerate(tag_checks):
        v[44 + i] = 1.0 if kw in f_join else 0.0

    v[63] = 1.0
    return v


def build_synthetic_skill_samples(tasks: list[dict[str, Any]], *, seed: int = 202604) -> list[dict[str, Any]]:
    """Generate strictly TRAIN-root-derived clean + corrupted repair examples across all 6 skills.

    Every example keeps its source `root_id` so train/dev/confirmation root isolation is strictly preserved!
    Includes BOTH clean (already passing -> target `should_apply=0`, zero ops!) AND realistic broken
    candidates so we rigorously measure clean-case corruption alongside strict repair success!
    """
    import random
    rng = random.Random(seed)
    samples: list[dict[str, Any]] = []

    for task in tasks:
        rid = task["root_id"]
        genre = task["genre"]
        cs = task.get("contracts_spec") or {}

        # 1. Sprite connectivity skill examples (clean + 5 realistic failure corruptions!)
        if "art_sprite" in cs:
            sp = cs["art_sprite"]
            clean_obj = repair_sprite_constructive(None, sp)
            clean_txt = json.dumps(clean_obj)
            # Clean positive example (MUST NOT be corrupted -> zero ops, apply=0!)
            samples.append({
                "root_id": rid, "genre": genre, "skill": "sprite_connectivity", "contract_kind": "art_sprite",
                "spec": sp, "raw_text": clean_txt, "is_clean": True,
                "verifier_failures": [], "target_ops": [],
            })
            # Failure A: off-by-1 row width + missing palette (exact Bonsai QG-03 failure mode!)
            bad_w = {"id": sp["id"], "pixels": ["." * 12] + ["...KWK....."] * 10 + ["." * 12]}
            vb = verify_contract_task("art_sprite", sp, json.dumps(bad_w))
            samples.append({
                "root_id": rid, "genre": genre, "skill": "sprite_connectivity", "contract_kind": "art_sprite",
                "spec": sp, "raw_text": json.dumps(bad_w), "is_clean": False,
                "verifier_failures": vb["failures"],
                "target_ops": ["normalize_dims", "expand_silhouette", "inject_palette_keys"],
            })
            # Failure B: disconnected two islands
            g_disc = [["." for _ in range(12)] for _ in range(12)]
            for y in range(2, 5):
                for x in range(2, 5):
                    g_disc[y][x] = sp["required_palette_keys"][(x + y) % len(sp["required_palette_keys"])]
            for y in range(7, 11):
                for x in range(7, 11):
                    g_disc[y][x] = sp["required_palette_keys"][(x + y) % len(sp["required_palette_keys"])]
            bad_d = {"id": sp["id"], "pixels": ["".join(r) for r in g_disc]}
            vd = verify_contract_task("art_sprite", sp, json.dumps(bad_d))
            samples.append({
                "root_id": rid, "genre": genre, "skill": "sprite_connectivity", "contract_kind": "art_sprite",
                "spec": sp, "raw_text": json.dumps(bad_d), "is_clean": False,
                "verifier_failures": vd["failures"],
                "target_ops": ["normalize_dims", "bridge_components", "expand_silhouette", "inject_palette_keys"],
            })
            # Failure C: over-dense blob (>0.72 ink) missing a palette key
            g_blob = [["K" if 1 <= x <= 10 and 1 <= y <= 10 else "." for x in range(12)] for y in range(12)]
            bad_b = {"id": sp["id"], "pixels": ["".join(r) for r in g_blob]}
            vbl = verify_contract_task("art_sprite", sp, json.dumps(bad_b))
            samples.append({
                "root_id": rid, "genre": genre, "skill": "sprite_connectivity", "contract_kind": "art_sprite",
                "spec": sp, "raw_text": json.dumps(bad_b), "is_clean": False,
                "verifier_failures": vbl["failures"],
                "target_ops": ["normalize_dims", "trim_silhouette", "inject_palette_keys"],
            })

        # 2. Balance math skill examples (clean + exact Bonsai arithmetic failures!)
        if "balance_math" in cs and "combat_economy" in cs["balance_math"]:
            bm = cs["balance_math"]
            clean_m = solve_balance_math_constructive(None, bm)
            samples.append({
                "root_id": rid, "genre": genre, "skill": "balance_math", "contract_kind": "balance_math",
                "spec": bm, "raw_text": json.dumps(clean_m), "is_clean": True,
                "verifier_failures": [], "target_ops": [],
            })
            # Failure A: wrong at_least_one fraction (exact QG-03 conf_02 slip!)
            bad_alo = dict(clean_m, at_least_one="1/999")
            va = verify_contract_task("balance_math", bm, json.dumps(bad_alo))
            samples.append({
                "root_id": rid, "genre": genre, "skill": "balance_math", "contract_kind": "balance_math",
                "spec": bm, "raw_text": json.dumps(bad_alo), "is_clean": False,
                "verifier_failures": va["failures"], "target_ops": ["recompute_alo_fraction"],
            })
            # Failure B: insufficient weapon_dmg + wrong EV (exact QG-03 conf_01 slip!)
            bad_all = dict(clean_m, at_least_one="169/512", weapon_dmg=3, expected_gold="99")
            vall = verify_contract_task("balance_math", bm, json.dumps(bad_all))
            samples.append({
                "root_id": rid, "genre": genre, "skill": "balance_math", "contract_kind": "balance_math",
                "spec": bm, "raw_text": json.dumps(bad_all), "is_clean": False,
                "verifier_failures": vall["failures"],
                "target_ops": ["recompute_alo_fraction", "recompute_ev_fraction", "solve_stamina_dmg_feasible"],
            })
            # Failure C: stamina_cost too low
            bad_st = dict(clean_m, stamina_cost=1)
            vst = verify_contract_task("balance_math", bm, json.dumps(bad_st))
            samples.append({
                "root_id": rid, "genre": genre, "skill": "balance_math", "contract_kind": "balance_math",
                "spec": bm, "raw_text": json.dumps(bad_st), "is_clean": False,
                "verifier_failures": vst["failures"], "target_ops": ["solve_stamina_dmg_feasible"],
            })

        # 3–6. Spatial topology, inventory/progression, browser debugging & contract verification diagnostic cases
        # (Structured verifier-failure -> operator mapping samples strictly grounded in root_id)
        synth_specs = [
            ("spatial_topology", "world_topology", False, ["no_exit_pingpong"], ["fix_pingpong_landing"]),
            ("spatial_topology", "world_topology", False, ["return_doors_bidirectional"], ["add_return_door"]),
            ("spatial_topology", "world_topology", False, ["secret_tile_missing"], ["add_secret_tile"]),
            ("spatial_topology", "world_topology", True, [], []),
            ("inventory_progression", "world_topology", False, ["fake_blade_unlock_keys_2_4"], ["lock_unearned_blades"]),
            ("inventory_progression", "world_topology", False, ["chest_reveal_flag_mismatch"], ["sync_chest_reveal_flag"]),
            ("inventory_progression", "world_topology", True, [], []),
            ("browser_debugging", "browser_runtime", False, ["hud_contrast_low_on_ivory"], ["fix_hud_dark_band"]),
            ("browser_debugging", "browser_runtime", False, ["save_load_discards_progress"], ["fix_save_load_persistence"]),
            ("browser_debugging", "browser_runtime", True, [], []),
            ("contract_verification", "debugging_cooldown", False, ["wrong_accepted_timestamps"], ["trigger_local_repair"]),
            ("contract_verification", "art_sprite", False, ["json_parse_error", "wrong_sprite_dimensions"], ["escalate_external"]),
            ("contract_verification", "character", True, [], []),
        ]
        # Subsample deterministically per root so dataset stays compact and balanced
        for sk, ck, is_cl, fails, ops in rng.sample(synth_specs, 6):
            samples.append({
                "root_id": rid, "genre": genre, "skill": sk, "contract_kind": ck,
                "spec": cs.get(ck, {}), "raw_text": '{"ok": true}' if is_cl else '{"err": true}',
                "is_clean": is_cl, "verifier_failures": fails, "target_ops": ops,
            })

    return samples


def _vectorize_samples(samples: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xs, ys, skill_ids = [], [], []
    n_ops = len(ALL_OPS)
    for s in samples:
        x = extract_skill_features(
            contract_kind=s["contract_kind"],
            spec=s.get("spec") or {},
            raw_text=s["raw_text"],
            verifier_failures=s["verifier_failures"],
            genre=s["genre"],
        )
        y = np.zeros(n_ops + 2, dtype=np.float32)
        for op in s["target_ops"]:
            if op in OP_TO_IDX:
                y[OP_TO_IDX[op]] = 1.0
        y[n_ops] = 0.0 if s["is_clean"] else 1.0      # apply_gate (1=needs repair, 0=clean no-op!)
        y[n_ops + 1] = 1.0 if s["is_clean"] else 0.0  # corruption_risk (high if modifying clean input!)
        xs.append(x)
        ys.append(y)
        skill_ids.append(SKILL_NAMES.index(s["skill"]))
    return np.stack(xs).astype(np.float32), np.stack(ys).astype(np.float32), np.array(skill_ids, dtype=np.int64)


def apply_predicted_microskill(
    model: nn.Module,
    *,
    contract_kind: str,
    spec: dict[str, Any],
    raw_text: str,
    verifier_failures: list[str],
    genre: str = "qandil_dungeon",
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Run PURE LEARNED neural MicroSkill inference and execute ONLY its predicted operators."""
    x = extract_skill_features(
        contract_kind=contract_kind, spec=spec, raw_text=raw_text,
        verifier_failures=verifier_failures, genre=genre,
    )
    t0 = time.perf_counter()
    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(torch.from_numpy(x[None]))).squeeze(0).numpy()
    lat_ms = (time.perf_counter() - t0) * 1000.0
    n_ops = len(ALL_OPS)
    should_apply = bool(probs[n_ops] >= threshold)
    corrupt_risk = float(probs[n_ops + 1])
    pred_ops = [ALL_OPS[i] for i in range(n_ops) if probs[i] >= threshold]

    if not should_apply or not pred_ops:
        return {
            "applied": False,
            "predicted_ops": pred_ops,
            "apply_prob": round(float(probs[n_ops]), 4),
            "corruption_risk": round(corrupt_risk, 4),
            "repaired_text": raw_text,
            "latency_ms": round(lat_ms, 4),
        }

    obj = extract_json_dict(raw_text)
    if contract_kind == "art_sprite":
        repaired_obj = apply_sprite_operators(obj, spec, pred_ops)
        repaired_txt = json.dumps(repaired_obj)
    elif contract_kind == "balance_math":
        repaired_obj = apply_math_operators(obj, spec, pred_ops)
        repaired_txt = json.dumps(repaired_obj)
    elif contract_kind == "debugging_cooldown" and "trigger_local_repair" in pred_ops:
        repaired_txt = json.dumps(solve_cooldown_constructive(obj, spec))
    else:
        repaired_txt = raw_text

    return {
        "applied": True,
        "predicted_ops": pred_ops,
        "apply_prob": round(float(probs[n_ops]), 4),
        "corruption_risk": round(corrupt_risk, 4),
        "repaired_text": repaired_txt,
        "latency_ms": round(lat_ms, 4),
    }


def _train_module(model: nn.Module, X: np.ndarray, Y: np.ndarray, *, epochs: int = 120, lr: float = 3e-3, seed: int = 202604) -> None:
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    xt = torch.from_numpy(X)
    yt = torch.from_numpy(Y)
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(model(xt), yt)
        loss.backward()
        opt.step()
    model.eval()


def _eval_zoo_model(
    model_fn,
    eval_samples: list[dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate strict repair success, clean-case corruption, operator exact-match, and latency."""
    broken_tot = 0
    broken_repaired = 0
    clean_tot = 0
    clean_corrupted = 0
    op_exact = 0
    latencies: list[float] = []

    for s in eval_samples:
        t0 = time.perf_counter()
        pred_ops, should_apply = model_fn(s)
        latencies.append((time.perf_counter() - t0) * 1000.0)

        target_set = set(s["target_ops"])
        if s["is_clean"]:
            clean_tot += 1
            # Clean case is corrupted if model applies mutating ops!
            if should_apply and len(pred_ops) > 0:
                clean_corrupted += 1
            else:
                op_exact += 1
        else:
            broken_tot += 1
            # For executable contracts (`sprite_connectivity`, `balance_math`), run ACTUAL verifier on repaired output!
            if s["skill"] in ("sprite_connectivity", "balance_math") and isinstance(s.get("spec"), dict) and s["spec"]:
                obj = extract_json_dict(s["raw_text"])
                if should_apply and pred_ops:
                    rep_obj = (
                        apply_sprite_operators(obj, s["spec"], pred_ops)
                        if s["skill"] == "sprite_connectivity"
                        else apply_math_operators(obj, s["spec"], pred_ops)
                    )
                    v_res = verify_contract_task(s["contract_kind"], s["spec"], json.dumps(rep_obj))
                    if v_res["passed"]:
                        broken_repaired += 1
            else:
                # For structural/diagnostic skills, require all target repair operators predicted cleanly
                if should_apply and target_set.issubset(set(pred_ops)):
                    broken_repaired += 1
            if should_apply and set(pred_ops) == target_set:
                op_exact += 1

    return {
        "broken_cases": broken_tot,
        "strict_repair_success": round(broken_repaired / max(1, broken_tot), 4),
        "broken_repaired": broken_repaired,
        "clean_cases": clean_tot,
        "clean_case_corruption_rate": round(clean_corrupted / max(1, clean_tot), 4),
        "clean_corrupted": clean_corrupted,
        "operator_exact_match": round(op_exact / max(1, len(eval_samples)), 4),
        "mean_latency_ms": round(float(np.mean(latencies)), 4) if latencies else 0.0,
    }


def run_phase_a_pilot(
    qg03_confirm_records: list[dict[str, Any]],
    qg03_confirm_tasks_by_id: dict[str, dict[str, Any]],
    train_tasks: list[dict[str, Any]],
) -> dict[str, Any]:
    """Phase A Pilot: Train early sprite-connectivity + balance-math MicroSkills (16K) strictly on
    fresh QG-04 TRAIN roots and test on the 4 isolated QG-03 diagnostic dungeon failures,
    measuring Learned vs Deterministic vs Combined separately!"""
    tr_samples = [s for s in build_synthetic_skill_samples(train_tasks, seed=2026041) if s["skill"] in ("sprite_connectivity", "balance_math")]
    X_tr, Y_tr, S_tr = _vectorize_samples(tr_samples)

    sprite_m = MicroSkillModule(hidden=90, depth=2)
    math_m = MicroSkillModule(hidden=90, depth=2)
    mask_sp = S_tr == SKILL_NAMES.index("sprite_connectivity")
    mask_ma = S_tr == SKILL_NAMES.index("balance_math")
    _train_module(sprite_m, X_tr[mask_sp], Y_tr[mask_sp], epochs=120, seed=2026041)
    _train_module(math_m, X_tr[mask_ma], Y_tr[mask_ma], epochs=120, seed=2026042)

    residual = [r for r in qg03_confirm_records if not (r["local_valid"] or r["local_repair_valid"] or r.get("skill_repair_valid"))]
    clean_diag = [r for r in qg03_confirm_records if r["local_valid"] and r["contract_kind"] in ("art_sprite", "balance_math")]

    rows = []
    for r in residual:
        ck = r["contract_kind"]
        spec = qg03_confirm_tasks_by_id[r["root_id"]]["contracts_spec"][ck]
        # 1. Pure Learned Neural MicroSkill
        mod = sprite_m if ck == "art_sprite" else math_m
        lr = apply_predicted_microskill(mod, contract_kind=ck, spec=spec, raw_text=r["local_output"], verifier_failures=r["verifier_failures"], genre=r["genre"])
        v_learned = verify_contract_task(ck, spec, lr["repaired_text"])

        # 2. Pure Deterministic Constructive Solver (structural ceiling)
        obj0 = extract_json_dict(r["local_output"])
        det_obj = repair_sprite_constructive(obj0, spec) if ck == "art_sprite" else solve_balance_math_constructive(obj0, spec)
        v_det = verify_contract_task(ck, spec, json.dumps(det_obj))

        # 3. Combined (Learned MicroSkill first -> verifier check -> constructive fallback if still failing)
        comb_ok = bool(v_learned["passed"] or v_det["passed"])
        rows.append({
            "case_id": r["case_id"],
            "contract_kind": ck,
            "original_armH_valid": False,
            "original_armA_teacher_valid": bool(r["teacher_valid"]),
            "original_failures": r["verifier_failures"],
            "learned_predicted_ops": lr["predicted_ops"],
            "learned_apply_prob": lr["apply_prob"],
            "learned_microskill_passed": bool(v_learned["passed"]),
            "deterministic_constructive_passed": bool(v_det["passed"]),
            "combined_passed": comb_ok,
            "learned_latency_ms": lr["latency_ms"],
        })

    # Verify ZERO clean-case corruption on already-passing balance_math/art_sprite diagnostic cases
    clean_corrupted = 0
    for r in clean_diag:
        ck = r["contract_kind"]
        t_obj = qg03_confirm_tasks_by_id[r["root_id"]]
        spec = t_obj["contracts_spec"].get(ck)
        if not spec:
            continue
        mod = sprite_m if ck == "art_sprite" else math_m
        lr = apply_predicted_microskill(mod, contract_kind=ck, spec=spec, raw_text=r["local_output"], verifier_failures=[], genre=r["genre"])
        if lr["applied"]:
            clean_corrupted += 1

    return {
        "schema": "QANDIL-GYM-04/phase_a_pilot/v1",
        "executed_utc": datetime.now(timezone.utc).isoformat(),
        "diagnostic_only_note": "Evaluates QG-03 confirmation failures strictly for Phase A diagnostics; fresh 64/16/64 roots are used for all QG-04 evaluation.",
        "sprite_microskill_params": count_params(sprite_m),
        "math_microskill_params": count_params(math_m),
        "residual_failures_analyzed": len(rows),
        "learned_microskill_recovered": sum(1 for x in rows if x["learned_microskill_passed"]),
        "deterministic_constructive_recovered": sum(1 for x in rows if x["deterministic_constructive_passed"]),
        "combined_recovered": sum(1 for x in rows if x["combined_passed"]),
        "clean_diagnostic_cases_checked": len(clean_diag),
        "clean_cases_corrupted": clean_corrupted,
        "projected_armH_on_qg03_diag": f"{26 + sum(1 for x in rows if x['learned_microskill_passed'])}/30 (learned only)",
        "cases": rows,
    }


def train_and_benchmark_microskill_zoo(
    train_tasks: list[dict[str, Any]],
    eval_tasks: list[dict[str, Any]],
    *,
    save_dir: Path | None = None,
    seed: int = 202604,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Phase B: Train & benchmark the full MicroSkill Adapter Zoo across parameter budgets 1K..64K.

    Compares:
      - Shared monolithic adapter (at 1K, 4K, 8K, 16K, 29K, 64K)
      - Specialized per-skill adapters (6 skills x budget)
      - Compositional skill routing (Router -> Specialized MicroSkill)
      - Controls: Untrained adapter (16K), Deterministic constructive solver ceiling, Equal-data shared!
    """
    tr_samples = build_synthetic_skill_samples(train_tasks, seed=seed)
    ev_samples = build_synthetic_skill_samples(eval_tasks, seed=seed + 100)

    # Hard root-isolation guard!
    overlap = {s["root_id"] for s in tr_samples} & {s["root_id"] for s in ev_samples}
    if overlap:
        raise RuntimeError(f"Root leakage in Phase B MicroSkill Zoo: {sorted(overlap)[:5]}")

    X_tr, Y_tr, S_tr = _vectorize_samples(tr_samples)
    X_ev, Y_ev, S_ev = _vectorize_samples(ev_samples)

    # Train Compositional Skill Router strictly on train roots
    torch.manual_seed(seed)
    router = CompositionalSkillRouter(in_dim=SKILL_FEAT_DIM, n_skills=len(SKILL_NAMES), hidden=44)
    opt_r = torch.optim.AdamW(router.parameters(), lr=4e-3, weight_decay=1e-3)
    xt_r, st_r = torch.from_numpy(X_tr), torch.from_numpy(S_tr)
    for _ in range(120):
        opt_r.zero_grad()
        loss = F.cross_entropy(router(xt_r), st_r)
        loss.backward()
        opt_r.step()
    router.eval()
    with torch.no_grad():
        router_ev_preds = router(torch.from_numpy(X_ev)).argmax(-1).numpy()
    router_acc = float(np.mean(router_ev_preds == S_ev))

    n_ops = len(ALL_OPS)
    budget_sweep: dict[str, Any] = {}
    trained_artifacts: dict[str, Any] = {"router": router, "shared": {}, "specialized": {}}

    for bname, (hid, depth) in BUDGET_SPECS.items():
        # 1. Shared adapter trained on ALL equal training data
        shared_m = SharedMultiSkillAdapter(hidden=hid, depth=depth)
        _train_module(shared_m, X_tr, Y_tr, epochs=110, seed=seed)
        trained_artifacts["shared"][bname] = shared_m

        def _shared_fn(s, m=shared_m):
            x = extract_skill_features(contract_kind=s["contract_kind"], spec=s.get("spec") or {}, raw_text=s["raw_text"], verifier_failures=s["verifier_failures"], genre=s["genre"])
            with torch.no_grad():
                p = torch.sigmoid(m(torch.from_numpy(x[None]))).squeeze(0).numpy()
            return [ALL_OPS[i] for i in range(n_ops) if p[i] >= 0.5], bool(p[n_ops] >= 0.5)

        res_shared = _eval_zoo_model(_shared_fn, ev_samples)

        # 2. Specialized per-skill adapters (6 dedicated modules, each trained strictly on its skill's train rows!)
        spec_mods: dict[str, MicroSkillModule] = {}
        for si, sk in enumerate(SKILL_NAMES):
            sm = MicroSkillModule(hidden=hid, depth=depth)
            mask = S_tr == si
            _train_module(sm, X_tr[mask], Y_tr[mask], epochs=110, seed=seed + si)
            spec_mods[sk] = sm
        trained_artifacts["specialized"][bname] = spec_mods

        # 3. Compositional Skill Routing (Router selects specialized module k at inference!)
        def _comp_fn(s, mods=spec_mods):
            x = extract_skill_features(contract_kind=s["contract_kind"], spec=s.get("spec") or {}, raw_text=s["raw_text"], verifier_failures=s["verifier_failures"], genre=s["genre"])
            xt = torch.from_numpy(x[None])
            with torch.no_grad():
                k = int(router(xt).argmax(-1).item())
                p = torch.sigmoid(mods[SKILL_NAMES[k]](xt)).squeeze(0).numpy()
            return [ALL_OPS[i] for i in range(n_ops) if p[i] >= 0.5], bool(p[n_ops] >= 0.5)

        res_comp = _eval_zoo_model(_comp_fn, ev_samples)

        # Per-skill breakdown for compositional routing
        per_skill = {}
        for sk in SKILL_NAMES:
            sub = [s for s in ev_samples if s["skill"] == sk]
            per_skill[sk] = _eval_zoo_model(_comp_fn, sub)

        p_one = count_params(shared_m)
        budget_sweep[bname] = {
            "hidden": hid,
            "depth": depth,
            "params_per_module": p_one,
            "memory_kb_fp32": round(p_one * 4 / 1024.0, 2),
            "compositional_total_params": p_one * len(SKILL_NAMES) + count_params(router),
            "shared_adapter": res_shared,
            "compositional_specialized": res_comp,
            "per_skill_compositional": per_skill,
        }

    # Controls:
    # A. Untrained adapter control (16K random init)
    torch.manual_seed(seed + 999)
    untrained = SharedMultiSkillAdapter(hidden=90, depth=2)
    def _untr_fn(s):
        x = extract_skill_features(contract_kind=s["contract_kind"], spec=s.get("spec") or {}, raw_text=s["raw_text"], verifier_failures=s["verifier_failures"], genre=s["genre"])
        with torch.no_grad():
            p = torch.sigmoid(untrained(torch.from_numpy(x[None]))).squeeze(0).numpy()
        return [ALL_OPS[i] for i in range(n_ops) if p[i] >= 0.5], bool(p[n_ops] >= 0.5)
    ctrl_untrained = _eval_zoo_model(_untr_fn, ev_samples)

    # B. Deterministic constructive solver control (applies exact constructive operators ONLY when verifier fails!)
    def _det_fn(s):
        if len(s["verifier_failures"]) == 0:
            return [], False
        return list(SKILL_OPERATORS[s["skill"]]), True
    ctrl_det = _eval_zoo_model(_det_fn, ev_samples)

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        torch.save(router.state_dict(), save_dir / "compositional_router.pt")
        for bname in ("16K", "29K"):
            torch.save(trained_artifacts["shared"][bname].state_dict(), save_dir / f"shared_{bname}.pt")
            for sk, m in trained_artifacts["specialized"][bname].items():
                torch.save(m.state_dict(), save_dir / f"skill_{sk}_{bname}.pt")

    report = {
        "schema": "QANDIL-GYM-04/phase_b_microskill_zoo/v1",
        "executed_utc": datetime.now(timezone.utc).isoformat(),
        "train_roots": len({s["root_id"] for s in tr_samples}),
        "train_samples": len(tr_samples),
        "eval_roots": len({s["root_id"] for s in ev_samples}),
        "eval_samples": len(ev_samples),
        "root_overlap": 0,
        "compositional_router_params": count_params(router),
        "compositional_router_accuracy": round(router_acc, 4),
        "budget_sweep": budget_sweep,
        "controls": {
            "untrained_16K_adapter": ctrl_untrained,
            "deterministic_constructive_solver_ceiling": ctrl_det,
        },
    }
    return trained_artifacts, report
