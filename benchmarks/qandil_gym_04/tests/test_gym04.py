"""CPU-only unit & integrity test suite for QANDIL-GYM-04 (safe for GitHub Actions CI)."""
from __future__ import annotations

import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch

from benchmarks.qandil_gym_03.agents.backends import verify_contract_task
from benchmarks.qandil_gym_03.routing.agonist_instrumented import FEAT_DIM, InstrumentedLoopedAgonist
from benchmarks.qandil_gym_04.bpd.recurrent_skill_geometry import (
    EqualParamOrdinaryAdapter,
    RecurrentSkillUpdateModule,
    _random_subspace,
)
from benchmarks.qandil_gym_04.evaluator.evaluator_v4 import measure_room_viewport_coverage
from benchmarks.qandil_gym_04.generators.fresh_suite import generate_unseen_composition
from benchmarks.qandil_gym_04.microskills.zoo import (
    BUDGET_SPECS,
    SKILL_FEAT_DIM,
    SKILL_NAMES,
    CompositionalSkillRouter,
    MicroSkillModule,
    count_params,
)
from benchmarks.qandil_gym_04.routing.adaptive_halting import StepwiseHaltingController
from benchmarks.qandil_gym_04.solvers.constructive_solvers import (
    apply_math_operators,
    apply_sprite_operators,
    repair_sprite_constructive,
    solve_balance_math_constructive,
    solve_cooldown_constructive,
)

GYM04 = Path(__file__).resolve().parent.parent


def test_constructive_sprite_solver_fixes_11char_and_disconnected_sprites():
    spec = {
        "id": "player_wayfarer",
        "width": 12,
        "height": 12,
        "required_palette_keys": ["K", "W", "T", "G", "S", "A"],
        "must_be_connected": True,
        "min_ink_fraction": 0.28,
        "max_ink_fraction": 0.72,
    }
    broken = {
        "id": "player_wayfarer",
        "pixels": ["...KWK.....", "....W......"] + ["..........." for _ in range(8)] + [".........K."],
    }
    v0 = verify_contract_task("art_sprite", spec, json.dumps(broken))
    assert not v0["passed"]
    fixed = repair_sprite_constructive(broken, spec)
    v1 = verify_contract_task("art_sprite", spec, json.dumps(fixed))
    assert v1["passed"], f"Constructive sprite solver failed: {v1}"


def test_constructive_balance_math_and_cooldown_solvers():
    spec = {
        "charm_probability": "3/7",
        "draws": 4,
        "combat_economy": {
            "stamina_cap": 12,
            "regen_per_turn": 3,
            "max_turns": 7,
            "boss_hp": 54,
            "drop_prob": "3/7",
            "gold_reward": 35,
            "min_stamina_cost": 5,
            "max_weapon_dmg": 18,
        },
    }
    broken = {"at_least_one": "10/49", "stamina_cost": 2, "weapon_dmg": 2, "expected_gold": "10"}
    assert not verify_contract_task("balance_math", spec, json.dumps(broken))["passed"]
    fixed = solve_balance_math_constructive(broken, spec)
    assert verify_contract_task("balance_math", spec, json.dumps(fixed))["passed"]

    # Partial atomic operator application works cleanly too
    only_alo = apply_math_operators(fixed, spec, ["recompute_alo_fraction"])
    assert only_alo["at_least_one"] == fixed["at_least_one"]

    cd_spec = {
        "cooldown_ms": 250,
        "events": [{"t_ms": 0}, {"t_ms": 100}, {"t_ms": 250}, {"t_ms": 400}, {"t_ms": 500}],
        "expected_accepted_timestamps": [0, 250, 500],
    }
    cd_fixed = solve_cooldown_constructive({}, cd_spec)
    assert verify_contract_task("debugging_cooldown", cd_spec, json.dumps(cd_fixed))["passed"]


def test_fresh_unseen_composition_and_sealed_confirmation_isolation():
    t = generate_unseen_composition("test_uc_01", "dev", "unit-test-seed-uc01")
    assert t.genre == "unseen_composition"
    assert t.certificate["solvable"] is True
    assert "balance_math" in t.contracts_spec and "art_sprite" in t.contracts_spec

    # Confirmation directory MUST NOT exist inside the public repo!
    assert not (GYM04 / "tasks" / "confirmation").exists()
    seal = json.loads((GYM04 / "receipts" / "confirmation_seal_qg04.json").read_text(encoding="utf-8"))
    assert seal["confirmation_roots_count"] == 64
    assert seal["satisfies_evalmath_59_root_sham_floor"] is True

    # Train (64) and Dev (16) roots must be strictly disjoint from each other and from confirmation!
    tr_ids = {p.stem for p in (GYM04 / "tasks" / "train").glob("*.json")}
    dv_ids = {p.stem for p in (GYM04 / "tasks" / "dev").glob("*.json")}
    cf_ids = {c["root_id"] for c in seal["commitments"]}
    assert len(tr_ids) == 64 and len(dv_ids) == 16 and len(cf_ids) == 64
    assert tr_ids.isdisjoint(dv_ids) and tr_ids.isdisjoint(cf_ids) and dv_ids.isdisjoint(cf_ids)


def test_microskill_zoo_parameter_budgets_and_datagoblin_handoff_no_leak():
    for bname, (hid, depth) in BUDGET_SPECS.items():
        m = MicroSkillModule(hidden=hid, depth=depth)
        p = count_params(m)
        assert p > 500
        out = m(torch.zeros((3, SKILL_FEAT_DIM)))
        assert out.shape[0] == 3
    router = CompositionalSkillRouter()
    assert router(torch.zeros((2, SKILL_FEAT_DIM))).shape == (2, len(SKILL_NAMES))

    handoff_path = GYM04 / "datagoblin_export" / "data_corpus_handoff.json"
    if handoff_path.exists():
        doc = json.loads(handoff_path.read_text(encoding="utf-8"))
        assert doc["schema_version"] == "1.0"
        assert doc["evaluation_items_exported_to_training"] is False
        assert doc["raw_content_in_manifest"] is False
        assert doc["larger_model_training_permitted"] is False


def test_phase_c_recurrent_update_and_phase_d_halting_shapes():
    base = InstrumentedLoopedAgonist(d_model=512, d_ff=1024)
    Us = [_random_subspace(512, 8, seed=100 + k) for k in range(len(SKILL_NAMES))]
    # Orthonormality check
    eye8 = torch.eye(8)
    assert torch.allclose(Us[0].T @ Us[0], eye8, atol=1e-4)

    rec_mod = RecurrentSkillUpdateModule(512, SKILL_FEAT_DIM, 8, len(SKILL_NAMES), 20, Us)
    core_p = sum(p.numel() for p in rec_mod.f_skills.parameters())
    ord_mod = EqualParamOrdinaryAdapter(512, SKILL_FEAT_DIM, 20, core_p)
    x_c = torch.randn((4, FEAT_DIM))
    x_e = torch.randn((4, SKILL_FEAT_DIM))
    sk = torch.tensor([0, 1, 2, 3])
    logits_r, z_tr = rec_mod(base, x_c, x_e, sk, loops=2)
    logits_o = ord_mod(base, x_c, x_e, loops=2)
    assert logits_r.shape == (4, 20) and logits_o.shape == (4, 20) and len(z_tr) == 2

    ctrl = StepwiseHaltingController(512, use_bpd_features=True, bpd_rank=8)
    al, gl, cl = ctrl(torch.randn((4, 512)), step_r=2, bpd_feat=torch.randn((4, 10)))
    assert al.shape == (4, 4) and gl.shape == (4,) and cl.shape == (4,)


def test_evaluator_v4_room_scaling_catches_tile16_shrinkage():
    # Simulated 512x384 canvas: 62px dark HUD on top, full tiled colorful room below -> PASSES!
    full = np.zeros((384, 512, 3), dtype=np.float32)
    full[:62, :, :] = [8, 20, 46]
    rng = np.random.default_rng(7)
    full[62:, :, :] = rng.integers(40, 230, size=(322, 512, 3)).astype(np.float32)
    r_full = measure_room_viewport_coverage(full, {"x": 0, "y": 0, "w": 512, "h": 384})
    assert r_full["room_scaling_ok"] is True

    # Simulated TILE=16 quadrant-shrunk bug (only top-left 256x130 painted, rest dead dark background!) -> CAUGHT!
    shrunk = np.zeros((384, 512, 3), dtype=np.float32)
    shrunk[:, :, :] = [8, 20, 46]
    shrunk[62:192, :256, :] = rng.integers(40, 230, size=(130, 256, 3)).astype(np.float32)
    r_shrunk = measure_room_viewport_coverage(shrunk, {"x": 0, "y": 0, "w": 512, "h": 384})
    assert r_shrunk["room_scaling_ok"] is False
    assert r_shrunk["coverage_ratio"] < 0.50
