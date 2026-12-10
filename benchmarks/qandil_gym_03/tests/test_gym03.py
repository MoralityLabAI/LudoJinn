"""Comprehensive CPU pytest suite for QANDIL-GYM-03 (generators, solvers, evaluator v3, QG-04..08)."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pytest
import torch

from benchmarks.qandil_gym_03.bpd.qg05_bpd_causal import run_qg05_bpd_study
from benchmarks.qandil_gym_03.distillation.qg06_distill import run_qg06_distillation
from benchmarks.qandil_gym_03.evaluator.evaluator_v3 import check_hud_contrast_pixels
from benchmarks.qandil_gym_03.evaluator.mutations import run_mutation_suite
from benchmarks.qandil_gym_03.generators import GENRES, generate_task
from benchmarks.qandil_gym_03.routing.agonist_instrumented import FEAT_DIM, InstrumentedLoopedAgonist
from benchmarks.qandil_gym_03.routing.qg04_npu_router import train_and_evaluate_qg04
from benchmarks.qandil_gym_03.solvers.reference_solvers import solve_task_world

GYM_ROOT = Path(__file__).resolve().parents[1]


def test_all_six_generators_produce_verified_solvable_certificates():
    for genre in GENRES:
        task = generate_task(f"test_{genre}", "train", genre, "pytest-seed-v1")
        assert task.certificate["solvable"] is True
        assert task.certificate["optimal_steps"] >= 3
        recheck = solve_task_world(genre, task.world_spec)
        assert recheck.solvable is True
        assert recheck.initial_state_hash == task.certificate["initial_state_hash"]


def test_split_manifest_and_confirmation_seal_integrity():
    manifest = json.loads((GYM_ROOT / "configs" / "split_manifest.json").read_text(encoding="utf-8"))
    seal = json.loads((GYM_ROOT / "receipts" / "confirmation_seal.json").read_text(encoding="utf-8"))
    assert len(manifest["splits"]["train"]) == 24
    assert len(manifest["splits"]["dev"]) == 6
    assert len(manifest["splits"]["confirmation"]) == 12
    assert seal["confirmation_roots_count"] == 12
    # Root IDs must be strictly disjoint across splits
    s_tr = {x["root_id"] for x in manifest["splits"]["train"]}
    s_dv = {x["root_id"] for x in manifest["splits"]["dev"]}
    s_cf = {x["root_id"] for x in manifest["splits"]["confirmation"]}
    assert not (s_tr & s_dv) and not (s_tr & s_cf) and not (s_dv & s_cf)


def test_hud_contrast_detector_catches_pale_on_ivory_and_accepts_dark_bar():
    # Clean dark 62px bar with white text
    clean = np.full((384, 512, 3), [232, 220, 192], dtype=np.float32)
    clean[0:62, :, :] = [8, 20, 46]
    clean[12:20, 50:220, :] = [247, 230, 181]
    clean[40:48, 50:220, :] = [255, 255, 255]
    r_clean = check_hud_contrast_pixels(clean)
    assert r_clean["hud_contrast_ok"] is True

    # Broken 24px bar with pale ivory text drawn over bright ivory floor!
    broken = np.full((384, 512, 3), [232, 220, 192], dtype=np.float32)
    broken[0:24, :, :] = [8, 20, 46]
    broken[8:16, 50:220, :] = [247, 230, 181]
    broken[40:48, 50:220, :] = [250, 245, 220]
    r_broken = check_hud_contrast_pixels(broken)
    assert r_broken["hud_contrast_ok"] is False


def test_all_14_solver_adversarial_mutations_rejected_fast():
    res = run_mutation_suite(run_browser_mutations=False)
    assert res["total_mutations"] == 14
    assert res["mutations_killed"] == 14
    assert res["specific_gates_caught"] == 14
    assert res["all_mutations_rejected"] is True


def test_qg04_qg05_qg06_leakage_guards_and_shapes(tmp_path: Path):
    def _mk_rec(rid: str, split: str, ok: bool, rep: bool):
        return {
            "case_id": f"{rid}_c",
            "root_id": rid,
            "split": split,
            "genre": "qandil_dungeon",
            "contract_kind": "balance_math" if not ok else "character",
            "prompt_text": "Return JSON",
            "local_output": '{"ok": true}' if ok else "{bad",
            "local_valid": ok,
            "parsed_ok": ok,
            "key_coverage": 1.0 if ok else 0.25,
            "verifier_failures": [] if ok else ["wrong_at_least_one_fraction"],
            "local_gen_tokens": 80,
            "local_wall_s": 2.0,
            "local_repair_valid": rep,
            "local_repair_gen_tokens": 60,
            "local_repair_wall_s": 1.5,
            "teacher_output": '{"at_least_one": "1/2"}',
            "teacher_valid": True,
            "teacher_gen_tokens": 500,
            "teacher_prompt_tokens": 200,
            "teacher_wall_s": 4.0,
        }

    tr = [_mk_rec(f"r_tr_{i}", "train", i % 3 == 0, i % 3 == 1) for i in range(18)]
    ev = [_mk_rec(f"r_ev_{i}", "dev", i % 3 == 0, i % 3 == 1) for i in range(9)]

    # Split leakage must raise!
    with pytest.raises(RuntimeError, match="Split leakage"):
        train_and_evaluate_qg04(tr, tr[:3], epochs=2)

    # Confirmation root in QG-06 distillation must raise!
    with pytest.raises(RuntimeError, match="Contamination guard"):
        run_qg06_distillation(
            [_mk_rec("r_cf_1", "confirmation", False, False)],
            ev,
            dataset_jsonl=tmp_path / "d.jsonl",
            skills_json=tmp_path / "s.json",
        )

    # Instrumented forward trace captures h_0..h_R and Delta h_r cleanly
    m = InstrumentedLoopedAgonist(in_dim=FEAT_DIM, d_model=64, d_ff=128)
    tr_out = m.forward_trace(torch.randn(4, FEAT_DIM), loops=4)
    assert len(tr_out["states"]) == 5
    assert len(tr_out["deltas"]) == 4

    bpd = run_qg05_bpd_study(m, tr, ev, loops=4, rank=4, split_label="pytest_dev")
    assert "causal_interventions_by_depth" in bpd
    assert len(bpd["observational_probes_by_depth"]) == 5
