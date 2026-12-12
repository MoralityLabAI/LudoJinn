"""CPU-only unit, contract, parity, sealing, and leak-audit tests for LUDO-OMNI-01."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys

import numpy as np
import pytest

LO_DIR = Path(__file__).resolve().parents[1]
if str(LO_DIR) not in sys.path:
    sys.path.insert(0, str(LO_DIR))

from src.env_world import (  # noqa: E402
    ACTION_VOCAB,
    FAMILY_SPECS,
    build_public_observation,
    generate_world_root,
    initial_state,
    legal_actions,
    normalized_regret,
    solve_public_pomdp_q_values,
    step_engine,
    verify_no_hidden_leakage,
)
from src.eval_metrics import (  # noqa: E402
    evaluate_closed_loop_rollouts,
    evaluate_transition_predictions,
    paired_cluster_bootstrap_ci,
    render_state_png_bytes_fast,
    scripted_greedy_heuristic_policy,
)
from src.renderer import extract_spatial_tile_features  # noqa: E402


def test_family_splits_strictly_disjoint():
    by_sp = {"train": set(), "dev": set(), "confirm": set()}
    for f in FAMILY_SPECS:
        by_sp[f["split"]].add(f["family_id"])
    assert len(by_sp["train"]) == 12
    assert len(by_sp["dev"]) == 4
    assert len(by_sp["confirm"]) == 4
    assert by_sp["train"].isdisjoint(by_sp["dev"])
    assert by_sp["train"].isdisjoint(by_sp["confirm"])
    assert by_sp["dev"].isdisjoint(by_sp["confirm"])


def test_pomdp_public_information_belief_and_no_hidden_leak():
    w0 = generate_world_root(FAMILY_SPECS[0], 1, "unit-test-seed-001")
    w1 = copy.deepcopy(w0)
    w1["_evaluator_hidden"]["blessed_shrine"] = 1 - w0["_evaluator_hidden"]["blessed_shrine"]

    s0 = initial_state(w0, rule_mode="base")
    pub0 = build_public_observation(w0, s0, modality_regime="complementary_visual")
    pub1 = build_public_observation(w1, s0, modality_regime="complementary_visual")
    verify_no_hidden_leakage(pub0, w0)
    verify_no_hidden_leakage(pub1, w1)

    # Before reveal, changing hidden blessed shrine MUST yield byte-identical public text, render state, PNG, and POMDP Q-values!
    assert pub0["public_text"] == pub1["public_text"]
    assert pub0["public_render_state"] == pub1["public_render_state"]
    png0 = render_state_png_bytes_fast(pub0["public_render_state"])
    png1 = render_state_png_bytes_fast(pub1["public_render_state"])
    assert png0 == png1

    q0 = solve_public_pomdp_q_values(w0, s0)
    q1 = solve_public_pomdp_q_values(w1, s0)
    assert q0["q_values"] == q1["q_values"]
    assert q0["belief_mode"] == "unrevealed_uniform_50_50"
    assert normalized_regret(q0, q0["best_action"]) == 0.0


def test_spatial_feature_extraction_and_move_sensitivity():
    w = generate_world_root(FAMILY_SPECS[12], 1, "unit-test-seed-dev-001")
    st = initial_state(w, rule_mode="base")
    pub_a = build_public_observation(w, st)
    fa = extract_spatial_tile_features(render_state_png_bytes_fast(pub_a["public_render_state"]))
    assert fa.shape == (6, 6, 12)
    assert fa.dtype == np.float16
    assert np.isfinite(fa).all()

    move = next(a for a in legal_actions(w, st) if a in ("UP", "DOWN", "LEFT", "RIGHT"))
    ns, _, _ = step_engine(w, st, move)
    pub_b = build_public_observation(w, ns)
    fb = extract_spatial_tile_features(render_state_png_bytes_fast(pub_b["public_render_state"]))
    assert np.abs(fa.astype(np.float32) - fb.astype(np.float32)).max() > 0.05


def test_heuristic_and_pomdp_closed_loop_rollout_and_cluster_ci():
    worlds = [generate_world_root(FAMILY_SPECS[i], 1, f"unit-test-roll-{i}") for i in range(4)]
    r_heur = evaluate_closed_loop_rollouts(worlds, lambda w, s, p: (scripted_greedy_heuristic_policy(w, s), False))
    r_opt = evaluate_closed_loop_rollouts(worlds, lambda w, s, p: (solve_public_pomdp_q_values(w, s)["best_action"], False))
    assert r_opt["n_episodes"] == 8
    assert r_opt["mean_episode_score"] >= r_heur["mean_episode_score"]
    assert r_opt["mean_step_regret"] == 0.0

    ci = paired_cluster_bootstrap_ci(
        {k: v["mean_score"] for k, v in r_opt["by_root"].items()},
        {k: v["mean_score"] for k, v in r_heur["by_root"].items()},
        n_boot=500,
    )
    assert ci["n_clusters"] == 4
    assert ci["mean_diff"] >= 0.0


def test_phase0_seal_and_receipts_integrity():
    seal_p = LO_DIR / "receipts" / "confirmation_seal.json"
    p0_p = LO_DIR / "receipts" / "phase0_replay_observation.json"
    assert seal_p.is_file() and p0_p.is_file()
    seal = json.loads(seal_p.read_text(encoding="utf-8"))
    p0 = json.loads(p0_p.read_text(encoding="utf-8"))
    assert seal["confirm_labels_in_repo"] is False
    assert seal["train_roots"] == 48 and seal["dev_roots"] == 16 and seal["confirm_roots"] == 16
    assert p0["all_parity_passed"] is True
    assert p0["historical_pr01_fixture"]["nonblank_and_interactive"] is True
    assert p0["confirmation_seal_sha256"] == seal["seal_digest_sha256"]
    # Ensure NO confirm worlds or confirm transitions were accidentally committed inside the Git repo!
    for p in LO_DIR.rglob("*"):
        assert "worlds_confirm" not in p.name
        assert "confirm_custody" not in p.name


def test_basil_backbone_tiny_looped_cpu_forward_and_lora_zero_drift():
    torch = pytest.importorskip("torch")
    from src.basil_backbone import BasilConfig, BasilModel
    from src.basil_player import LoRALinear, MultimodalPrefixProjector, compute_base_weight_digest

    cfg = BasilConfig(
        vocab_size=64, dim=64, n_layers=6, n_heads=4, cond_dim=32,
        mlp_ratio=2, loop_layers=[1, 2], loop_train_max_loops=3, loop_inference_loops=3,
        loop_input_injection="prelude", loop_state_init="noise", loophole=True,
    )
    model = BasilModel(cfg)
    for p in model.parameters():
        p.requires_grad_(False)
    model.backbone.layers["1"].attn_out = LoRALinear(model.backbone.layers["1"].attn_out, r=4, alpha=8.0)
    d_pre = compute_base_weight_digest(model)

    proj = MultimodalPrefixProjector(hidden_dim=64, spatial_pix_dim=12, spatial_vgrid_dim=32, use_spatial=True, use_vgrid=False, use_wemm=True, wemm_dim=32)
    head = torch.nn.Linear(64, len(ACTION_VOCAB))

    tok = torch.randint(0, 64, (2, 8))
    sp = torch.randn(2, 6, 6, 12)
    wi = torch.randn(2, 32)
    wt = torch.randn(2, 32)
    pref = proj.build_prefix(2, torch.device("cpu"), spatial_pix=sp, wemm_img=wi, wemm_txt=wt)
    h = torch.cat([pref, model.backbone.tok_embeddings(tok), proj.act_query_token.expand(2, 1, -1)], dim=1)
    S = h.shape[1]
    pos = torch.arange(S).unsqueeze(0).expand(2, S)
    cond = model.backbone.conditioning(torch.zeros(2, 1)).expand(2, S, -1)
    out, loop_states, _, rot, base_cond = model.backbone(h, pos, cond, None, n_loops=3, noise_seed=1337, return_loop_states=True)
    assert len(loop_states) == 3
    logits = head(out[:, -1, :])
    loss = logits.pow(2).mean()
    loss.backward()
    assert model.backbone.layers["1"].attn_out.lora_B.grad is not None
    # Step LoRA only and assert base weight digest is strictly unchanged!
    with torch.no_grad():
        model.backbone.layers["1"].attn_out.lora_B -= 0.01 * model.backbone.layers["1"].attn_out.lora_B.grad
    assert compute_base_weight_digest(model) == d_pre


def test_all_campaign_receipts_and_datagoblin_handoff_integrity():
    rec_dir = LO_DIR / "receipts"
    required = [
        "confirmation_seal.json",
        "phase0_replay_observation.json",
        "phase1a_wemm09b_cache.json",
        "phase1b_smoke64.json",
        "phase1b_dev_v1_diagnostic.json",
        "phase1b_dev_summary.json",
        "phase1b_confirm_final.json",
        "step4_wemm35b_teacher.json",
        "phase2a_bpd_recurrent.json",
        "phase2b_theta200m.json",
        "phase2c_datagoblin_experience.json",
        "phase3_bundle_manifest.json",
        "phase3_lowmem_smoke32.json",
    ]
    for name in required:
        assert (rec_dir / name).is_file(), f"Missing required receipt: {name}"

    seal = json.loads((rec_dir / "confirmation_seal.json").read_text(encoding="utf-8"))
    wemm = json.loads((rec_dir / "phase1a_wemm09b_cache.json").read_text(encoding="utf-8"))
    sm64 = json.loads((rec_dir / "phase1b_smoke64.json").read_text(encoding="utf-8"))
    dev = json.loads((rec_dir / "phase1b_dev_summary.json").read_text(encoding="utf-8"))
    conf = json.loads((rec_dir / "phase1b_confirm_final.json").read_text(encoding="utf-8"))
    bpd = json.loads((rec_dir / "phase2a_bpd_recurrent.json").read_text(encoding="utf-8"))
    th = json.loads((rec_dir / "phase2b_theta200m.json").read_text(encoding="utf-8"))
    dg = json.loads((rec_dir / "phase2c_datagoblin_experience.json").read_text(encoding="utf-8"))
    bman = json.loads((rec_dir / "phase3_bundle_manifest.json").read_text(encoding="utf-8"))
    sm32 = json.loads((rec_dir / "phase3_lowmem_smoke32.json").read_text(encoding="utf-8"))
    w35 = json.loads((rec_dir / "step4_wemm35b_teacher.json").read_text(encoding="utf-8"))

    # Phase 1A / 1B checks
    assert wemm["separate_modality_encoding"] is True
    assert wemm["vision_spatial_pca_fit_split"] == "train_only"
    assert sm64["zero_base_weight_drift"] is True
    assert sm64["all_grads_finite_nonzero"] is True
    assert sm64["reload_max_abs_diff"] < 1e-4
    assert dev["seeds"] == [17, 29, 41]
    assert conf["seal_digest_verified"] == seal["seal_digest_sha256"]
    assert conf["confirm_transitions"] == 512 and conf["confirm_perturbations"] == 160

    # Step 4 honest blocker check
    assert w35["runtime_verified"] is False
    assert w35["inference_completed"] is False

    # Phase 2A / 2B / 2C checks
    assert bpd["n_loops"] == 4 and len(bpd["loop_dynamics"]["confirm"]["per_loop_eval"]) == 4
    assert set(("causal_bpd", "shuffled_bpd", "pca")).issubset(bpd["interventions"].keys())
    assert th["anchor_windows"] == 8 and th["anchor_recon_cosine"] > 0.5
    assert dg["schema"] == "DataCorpusHandoff/v1"
    assert dg["provenance"]["paid_api_calls"] == 0
    assert dg["split_isolation_audit"]["audit_passed"] is True
    assert dg["split_isolation_audit"]["dev_root_overlap"] == 0
    assert dg["split_isolation_audit"]["confirm_root_overlap"] == 0
    assert dg["quality_summary"]["episodes_replay_verified"] == 256
    assert dg["quality_summary"]["transitions_rejected"] == 0
    assert dg["quality_summary"]["outcomes_separated_from_model_explanations"] is True

    # Verify exported DataGoblin JSONL exists, hash matches, and zero eval family appears!
    dg_jsonl = LO_DIR / "datagoblin_export" / dg["shards"][0]["filename"]
    assert dg_jsonl.is_file()
    from hashlib import sha256
    assert sha256(dg_jsonl.read_bytes()).hexdigest() == dg["shards"][0]["sha256"]
    eval_fams = {f["family_id"] for f in FAMILY_SPECS if f["split"] != "train"}
    lines = dg_jsonl.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 256
    for ln in lines[:16]:
        ep = json.loads(ln)
        assert ep["family_id"] not in eval_fams
        assert ep["replay_verified"] is True
        assert "verified_outcome" in ep["transitions"][0]
        assert "model_diagnostics" in ep["transitions"][0]

    # Phase 3 bundle & low-memory smoke checks
    assert bman["confirm_labels_excluded"] is True
    assert bman["confirm_seal_digest_sha256"] == seal["seal_digest_sha256"]
    assert sm32["within_3_2_gib_allocated_target"] is True
    assert sm32["peak_vram_allocated_gib"] <= 3.2
    assert sm32["zero_base_weight_drift"] is True
    assert sm32["all_grads_finite_nonzero"] is True
    assert sm32["parity_nf4_vs_bf16_dev"]["masked_action_agreement_rate"] >= 0.90
    assert "NOT a physical RTX 3050" in sm32["hardware_caveat"]


def test_repo_scrub_and_zero_credential_or_confirm_leak():
    forbidden_all = ("C:\\Users\\", "C:/Users/", "ghp_", "hf_")
    forbidden_data = ("confirm_custody", "worlds_confirm")
    for p in LO_DIR.rglob("*"):
        if not p.is_file() or "__pycache__" in p.parts:
            continue
        assert "worlds_confirm" not in p.name
        assert "confirm_custody" not in p.name
        if p.suffix in (".py", ".md", ".json", ".jsonl", ".html", ".txt"):
            if p.name == "test_ludo_omni_01.py":
                continue
            txt = p.read_text(encoding="utf-8", errors="ignore")
            for bad in forbidden_all:
                assert bad not in txt, f"Forbidden string {bad!r} leaked in {p.relative_to(LO_DIR)}"
            if p.suffix in (".json", ".jsonl"):
                for bad in forbidden_data:
                    assert bad not in txt, f"Confirm artifact reference {bad!r} leaked in {p.relative_to(LO_DIR)}"

