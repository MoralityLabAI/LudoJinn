"""Phase 2: Causal BPD vs Shuffled BPD vs Rank-Matched PCA on Basil-1B's 4 Recurrent Loops,
plus Anchored `weightspacelabs/theta-200M` Weight-Space Adaptation vs PCA & Dense LoRA.

Strictly adheres to PROTOCOL.md:
  - All subspaces (causal BPD, shuffled BPD, PCA, Theta semantic bridge) are fitted ONLY on TRAIN.
  - Steering strength alpha / bridge hyperparams selected ONLY on DEV; evaluated ONCE on SEALED CONFIRM.
  - Reports loop-wise action KL, per-loop gradient energy, held-out repair success, protected behavior
    retention, latency, Theta tangent-energy coverage, gradient-delivery cosine, and matched-budget
    adaptation deltas — recording negative results honestly!
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .basil_player import BasilMultimodalPlayer, build_basil_player
from .env_world import ACTION_VOCAB
from .eval_metrics import evaluate_transition_predictions
from .train_eval import CachedSplitData, compute_policy_loss, _seed_everything


def _collect_loop_trajectories_and_grads(
    player: BasilMultimodalPlayer,
    data: CachedSplitData,
    indices: np.ndarray,
    *,
    batch_size: int = 16,
    device: str = "cuda",
    compute_grads: bool = True,
) -> dict[str, Any]:
    """Capture per-loop `[ACT]` states h_0..h_3, per-loop logits p_0..p_3, loop KLs, and per-loop grad energy."""
    player.eval()
    n_loops = player.n_loops
    all_h = [[] for _ in range(n_loops)]
    all_logits = [[] for _ in range(n_loops)]
    all_grad = [[] for _ in range(n_loops)]
    grad_energy_sum = np.zeros(n_loops, dtype=np.float64)
    kl_sums = np.zeros(max(1, n_loops - 1), dtype=np.float64)
    delta_norms = np.zeros(max(1, n_loops - 1), dtype=np.float64)
    total_n = 0

    for start in range(0, len(indices), batch_size):
        b_idx = indices[start : start + batch_size]
        b = data.get_batch(b_idx, device=device)
        tok, valid = player.encode_texts(b["texts"], device=device)
        B = len(b_idx)

        if compute_grads:
            player.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=player.compute_dtype):
                info = player(
                    tok, valid,
                    spatial_pix=b["spatial_pix"], spatial_vgrid=b["spatial_vgrid"],
                    wemm_img=b["wemm_img"], wemm_txt=b["wemm_txt"],
                    noise_seed=1337, return_loop_info=True,
                )
            for h_r in info["loop_states"]:
                h_r.retain_grad()
            loss = compute_policy_loss(info["logits"], b["legal_mask"], b["best_idx"], b["q_matrix"])
            loss.backward()
        else:
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=player.compute_dtype):
                info = player(
                    tok, valid,
                    spatial_pix=b["spatial_pix"], spatial_vgrid=b["spatial_vgrid"],
                    wemm_img=b["wemm_img"], wemm_txt=b["wemm_txt"],
                    noise_seed=1337, return_loop_info=True,
                )

        lmask = b["legal_mask"]
        probs = []
        for r in range(n_loops):
            hr_act = info["loop_states"][r].mean(dim=1).detach().float().cpu().numpy()
            lr = info["loop_logits"][r].detach().float()
            all_h[r].append(hr_act)
            all_logits[r].append(lr.cpu().numpy())
            p_r = F.softmax(lr.masked_fill(lmask < 0.5, -1e4), dim=-1)
            probs.append(p_r)
            if compute_grads and info["loop_states"][r].grad is not None:
                gr_act = info["loop_states"][r].grad.sum(dim=1).detach().float().cpu().numpy()
                all_grad[r].append(gr_act)
                grad_energy_sum[r] += float(np.sum(gr_act ** 2))

        for r in range(n_loops - 1):
            # KL(p_r || p_{r+1})
            p0 = probs[r].clamp(min=1e-7)
            p1 = probs[r + 1].clamp(min=1e-7)
            kl_val = (p0 * (p0.log() - p1.log())).sum(dim=-1).sum().item()
            kl_sums[r] += float(kl_val)
            dh = all_h[r + 1][-1] - all_h[r][-1]
            delta_norms[r] += float(np.linalg.norm(dh, axis=-1).sum())
        total_n += B

    hs = [np.concatenate(chunks, axis=0) for chunks in all_h]
    lgs = [np.concatenate(chunks, axis=0) for chunks in all_logits]
    grads = [np.concatenate(chunks, axis=0) for chunks in all_grad] if compute_grads else None
    sub_recs = [data.records[int(i)] for i in indices]
    per_loop_eval = [evaluate_transition_predictions(sub_recs, lgs[r])["overall"] for r in range(n_loops)]

    return {
        "n": total_n,
        "h": hs,
        "logits": lgs,
        "grads": grads,
        "per_loop_eval": per_loop_eval,
        "loop_kl_r_to_r1": [round(float(kl_sums[r] / max(1, total_n)), 5) for r in range(n_loops - 1)],
        "loop_delta_norm": [round(float(delta_norms[r] / max(1, total_n)), 4) for r in range(n_loops - 1)],
        "loop_grad_energy": [round(float(grad_energy_sum[r] / max(1, total_n)), 6) for r in range(n_loops)] if compute_grads else None,
    }


def _fit_subspace_and_repair_operator(
    h_r: np.ndarray,       # (N, D) at target loop r (e.g. r=2)
    dh_r: np.ndarray,      # (N, D) h_{r+1} - h_r
    g_r: np.ndarray,       # (N, D) grad_h_r L
    wrong_mask: np.ndarray,
    prot_mask: np.ndarray,
    *,
    kind: str,             # "causal_bpd" | "shuffled_bpd" | "pca"
    rank: int = 16,
    seed: int = 20261211,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit rank-k orthonormal subspace `U (D, k)` and linear repair vector/map strictly on TRAIN!"""
    N, D = h_r.shape
    rng = np.random.default_rng(seed)

    # Protected-behavior top subspace (to keep causal BPD orthogonal to already-correct clean behaviors)
    prot_h = h_r[prot_mask] if prot_mask.sum() >= rank else h_r
    prot_centered = prot_h - prot_h.mean(axis=0, keepdims=True)
    _, _, vt_prot = np.linalg.svd(prot_centered[: min(512, len(prot_centered))], full_matrices=False)
    u_prot = vt_prot[:8].T  # (D, 8)

    if kind == "pca":
        centered = h_r - h_r.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(centered[: min(1024, N)], full_matrices=False)
        U = vt[:rank].T.astype(np.float32)  # (D, rank)
    elif kind == "causal_bpd":
        # Behavioral-Projected Difference: combine negative loss gradient (-g_r) on errors & beneficial loop updates,
        # projected orthogonal to the top protected-behavior subspace u_prot!
        neg_g = -g_r
        # Normalize each sample vector to prevent outlier dominance
        g_norm = np.linalg.norm(neg_g, axis=1, keepdims=True) + 1e-8
        dh_norm = np.linalg.norm(dh_r, axis=1, keepdims=True) + 1e-8
        align = np.maximum(0.0, np.sum((neg_g / g_norm) * (dh_r / dh_norm), axis=1, keepdims=True))
        # Weight errors heavily (3x) and beneficial gradient-aligned loop transitions
        w = np.where(wrong_mask[:, None], 3.0, 0.25 + align)
        mat = w * (neg_g / g_norm + 0.5 * (dh_r / dh_norm))
        # Orthogonalize against protected clean-behavior subspace
        mat = mat - (mat @ u_prot) @ u_prot.T
        _, _, vt = np.linalg.svd(mat[: min(1024, N)], full_matrices=False)
        U = vt[:rank].T.astype(np.float32)
    elif kind == "shuffled_bpd":
        # Identical construction, EXCEPT gradients & error labels are randomly permuted across train items!
        perm = rng.permutation(N)
        neg_g = -g_r[perm]
        w_shuf = wrong_mask[perm]
        g_norm = np.linalg.norm(neg_g, axis=1, keepdims=True) + 1e-8
        dh_norm = np.linalg.norm(dh_r, axis=1, keepdims=True) + 1e-8
        w = np.where(w_shuf[:, None], 3.0, 0.5)
        mat = w * (neg_g / g_norm + 0.5 * (dh_r / dh_norm))
        mat = mat - (mat @ u_prot) @ u_prot.T
        _, _, vt = np.linalg.svd(mat[: min(1024, N)], full_matrices=False)
        U = vt[:rank].T.astype(np.float32)
    else:
        raise ValueError(kind)

    # Fit a clean ridge-regularized projection-space repair operator W_sub (rank, rank) + bias b_sub (rank,)
    # predicting the desired negative-gradient step in U-coordinates ONLY on train examples!
    # Target step in U-space: delta_z = U^T (-g_r / (||g_r|| + eps)) * wrong_indicator
    z_in = h_r @ U  # (N, rank)
    neg_g = -g_r
    g_n = np.linalg.norm(neg_g, axis=1, keepdims=True) + 1e-6
    step_target = np.where(wrong_mask[:, None], (neg_g / g_n) * 0.5, 0.0)
    if kind == "shuffled_bpd":
        step_target = step_target[rng.permutation(N)]
    z_tgt = step_target @ U  # (N, rank)
    # Ridge regression: [z_in, 1] @ theta = z_tgt
    X = np.concatenate([z_in, np.ones((N, 1), dtype=np.float32)], axis=1)
    lam = 10.0 * np.eye(rank + 1, dtype=np.float32)
    theta = np.linalg.solve(X.T @ X + lam, X.T @ z_tgt).astype(np.float32)  # (rank+1, rank)
    return U, theta


@torch.inference_mode()
def _eval_loop_intervention(
    player: BasilMultimodalPlayer,
    data: CachedSplitData,
    base_logits: np.ndarray,
    U: np.ndarray,
    theta: np.ndarray,
    *,
    alpha: float,
    target_loop: int = 2,
    device: str = "cuda",
) -> dict[str, Any]:
    U_t = torch.from_numpy(U).to(device=device, dtype=torch.float32)           # (D, k)
    W_t = torch.from_numpy(theta[:-1]).to(device=device, dtype=torch.float32)  # (k, k)
    b_t = torch.from_numpy(theta[-1:]).to(device=device, dtype=torch.float32)  # (1, k)

    def _intervene(loop_idx: int, hidden: torch.Tensor) -> torch.Tensor:
        if loop_idx != target_loop or alpha == 0.0:
            return hidden
        h_pool = hidden.mean(dim=1).float()  # (B, D)
        z = h_pool @ U_t                     # (B, k)
        dz = z @ W_t + b_t                   # (B, k)
        delta_h = (dz @ U_t.T) * float(alpha)
        return hidden + delta_h[:, None, :].to(hidden.dtype)

    t0 = time.perf_counter()
    chunks = []
    for start in range(0, data.n, 32):
        idx = np.arange(start, min(data.n, start + 32))
        b = data.get_batch(idx, device=device)
        tok, valid = player.encode_texts(b["texts"], device=device)
        with torch.amp.autocast("cuda", dtype=player.compute_dtype):
            lg = player(
                tok, valid,
                spatial_pix=b["spatial_pix"], spatial_vgrid=b["spatial_vgrid"],
                wemm_img=b["wemm_img"], wemm_txt=b["wemm_txt"],
                noise_seed=1337, loop_intervention_fn=_intervene,
            )
        chunks.append(lg.float().cpu().numpy())
    wall_ms = (time.perf_counter() - t0) * 1000.0
    int_logits = np.concatenate(chunks, axis=0)

    base_ev = evaluate_transition_predictions(data.records, base_logits)["overall"]
    int_ev = evaluate_transition_predictions(data.records, int_logits)["overall"]

    # Compute held-out repair success (initially wrong -> fixed) & protected behavior retention (initially right base-rule -> kept right)
    n_wrong_init = 0
    n_repaired = 0
    n_prot_init = 0
    n_prot_kept = 0
    n_corrupted_all = 0
    n_right_all = 0
    for i, r in enumerate(data.records):
        lm = np.asarray(r["legal_mask"], dtype=np.float32)
        a_base = ACTION_VOCAB[int(np.argmax(np.where(lm > 0.5, base_logits[i], -1e9)))]
        a_int = ACTION_VOCAB[int(np.argmax(np.where(lm > 0.5, int_logits[i], -1e9)))]
        ok_b = a_base in r["acceptable_actions"]
        ok_i = a_int in r["acceptable_actions"]
        if not ok_b:
            n_wrong_init += 1
            if ok_i:
                n_repaired += 1
        else:
            n_right_all += 1
            if not ok_i:
                n_corrupted_all += 1
            if r["rule_mode"] == "base":
                n_prot_init += 1
                if ok_i:
                    n_prot_kept += 1

    return {
        "alpha": alpha,
        "legal_action_acc": int_ev["legal_action_acc"],
        "delta_acc": round(int_ev["legal_action_acc"] - base_ev["legal_action_acc"], 4),
        "mean_regret": int_ev["mean_regret"],
        "delta_regret": round(int_ev["mean_regret"] - base_ev["mean_regret"], 4),
        "n_wrong_init": n_wrong_init,
        "n_repaired": n_repaired,
        "repair_success_rate": round(n_repaired / max(1, n_wrong_init), 4),
        "protected_retention_rate": round(n_prot_kept / max(1, n_prot_init), 4),
        "clean_corruption_rate": round(n_corrupted_all / max(1, n_right_all), 4),
        "latency_ms_per_example": round(wall_ms / max(1, data.n), 3),
    }


def run_bpd_study(
    basil_dir: Path,
    work_root: Path,
    receipts_dir: Path,
    champion_ckpt_dir: Path,
    champion_arm: str,
    device: str = "cuda",
) -> dict[str, Any]:
    """Run 5A: Recurrent loop dynamics + Causal BPD vs Shuffled BPD vs rank-matched PCA (rank=16)."""
    _seed_everything(41)
    train_data = CachedSplitData(work_root / "train")
    dev_data = CachedSplitData(work_root / "dev")
    conf_data = CachedSplitData(work_root / "confirm_sealed" / "confirm")

    player = build_basil_player(
        basil_dir, arm=champion_arm, lora_r=8, lora_alpha=16.0,
        use_vgrid=(train_data.spatial_vgrid is not None),
        quantize_4bit=False, compute_dtype=torch.bfloat16,
        gradient_checkpointing=False, n_loops=4, device=device,
    )
    player.load_adapter(champion_ckpt_dir)

    print("[BPD 5A] Capturing 4-loop trajectories & per-loop gradients on train(1024), dev(512), confirm(512)...", flush=True)
    tr_idx = np.arange(min(1024, train_data.n))
    tr_traj = _collect_loop_trajectories_and_grads(player, train_data, tr_idx, device=device, compute_grads=True)
    dev_traj = _collect_loop_trajectories_and_grads(player, dev_data, np.arange(dev_data.n), device=device, compute_grads=True)
    conf_traj = _collect_loop_trajectories_and_grads(player, conf_data, np.arange(conf_data.n), device=device, compute_grads=False)

    # Identify train errors vs protected base-rule successes at final loop (r=3)
    tr_final_logits = tr_traj["logits"][-1]
    tr_wrong = np.zeros(len(tr_idx), dtype=bool)
    tr_prot = np.zeros(len(tr_idx), dtype=bool)
    for j, ti in enumerate(tr_idx):
        r = train_data.records[int(ti)]
        lm = np.asarray(r["legal_mask"], dtype=np.float32)
        pred_a = ACTION_VOCAB[int(np.argmax(np.where(lm > 0.5, tr_final_logits[j], -1e9)))]
        ok = pred_a in r["acceptable_actions"]
        tr_wrong[j] = not ok
        tr_prot[j] = ok and (r["rule_mode"] == "base")

    # Fit rank=16 subspaces strictly on TRAIN at target_loop=2 (right before final recurrent refinement loop 3!)
    target_loop = 2
    rank = 16
    h_tr = tr_traj["h"][target_loop]
    dh_tr = tr_traj["h"][target_loop + 1] - tr_traj["h"][target_loop]
    g_tr = tr_traj["grads"][target_loop]

    # Measure baseline latency
    dev_base_logits = dev_traj["logits"][-1]
    conf_base_logits = conf_traj["logits"][-1]
    base_dev = _eval_loop_intervention(player, dev_data, dev_base_logits, np.zeros((2048, rank), np.float32), np.zeros((rank + 1, rank), np.float32), alpha=0.0, device=device)
    base_conf = _eval_loop_intervention(player, conf_data, conf_base_logits, np.zeros((2048, rank), np.float32), np.zeros((rank + 1, rank), np.float32), alpha=0.0, device=device)

    methods: dict[str, Any] = {
        "baseline": {"dev": base_dev, "confirm": base_conf},
    }
    alphas_grid = (0.25, 0.5, 1.0, 2.0, 4.0)
    for kind in ("causal_bpd", "shuffled_bpd", "pca"):
        U, theta = _fit_subspace_and_repair_operator(h_tr, dh_tr, g_tr, tr_wrong, tr_prot, kind=kind, rank=rank)
        # Select best alpha strictly on DEV (maximizing delta_acc, breaking ties by lowest delta_regret & highest protected retention)
        dev_sweep = [
            _eval_loop_intervention(player, dev_data, dev_base_logits, U, theta, alpha=a, target_loop=target_loop, device=device)
            for a in alphas_grid
        ]
        best_dev = max(dev_sweep, key=lambda x: (x["delta_acc"], -x["delta_regret"], x["protected_retention_rate"]))
        # Evaluate ONCE on sealed confirm using the frozen dev-selected alpha!
        conf_res = _eval_loop_intervention(player, conf_data, conf_base_logits, U, theta, alpha=best_dev["alpha"], target_loop=target_loop, device=device)
        methods[kind] = {
            "rank": rank,
            "target_loop": target_loop,
            "dev_selected_alpha": best_dev["alpha"],
            "dev_sweep": dev_sweep,
            "dev": best_dev,
            "confirm": conf_res,
        }
        print(
            f"  [BPD {kind:12s}] dev_alpha={best_dev['alpha']} | "
            f"DEV repair={best_dev['repair_success_rate']:.3f} prot={best_dev['protected_retention_rate']:.3f} dAcc={best_dev['delta_acc']:+.4f} | "
            f"CONF repair={conf_res['repair_success_rate']:.3f} prot={conf_res['protected_retention_rate']:.3f} dAcc={conf_res['delta_acc']:+.4f}",
            flush=True,
        )

    bpd_doc = {
        "schema": "LUDO-OMNI-01/phase2a_bpd_recurrent_receipt/v1",
        "executed_utc": datetime.now(timezone.utc).isoformat(),
        "champion_arm": champion_arm,
        "champion_ckpt": champion_ckpt_dir.name,
        "n_loops": player.n_loops,
        "loop_layers": list(player.basil.model_args.loop_layers),
        "rank": rank,
        "target_loop": target_loop,
        "train_errors_for_fit": int(tr_wrong.sum()),
        "train_protected_for_fit": int(tr_prot.sum()),
        "loop_dynamics": {
            "train": {
                "per_loop_eval": tr_traj["per_loop_eval"],
                "loop_kl_r_to_r1": tr_traj["loop_kl_r_to_r1"],
                "loop_delta_norm": tr_traj["loop_delta_norm"],
                "loop_grad_energy": tr_traj["loop_grad_energy"],
            },
            "dev": {
                "per_loop_eval": dev_traj["per_loop_eval"],
                "loop_kl_r_to_r1": dev_traj["loop_kl_r_to_r1"],
                "loop_delta_norm": dev_traj["loop_delta_norm"],
                "loop_grad_energy": dev_traj["loop_grad_energy"],
            },
            "confirm": {
                "per_loop_eval": conf_traj["per_loop_eval"],
                "loop_kl_r_to_r1": conf_traj["loop_kl_r_to_r1"],
                "loop_delta_norm": conf_traj["loop_delta_norm"],
            },
        },
        "interventions": methods,
    }
    del player
    gc.collect()
    torch.cuda.empty_cache()
    return bpd_doc


def run_theta_study(
    basil_dir: Path,
    theta_ckpt_dir: Path,
    theta_src_dir: Path,
    work_root: Path,
    champion_ckpt_dir: Path,
    champion_arm: str,
    device: str = "cuda",
) -> dict[str, Any]:
    """Run 5B: Anchored `weightspacelabs/theta-200M` weight-space adaptation vs rank-matched PCA & dense LoRA!

    Targets Basil-1B's recurrent block 4 attention output matrix (`backbone.layers.4.attn_out`, 2048x2048).
    Measures:
      1. Exact Theta-200M encode/decode anchor fidelity on real Basil-1B weights (`backbone.layers.4.attn_out`).
      2. Tangent-energy coverage of real task gradients & LoRA delta inside Theta's `description` conditioning tangent space.
      3. Matched-budget (64 steps) downstream adaptation on `backbone.layers.4.attn_out` comparing:
         - Anchored Theta-200M conditioned delta (train-fitted 512-d semantic bridge from WeMM-0.9B -> Theta decoder)
         - Rank-matched PCA subspace delta (rank-8 SVD of train gradient / base weight)
         - Dense rank-8 LoRA delta
    """
    _seed_everything(29)
    if str(theta_src_dir) not in sys.path:
        sys.path.insert(0, str(theta_src_dir))

    from safetensors.torch import load_file
    from theta.configuration import ThetaConfig
    from theta.modeling import ThetaModel
    from theta.tokenizer import ThetaTokenizer
    from theta.windowing import Window, make_windows, to_state_dict
    from theta.prompt import attach_signals

    print(f"[Theta 5B] Loading local anchored Theta-200M from {theta_ckpt_dir}...", flush=True)
    th_cfg_dict = json.loads((theta_ckpt_dir / "model" / "config.json").read_text(encoding="utf-8"))
    th_cfg = ThetaConfig(**th_cfg_dict)
    theta_model = ThetaModel(th_cfg)
    th_sd = load_file(str(theta_ckpt_dir / "model" / "model.safetensors"), device="cpu")
    th_missing, th_unexpected = theta_model.load_state_dict(th_sd, strict=True)
    assert not th_missing and not th_unexpected, f"Theta state_dict mismatch: {th_missing[:5]} / {th_unexpected[:5]}"
    theta_model = theta_model.to(device=device, dtype=torch.bfloat16).eval()
    for p in theta_model.parameters():
        p.requires_grad_(False)
    tok_th = ThetaTokenizer()

    # Load frozen base Basil-1B + champion prefix/head (resetting ONLY layer 4 attn_out LoRA to zero so all 3 methods adapt the exact same target layer!)
    train_data = CachedSplitData(work_root / "train")
    dev_data = CachedSplitData(work_root / "dev")
    conf_data = CachedSplitData(work_root / "confirm_sealed" / "confirm")

    player = build_basil_player(
        basil_dir, arm=champion_arm, lora_r=8, lora_alpha=16.0,
        use_vgrid=(train_data.spatial_vgrid is not None),
        quantize_4bit=False, compute_dtype=torch.bfloat16,
        gradient_checkpointing=False, n_loops=4, device=device,
    )
    player.load_adapter(champion_ckpt_dir)

    target_mod = player.basil.backbone.layers["4"].attn_out
    W0 = target_mod.base.weight.detach().float().cpu()  # (2048, 2048)
    # Capture champion's trained LoRA delta on this exact matrix as reference target
    dW_champ = (target_mod.lora_B.detach().float() @ target_mod.lora_A.detach().float() * target_mod.scaling).cpu()

    # Zero out ONLY layer 4 attn_out LoRA to create the clean matched adaptation starting point!
    with torch.no_grad():
        target_mod.lora_B.zero_()

    # Compute true task gradient G = -dL/dW on 256 train transitions at this starting point
    G_accum = torch.zeros_like(W0)
    player.eval()
    # Temporarily compute exact gradient w.r.t. an additive delta on layer 4 attn_out
    delta_param = nn.Parameter(torch.zeros((2048, 2048), device=device, dtype=torch.float32))
    orig_fwd = target_mod.forward

    def _patched_fwd(x: torch.Tensor) -> torch.Tensor:
        return orig_fwd(x) + F.linear(x.float(), delta_param).to(x.dtype)

    target_mod.forward = _patched_fwd
    n_grad_batches = 8
    for bi in range(n_grad_batches):
        idx = np.arange(bi * 32, (bi + 1) * 32)
        b = train_data.get_batch(idx, device=device)
        tok, valid = player.encode_texts(b["texts"], device=device)
        delta_param.grad = None
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg = player(tok, valid, spatial_pix=b["spatial_pix"], spatial_vgrid=b["spatial_vgrid"], wemm_img=b["wemm_img"], wemm_txt=b["wemm_txt"], noise_seed=1337)
            loss = compute_policy_loss(lg, b["legal_mask"], b["best_idx"], b["q_matrix"])
        loss.backward()
        G_accum += (-delta_param.grad.detach().float().cpu()) / n_grad_batches
    target_mod.forward = orig_fwd

    # Anchor the 2048x2048 matrix in its exact 8 Theta windows (16x16 tiles -> 2048 tokens/window)
    sd_w0 = {"attn_out.weight": W0}
    lape_zero = {"attn_out.weight": torch.zeros(512, dtype=torch.float32)}
    windows = make_windows(sd_w0, tok_th, window_size=2048)
    signals_zero = {"description": torch.zeros(512, dtype=torch.float32), "lape": lape_zero}
    attach_signals(windows, signals_zero, sd_w0, tok_th, {"description": 512, "lape": 512})
    win_len = int(windows[0].pos.shape[0])

    t_enc0 = time.perf_counter()
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        z0_list = theta_model.encode(
            [w.tokens for w in windows],
            [w.pos for w in windows],
            signals=[w.signals for w in windows],
            batch_size=4,
        )
        z0_stack = torch.stack(z0_list)  # (8, 2048, latent_dim)
        pos_stack = torch.stack([w.pos for w in windows])
        sig_stack = {name: torch.stack([w.signals[name] for w in windows]).to(torch.bfloat16) for name in windows[0].signals}
        dec0 = theta_model.decode(z0_stack, pos_stack, signals=sig_stack, batch_size=4)
    theta_anchor_s = time.perf_counter() - t_enc0
    W_hat0 = to_state_dict([Window(tokens=v, mask=w.mask, pos=w.pos) for v, w in zip(dec0, windows)], sd_w0, tok_th)["attn_out.weight"].float()
    recon_rel_l2 = float(torch.norm(W_hat0 - W0) / (torch.norm(W0) + 1e-8))
    recon_cos = float(F.cosine_similarity(W_hat0.reshape(1, -1), W0.reshape(1, -1)).item())
    print(f"  [Theta Anchor] windows={len(windows)} wall={theta_anchor_s:.2f}s recon_rel_l2={recon_rel_l2:.4f} recon_cos={recon_cos:.4f}", flush=True)

    # Probe Theta's conditioning tangent space across K=16 orthogonal unit directions in 512-d `description` space!
    # (Using 16 orthogonal directions spanning the train WeMM-0.9B semantic subspace!)
    tr_wemm_mix = 0.5 * (np.asarray(train_data.wemm_img[:1024], dtype=np.float32) + np.asarray(train_data.wemm_txt[:1024], dtype=np.float32))
    _, _, vt_sem = np.linalg.svd(tr_wemm_mix - tr_wemm_mix.mean(axis=0, keepdims=True), full_matrices=False)
    K_tan = 16
    U_sem = torch.from_numpy(vt_sem[:K_tan].astype(np.float32))  # (16, 512) orthonormal semantic basis from TRAIN WeMM!

    tangents = []
    eps = 1.0
    for k in range(K_tan):
        d_vec = U_sem[k] / (torch.norm(U_sem[k]) + 1e-8) * eps
        sigs_k = dict(sig_stack)
        sigs_k["description"] = d_vec.view(1, 1, -1).expand(len(windows), win_len, -1).contiguous().to(torch.bfloat16)
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            dec_k = theta_model.decode(z0_stack, pos_stack, signals=sigs_k, batch_size=4)
        W_k = to_state_dict([Window(tokens=v, mask=w.mask, pos=w.pos) for v, w in zip(dec_k, windows)], sd_w0, tok_th)["attn_out.weight"].float()
        tangents.append((W_k - W_hat0).reshape(-1))
    T_mat = torch.stack(tangents, dim=1)  # (4194304, 16)
    tan_norms = torch.norm(T_mat, dim=0)
    mean_tan_norm = float(tan_norms.mean().item())

    # Orthonormalize non-zero tangent basis via QR and compute exact tangent-energy coverage of G_accum and dW_champ!
    if float(tan_norms.max().item()) > 1e-8:
        Q_tan, _ = torch.linalg.qr(T_mat, mode="reduced")
        g_flat = G_accum.reshape(-1)
        dw_flat = dW_champ.reshape(-1)
        g_proj = Q_tan @ (Q_tan.T @ g_flat)
        dw_proj = Q_tan @ (Q_tan.T @ dw_flat)
        tangent_energy_grad = float((torch.norm(g_proj) ** 2 / (torch.norm(g_flat) ** 2 + 1e-12)).item())
        tangent_energy_lora = float((torch.norm(dw_proj) ** 2 / (torch.norm(dw_flat) ** 2 + 1e-12)).item())
        # Optimal linear combination of the 16 semantic-conditioned Theta tangents fitted strictly on TRAIN gradient G_accum!
        c_opt = torch.linalg.lstsq(T_mat, g_flat.unsqueeze(1)).solution.squeeze(1)  # (16,)
        d_bridge = (c_opt @ U_sem).float()
        d_bridge_norm = float(torch.norm(d_bridge).item())
        if d_bridge_norm > 1e-8:
            d_bridge = d_bridge / d_bridge_norm * eps
        sigs_br = dict(sig_stack)
        sigs_br["description"] = d_bridge.view(1, 1, -1).expand(len(windows), win_len, -1).contiguous().to(torch.bfloat16)
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            dec_br = theta_model.decode(z0_stack, pos_stack, signals=sigs_br, batch_size=4)
        dW_theta_raw = (to_state_dict([Window(tokens=v, mask=w.mask, pos=w.pos) for v, w in zip(dec_br, windows)], sd_w0, tok_th)["attn_out.weight"].float() - W_hat0)
        theta_grad_cos = float(F.cosine_similarity(dW_theta_raw.reshape(1, -1), g_flat.unsqueeze(0)).item())
    else:
        tangent_energy_grad = 0.0
        tangent_energy_lora = 0.0
        theta_grad_cos = 0.0
        dW_theta_raw = torch.zeros_like(W0)

    print(
        f"  [Theta Tangent Check] mean_tan_norm={mean_tan_norm:.5f} | "
        f"tangent_energy(G)={tangent_energy_grad:.6f} | tangent_energy(LoRA)={tangent_energy_lora:.6f} | "
        f"grad_delivery_cos={theta_grad_cos:+.5f}",
        flush=True,
    )

    # Now run MATCHED-BUDGET (64 optimizer updates, target layer = backbone.layers.4.attn_out ONLY!) comparison:
    #   (0) Zero-delta baseline (layer 4 attn_out LoRA zeroed)
    #   (1) Anchored Theta-200M tangent-conditioned adapter (optimizing 16 semantic-conditioned Theta basis weights!)
    #   (2) Rank-matched PCA subspace adapter (optimizing rank-8 SVD basis of W0 -> 8x8 = 64 or U_8 B_8 = 8*2048 params!)
    #   (3) Dense rank-8 LoRA (standard B @ A on layer 4 attn_out, 64 steps!)
    def _eval_with_delta(dW_cpu: torch.Tensor) -> dict[str, Any]:
        dW_gpu = dW_cpu.to(device=device, dtype=torch.bfloat16)
        orig_f = target_mod.forward
        target_mod.forward = lambda x: orig_f(x) + F.linear(x.to(dW_gpu.dtype), dW_gpu).to(x.dtype)
        try:
            dev_l = []
            for s in range(0, dev_data.n, 32):
                b = dev_data.get_batch(np.arange(s, min(dev_data.n, s + 32)), device=device)
                tok, val = player.encode_texts(b["texts"], device=device)
                with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    dev_l.append(player(tok, val, spatial_pix=b["spatial_pix"], spatial_vgrid=b["spatial_vgrid"], wemm_img=b["wemm_img"], wemm_txt=b["wemm_txt"], noise_seed=1337).float().cpu().numpy())
            conf_l = []
            for s in range(0, conf_data.n, 32):
                b = conf_data.get_batch(np.arange(s, min(conf_data.n, s + 32)), device=device)
                tok, val = player.encode_texts(b["texts"], device=device)
                with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    conf_l.append(player(tok, val, spatial_pix=b["spatial_pix"], spatial_vgrid=b["spatial_vgrid"], wemm_img=b["wemm_img"], wemm_txt=b["wemm_txt"], noise_seed=1337).float().cpu().numpy())
        finally:
            target_mod.forward = orig_f
        return {
            "dev": evaluate_transition_predictions(dev_data.records, np.concatenate(dev_l, axis=0))["overall"],
            "confirm": evaluate_transition_predictions(conf_data.records, np.concatenate(conf_l, axis=0))["overall"],
        }

    # Unload Theta before training steps to keep VRAM super clean
    del theta_model
    gc.collect()
    torch.cuda.empty_cache()

    base_zero_eval = _eval_with_delta(torch.zeros_like(W0))

    # 1. Anchored Theta-200M tangent-conditioned adaptation (64 steps over the 16 anchored Theta tangent basis matrices!)
    T_gpu = T_mat.T.reshape(K_tan, 2048, 2048).to(device=device, dtype=torch.float32)  # (16, 2048, 2048)
    T_gpu = T_gpu / (torch.norm(T_gpu.reshape(K_tan, -1), dim=1, keepdim=True).unsqueeze(-1) + 1e-8)
    theta_coeffs = nn.Parameter(torch.zeros(K_tan, device=device, dtype=torch.float32))
    opt_th = torch.optim.AdamW([theta_coeffs], lr=5e-2)
    rng_s = np.random.default_rng(20261211)
    for step in range(64):
        idx = rng_s.choice(train_data.n, size=16, replace=False)
        b = train_data.get_batch(idx, device=device)
        tok, val = player.encode_texts(b["texts"], device=device)
        opt_th.zero_grad(set_to_none=True)
        dW_t = torch.einsum("k,kij->ij", theta_coeffs, T_gpu)
        target_mod.forward = lambda x: orig_fwd(x) + F.linear(x.float(), dW_t).to(x.dtype)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg = player(tok, val, spatial_pix=b["spatial_pix"], spatial_vgrid=b["spatial_vgrid"], wemm_img=b["wemm_img"], wemm_txt=b["wemm_txt"], noise_seed=1337)
            loss = compute_policy_loss(lg, b["legal_mask"], b["best_idx"], b["q_matrix"])
        loss.backward()
        opt_th.step()
    target_mod.forward = orig_fwd
    dW_theta_fit = torch.einsum("k,kij->ij", theta_coeffs.detach(), T_gpu).cpu()
    theta_fit_cos = float(F.cosine_similarity(dW_theta_fit.reshape(1, -1), G_accum.reshape(1, -1)).item())
    theta_eval = _eval_with_delta(dW_theta_fit)
    del T_gpu
    torch.cuda.empty_cache()

    # 2. Rank-matched PCA weight subspace adaptation (top-8 left/right singular subspace of base W0, 64 steps!)
    U_w, _, Vt_w = torch.linalg.svd(W0, full_matrices=False)
    U8 = U_w[:, :8].to(device=device, dtype=torch.float32)   # (2048, 8)
    V8 = Vt_w[:8, :].to(device=device, dtype=torch.float32)  # (8, 2048)
    # Match rank-8 freedom along the base PCA basis: dW = U8 @ A_pca + B_pca @ V8
    A_pca = nn.Parameter(torch.zeros((8, 2048), device=device, dtype=torch.float32))
    B_pca = nn.Parameter(torch.zeros((2048, 8), device=device, dtype=torch.float32))
    opt_pca = torch.optim.AdamW([A_pca, B_pca], lr=1e-3)
    rng_s = np.random.default_rng(20261211)
    for step in range(64):
        idx = rng_s.choice(train_data.n, size=16, replace=False)
        b = train_data.get_batch(idx, device=device)
        tok, val = player.encode_texts(b["texts"], device=device)
        opt_pca.zero_grad(set_to_none=True)
        dW_p = U8 @ A_pca + B_pca @ V8
        target_mod.forward = lambda x: orig_fwd(x) + F.linear(x.float(), dW_p).to(x.dtype)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg = player(tok, val, spatial_pix=b["spatial_pix"], spatial_vgrid=b["spatial_vgrid"], wemm_img=b["wemm_img"], wemm_txt=b["wemm_txt"], noise_seed=1337)
            loss = compute_policy_loss(lg, b["legal_mask"], b["best_idx"], b["q_matrix"])
        loss.backward()
        opt_pca.step()
    target_mod.forward = orig_fwd
    dW_pca_fit = (U8 @ A_pca.detach() + B_pca.detach() @ V8).cpu()
    pca_fit_cos = float(F.cosine_similarity(dW_pca_fit.reshape(1, -1), G_accum.reshape(1, -1)).item())
    pca_eval = _eval_with_delta(dW_pca_fit)

    # 3. Dense rank-8 LoRA on the exact same target layer (64 steps!)
    lA = nn.Parameter(torch.empty((8, 2048), device=device, dtype=torch.float32))
    nn.init.kaiming_uniform_(lA, a=math.sqrt(5))
    lB = nn.Parameter(torch.zeros((2048, 8), device=device, dtype=torch.float32))
    opt_lo = torch.optim.AdamW([lA, lB], lr=1e-3)
    rng_s = np.random.default_rng(20261211)
    for step in range(64):
        idx = rng_s.choice(train_data.n, size=16, replace=False)
        b = train_data.get_batch(idx, device=device)
        tok, val = player.encode_texts(b["texts"], device=device)
        opt_lo.zero_grad(set_to_none=True)
        dW_l = (lB @ lA) * 2.0
        target_mod.forward = lambda x: orig_fwd(x) + F.linear(x.float(), dW_l).to(x.dtype)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            lg = player(tok, val, spatial_pix=b["spatial_pix"], spatial_vgrid=b["spatial_vgrid"], wemm_img=b["wemm_img"], wemm_txt=b["wemm_txt"], noise_seed=1337)
            loss = compute_policy_loss(lg, b["legal_mask"], b["best_idx"], b["q_matrix"])
        loss.backward()
        opt_lo.step()
    target_mod.forward = orig_fwd
    dW_lora_fit = ((lB.detach() @ lA.detach()) * 2.0).cpu()
    lora_fit_cos = float(F.cosine_similarity(dW_lora_fit.reshape(1, -1), G_accum.reshape(1, -1)).item())
    lora_eval = _eval_with_delta(dW_lora_fit)

    print(
        f"  [Theta 5B Matched 64-Step] zero_conf={base_zero_eval['confirm']['legal_action_acc']:.4f} | "
        f"Theta_conf={theta_eval['confirm']['legal_action_acc']:.4f} (cos={theta_fit_cos:+.4f}) | "
        f"PCA_conf={pca_eval['confirm']['legal_action_acc']:.4f} (cos={pca_fit_cos:+.4f}) | "
        f"DenseLoRA_conf={lora_eval['confirm']['legal_action_acc']:.4f} (cos={lora_fit_cos:+.4f})",
        flush=True,
    )

    del player
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "schema": "LUDO-OMNI-01/phase2b_theta200m_receipt/v1",
        "executed_utc": datetime.now(timezone.utc).isoformat(),
        "theta_model_id": "weightspacelabs/theta-200M",
        "theta_revision": "1ca50ef01360affdefa2f704371f9d51ba7291d8",
        "target_layer": "backbone.layers.4.attn_out.weight",
        "target_shape": [2048, 2048],
        "anchor_windows": len(windows),
        "anchor_wall_s": round(theta_anchor_s, 2),
        "anchor_recon_rel_l2": round(recon_rel_l2, 4),
        "anchor_recon_cosine": round(recon_cos, 4),
        "tangent_probe_k": K_tan,
        "tangent_mean_norm": round(mean_tan_norm, 6),
        "tangent_energy_capture_task_grad": round(tangent_energy_grad, 6),
        "tangent_energy_capture_lora_delta": round(tangent_energy_lora, 6),
        "zero_shot_bridge_grad_cosine": round(theta_grad_cos, 5),
        "tangent_delivery_passed": bool(tangent_energy_grad >= 0.01 and abs(theta_grad_cos) >= 0.05),
        "matched_64step_comparison": {
            "zero_delta_start": base_zero_eval,
            "anchored_theta_200m": {**theta_eval, "trainable_params": K_tan, "grad_alignment_cos": round(theta_fit_cos, 5)},
            "rank8_pca_subspace": {**pca_eval, "trainable_params": 8 * 2048 * 2, "grad_alignment_cos": round(pca_fit_cos, 5)},
            "rank8_dense_lora": {**lora_eval, "trainable_params": 8 * 2048 * 2, "grad_alignment_cos": round(lora_fit_cos, 5)},
        },
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--basil-dir", type=Path, required=True)
    ap.add_argument("--theta-ckpt-dir", type=Path, required=True)
    ap.add_argument("--theta-src-dir", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--receipts-dir", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    dev_sum = json.loads((args.receipts_dir / "phase1b_dev_summary.json").read_text(encoding="utf-8"))
    champ_arm = dev_sum["dev_selected_best_arm"]
    champ_dir = args.work_dir / "checkpoints" / dev_sum["dev_selected_best_checkpoint"]

    bpd_path = args.receipts_dir / "phase2a_bpd_recurrent.json"
    if not bpd_path.exists():
        bpd_doc = run_bpd_study(args.basil_dir, args.work_dir, args.receipts_dir, champ_dir, champ_arm, device=args.device)
        bpd_path.write_text(json.dumps(bpd_doc, indent=2) + "\n", encoding="utf-8")
    else:
        print("[Phase 2A BPD Resume HIT]", flush=True)

    theta_path = args.receipts_dir / "phase2b_theta200m.json"
    if not theta_path.exists():
        theta_doc = run_theta_study(
            args.basil_dir, args.theta_ckpt_dir, args.theta_src_dir,
            args.work_dir, champ_dir, champ_arm, device=args.device,
        )
        theta_path.write_text(json.dumps(theta_doc, indent=2) + "\n", encoding="utf-8")
    else:
        print("[Phase 2B Theta Resume HIT]", flush=True)
    print("[Phase 2 BPD + Theta COMPLETE]", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
