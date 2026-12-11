"""Phase C: Recurrent BPD Skill Geometry (Ranks 1, 2, 4, 8, 16, 32), Skill-Conditioned Subspaces,
Causal Ablation / Patching / Bounded Steering, Recurrent Update Module, and EvalMath Preflight.

Follows BPD/AGENTS.md and EvalMath/AGENTS.md strictly:
  - Captures h_r, Delta h_r = h_{r+1} - h_r, and z_r = U^T h_r on the exact FP32 white-box reference.
  - Trains all subspaces, probes, and update modules STRICTLY on training roots (`root_id` disjoint!).
  - Evaluates ranks 1, 2, 4, 8, 16, 32 across:
      (1) Weight-tied BPD SVD decomposition, (2) Activation SVD/PCA, (3) Matched-rank random U_rand
      (both raw and physical-dose norm-matched!), (4) Skill-conditioned subspaces U_k,
      (5) Shuffled labels & shuffled donors, (6) Equal-compute extra recurrence.
  - Tracks repairs and clean-case corruptions separately.
  - Compares h_{r+1} = C(h_r, x) + U_k f_k(U_k^T h_r, e_r) vs an equally parameterized ordinary adapter.
  - Executes EvalMath's actual `preflight.py --report` on independent dev-root paired effects!
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from benchmarks.qandil_gym_03.bpd.qg05_bpd_causal import _holm_adjust, _paired_root_bootstrap
from benchmarks.qandil_gym_03.routing.agonist_instrumented import InstrumentedLoopedAgonist
from benchmarks.qandil_gym_04.microskills.zoo import ALL_OPS, SKILL_FEAT_DIM, SKILL_NAMES

RANKS: tuple[int, ...] = (1, 2, 4, 8, 16, 32)


def _orthonormal_basis(M: np.ndarray, rank: int) -> torch.Tensor:
    q, _ = np.linalg.qr(M.astype(np.float64), mode="reduced")
    k = min(rank, q.shape[1])
    return torch.from_numpy(q[:, :k].astype(np.float32))


def _fit_ridge_dir(H: np.ndarray, y: np.ndarray, lam: float = 2.0) -> np.ndarray:
    n = H.shape[0]
    mu = H.mean(axis=0, keepdims=True)
    Hc = H - mu
    yc = y - float(y.mean())
    K = Hc @ Hc.T + lam * np.eye(n, dtype=np.float64)
    a = np.linalg.solve(K, yc.astype(np.float64))
    w = (Hc.T @ a).astype(np.float32)
    return w / max(1e-8, float(np.linalg.norm(w)))


def _bpd_weight_subspace(model: InstrumentedLoopedAgonist, rank: int) -> torch.Tensor:
    """Existing BPD weight-space SVD left singular vectors of the tied down-projection (W = V U)."""
    w = model.down_blocks[0].weight.detach().double().cpu()  # [d_model, d_ff]
    u_svd, _, _ = torch.linalg.svd(w, full_matrices=False)
    return u_svd[:, :rank].float()


def _pca_activation_subspace(H_tr: np.ndarray, rank: int) -> torch.Tensor:
    Hc = (H_tr - H_tr.mean(axis=0, keepdims=True)).astype(np.float64)
    _, _, vh = np.linalg.svd(Hc, full_matrices=False)
    return torch.from_numpy(vh[:rank].T.astype(np.float32))


def _random_subspace(d_model: int, rank: int, seed: int) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    return _orthonormal_basis(rng.standard_normal((d_model, rank)), rank)


def _skill_conditioned_subspace(H_tr: np.ndarray, Y_tr: np.ndarray, S_tr: np.ndarray, skill_idx: int, rank: int) -> torch.Tensor:
    """Supervised + contrastive repair subspace U_k built strictly from TRAIN roots for skill k."""
    mask = S_tr == skill_idx
    Hk = H_tr[mask] if np.sum(mask) >= 6 else H_tr
    Yk = Y_tr[mask] if np.sum(mask) >= 6 else Y_tr
    n_ops = len(ALL_OPS)
    apply_y = Yk[:, n_ops]

    dirs: list[np.ndarray] = []
    # Primary repair-vs-clean direction for skill k
    dirs.append(_fit_ridge_dir(Hk, apply_y, lam=2.0))
    # Active operator directions for skill k
    for j in range(n_ops):
        if Yk[:, j].std() > 1e-4:
            dirs.append(_fit_ridge_dir(Hk, Yk[:, j], lam=2.0))
    # Top SVD directions of (needs_repair - clean) residual cloud
    pos = apply_y > 0.5
    neg = ~pos
    if np.any(pos) and np.any(neg):
        diff = Hk[pos].mean(axis=0) - Hk[neg].mean(axis=0)
        dirs.insert(0, diff / max(1e-8, float(np.linalg.norm(diff))))
    Hc = (Hk - Hk.mean(axis=0, keepdims=True)).astype(np.float64)
    _, _, vh = np.linalg.svd(Hc, full_matrices=False)
    for idx in range(min(rank, vh.shape[0])):
        dirs.append(vh[idx].astype(np.float32))
    return _orthonormal_basis(np.stack(dirs, axis=1), rank)


def _subspace_overlap(U1: torch.Tensor, U2: torch.Tensor) -> float:
    """Mean squared principal-angle cosine tr(U1^T U2 U2^T U1) / rank in [0, 1]."""
    k = min(U1.shape[1], U2.shape[1])
    M = (U1[:, :k].T @ U2[:, :k]).float()
    return round(float((M * M).sum().item() / max(1, k)), 4)


# ---------------------------------------------------------------------------
# Recurrent Update Module: h_{r+1} = C(h_r, x) + U_k f_k(U_k^T h_r, e_r)
# vs Equally Parameterized Ordinary Adapter: h_{r+1} = C(h_r, x) + g_ord(h_r, e_r)
# ---------------------------------------------------------------------------

class RecurrentSkillUpdateModule(nn.Module):
    """BPD-structured skill-conditioned recurrent update:
        h_{r+1} = LayerNorm(C(h_r, x) + U_k f_k(U_k^T h_r, e_r))
    where U_k [d_model, rank] is the frozen/orthonormal skill subspace and f_k operates strictly
    inside the low-rank subspace z_r = U_k^T h_r concatenated with verifier feedback e_r!
    """

    def __init__(self, d_model: int, e_dim: int, rank: int, n_skills: int, out_dim: int, skill_Us: list[torch.Tensor]):
        super().__init__()
        self.d_model = d_model
        self.rank = rank
        self.n_skills = n_skills
        # Register orthonormal U_k buffers [n_skills, d_model, rank] (non-trainable geometric projection!)
        U_stack = torch.stack([u[:, :rank] for u in skill_Us], dim=0)
        self.register_buffer("U_bank", U_stack)
        # Compact per-skill update networks f_k: (rank + e_dim) -> hidden -> rank
        hid = 24
        self.f_skills = nn.ModuleList([
            nn.Sequential(
                nn.Linear(rank + e_dim, hid),
                nn.SiLU(),
                nn.Linear(hid, rank),
            )
            for _ in range(n_skills)
        ])
        self.readout = nn.Linear(d_model, out_dim)

    def forward(self, base_model: InstrumentedLoopedAgonist, x_ctrl: torch.Tensor, e_fb: torch.Tensor, skill_idx: torch.Tensor, *, loops: int = 4) -> tuple[torch.Tensor, list[torch.Tensor]]:
        with torch.no_grad():
            h0 = base_model.in_proj(x_ctrl)
        h = h0
        z_trace = []
        up, dn = base_model.up_blocks[0], base_model.down_blocks[0]
        for _ in range(loops):
            with torch.no_grad():
                c_next = F.layer_norm(h + dn(F.silu(up(h))) + 0.1 * h0, (self.d_model,))
            # Apply skill-conditioned subspace update U_k f_k(U_k^T h, e_r)
            delta = torch.zeros_like(c_next)
            z_step = torch.zeros((h.shape[0], self.rank), dtype=h.dtype)
            for k in range(self.n_skills):
                m = skill_idx == k
                if not torch.any(m):
                    continue
                Uk = self.U_bank[k]  # [D, r]
                zk = h[m] @ Uk       # [Bk, r]
                z_step[m] = zk
                fk_out = self.f_skills[k](torch.cat([zk, e_fb[m]], dim=-1))  # [Bk, r]
                delta[m] = fk_out @ Uk.T  # [Bk, D]
            z_trace.append(z_step)
            h = F.layer_norm(c_next + 0.35 * delta, (self.d_model,))
        return self.readout(h), z_trace


class EqualParamOrdinaryAdapter(nn.Module):
    """Equally parameterized ordinary bottleneck adapter h_{r+1} = C(h_r, x) + g_ord(h_r, e_r)
    WITHOUT skill-conditioned U_k subspace structure (matched total trainable parameter count!)."""

    def __init__(self, d_model: int, e_dim: int, out_dim: int, target_adapter_params: int):
        super().__init__()
        self.d_model = d_model
        # Match bottleneck hidden b so (d_model + e_dim)*b + b + b*d_model + d_model ~= target_adapter_params
        denom = max(1, 2 * d_model + e_dim + 1)
        b = max(4, int(round((target_adapter_params - d_model) / denom)))
        self.down = nn.Linear(d_model + e_dim, b)
        self.up = nn.Linear(b, d_model)
        self.readout = nn.Linear(d_model, out_dim)

    def forward(self, base_model: InstrumentedLoopedAgonist, x_ctrl: torch.Tensor, e_fb: torch.Tensor, *, loops: int = 4) -> torch.Tensor:
        with torch.no_grad():
            h0 = base_model.in_proj(x_ctrl)
        h = h0
        up, dn = base_model.up_blocks[0], base_model.down_blocks[0]
        for _ in range(loops):
            with torch.no_grad():
                c_next = F.layer_norm(h + dn(F.silu(up(h))) + 0.1 * h0, (self.d_model,))
            delta = self.up(F.silu(self.down(torch.cat([h, e_fb], dim=-1))))
            h = F.layer_norm(c_next + 0.35 * delta, (self.d_model,))
        return self.readout(h)


def run_evalmath_preflight(
    dev_root_effects: list[float],
    dev_sham_effects: list[float],
    *,
    out_json: Path,
    delta_mech: float = 0.05,
    n_comparisons: int = 6,
) -> dict[str, Any]:
    """Run EvalMath's ACTUAL `preflight.py --report` on independent development-root effects & shams!"""
    em_script = Path(os.environ.get(
        "QANDIL_EVALMATH_PREFLIGHT",
        "EvalMath/skills/evalmath-mechinterp-power/scripts/preflight.py",
    ))
    pilot_payload = {
        "experiment": "qandil_gym_04_phase_c_bpd_skill_patching",
        "independent_unit": "root_id",
        "primary_outcome": "paired_root_repair_accuracy_minus_random_control",
        "physical_dose": "rank_8_subspace_patch_alpha_0.85_norm_matched",
        "delta_mech": delta_mech,
        "measurement_resolution": 0.01,
        "planned_comparisons": n_comparisons,
        "alpha": 0.05,
        "target_power": 0.80,
        "dev_root_effects": [round(float(x), 6) for x in dev_root_effects],
        "sham_root_effects": [round(float(x), 6) for x in dev_sham_effects],
        "n_dev_roots": len(dev_root_effects),
        "n_sham_roots": len(dev_sham_effects),
    }

    if not em_script.exists():
        res = {
            "evalmath_cli_available": False,
            "pilot_payload": pilot_payload,
            "verdict": "ADD_FRESH_ROOTS" if len(dev_sham_effects) < 59 else "PILOT_DIAGNOSTIC",
        }
        out_json.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        return res

    tmp = Path(tempfile.mkdtemp(prefix="qg04_em_"))
    try:
        p_in = tmp / "pilot.json"
        p_out = tmp / "preflight_out.json"
        # Exact EvalMath/mechinterp-power-preflight/v1 schema (rational/decimal strings!)
        pilot_rows = [
            {
                "unit_id": f"dev_root_{i:02d}",
                "paired_effect": f"{max(-1.0, min(1.0, float(eff))):.6f}",
                "sham_effects": [f"{max(-1.0, min(1.0, float(dev_sham_effects[i] if i < len(dev_sham_effects) else 0.0))):.6f}"],
            }
            for i, eff in enumerate(dev_root_effects)
        ]
        em_in = {
            "schema_version": 1,
            "experiment_id": "qandil_gym_04_phase_c_bpd_skill_geometry",
            "independent_unit": "root_id",
            "alpha": "0.05",
            "scientific_min_effect": "0.02",
            "target_effect": f"{float(delta_mech):.4f}",
            "measurement_resolution": "0.01",
            "sham_quantile": "0.95",
            "sham_confidence": "0.95",
            "planned_comparisons": int(n_comparisons),
            "confirm_units_planned": 64,
            "pilot_from_development_only": True,
            "heldout_sealed": True,
            "units_independent": True,
            "pilot": pilot_rows,
        }
        p_in.write_text(json.dumps(em_in, indent=2), encoding="utf-8")
        cp = subprocess.run(
            [sys.executable, "-u", str(em_script), "--pilot", str(p_in), "--out", str(p_out), "--report"],
            capture_output=True, text=True, timeout=30,
        )
        if p_out.exists():
            em_res = json.loads(p_out.read_text(encoding="utf-8"))
        else:
            em_res = {"stdout": cp.stdout[-1500:], "stderr": cp.stderr[-800:], "returncode": cp.returncode}
        em_res["evalmath_cli_executed"] = True
        em_res["pilot_summary"] = {
            "n_dev_roots": len(dev_root_effects),
            "mean_dev_effect": round(float(np.mean(dev_root_effects)), 5) if dev_root_effects else 0.0,
            "max_abs_sham": round(float(np.max(np.abs(dev_sham_effects))), 5) if dev_sham_effects else 0.0,
            "delta_mech": delta_mech,
            "n_comparisons": n_comparisons,
        }
        out_json.write_text(json.dumps(em_res, indent=2) + "\n", encoding="utf-8")
        return em_res
    finally:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)


def run_phase_c_bpd_geometry(
    base_controller: InstrumentedLoopedAgonist,
    X_tr_ctrl: np.ndarray,
    X_tr_skill: np.ndarray,
    Y_tr: np.ndarray,
    S_tr: np.ndarray,
    R_tr: list[str],
    X_ev_ctrl: np.ndarray,
    X_ev_skill: np.ndarray,
    Y_ev: np.ndarray,
    S_ev: np.ndarray,
    R_ev: list[str],
    *,
    loops: int = 4,
    alpha: float = 0.85,
    split_label: str = "dev",
    preflight_out: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Execute complete Phase C Recurrent BPD Skill Geometry study on train -> eval roots."""
    overlap = set(R_tr) & set(R_ev)
    if overlap:
        raise RuntimeError(f"Root leakage in Phase C BPD: {sorted(overlap)[:5]}")

    base_controller.eval()
    n_ops = len(ALL_OPS)
    y_ev_apply = (Y_ev[:, n_ops] > 0.5).astype(np.int64)
    y_tr_apply = (Y_tr[:, n_ops] > 0.5).astype(np.int64)

    # Fit a clean frozen linear repair-decision readout on top of base_controller h_R (strictly on TRAIN roots!)
    with torch.no_grad():
        tr_tr = base_controller.forward_trace(torch.from_numpy(X_tr_ctrl), loops=loops)
        ev_tr = base_controller.forward_trace(torch.from_numpy(X_ev_ctrl), loops=loops)

    # Train a clean readout mapping final h_R -> [op_logits (18), apply_gate, corruption_risk] on TRAIN roots ONLY
    torch.manual_seed(2026043)
    head = nn.Linear(base_controller.d_model, Y_tr.shape[1])
    opt_h = torch.optim.AdamW(head.parameters(), lr=8e-3, weight_decay=2e-3)
    H_tr_final = tr_tr["states"][-1].detach()
    yt_full = torch.from_numpy(Y_tr)
    for _ in range(150):
        opt_h.zero_grad()
        loss = F.binary_cross_entropy_with_logits(head(H_tr_final), yt_full)
        loss.backward()
        opt_h.step()
    head.eval()

    def _score_states(H_final: torch.Tensor) -> tuple[np.ndarray, dict[str, Any]]:
        with torch.no_grad():
            probs = torch.sigmoid(head(H_final)).numpy()
        pred_apply = (probs[:, n_ops] >= 0.5).astype(np.int64)
        pred_ops = (probs[:, :n_ops] >= 0.5).astype(np.int64)
        true_ops = (Y_ev[:, :n_ops] >= 0.5).astype(np.int64)
        # Case succeeds if: clean & pred_apply==0, OR broken & pred_apply==1 & covers all required ops!
        case_ok = np.zeros(len(Y_ev), dtype=np.float32)
        for i in range(len(Y_ev)):
            if y_ev_apply[i] == 0:
                case_ok[i] = 1.0 if pred_apply[i] == 0 else 0.0
            else:
                req = true_ops[i] == 1
                case_ok[i] = 1.0 if (pred_apply[i] == 1 and np.all(pred_ops[i][req] == 1)) else 0.0
        clean_mask = y_ev_apply == 0
        brok_mask = y_ev_apply == 1
        return case_ok, {
            "overall_acc": round(float(case_ok.mean()), 4),
            "repair_success": round(float(case_ok[brok_mask].mean()), 4) if np.any(brok_mask) else 1.0,
            "clean_corruption_rate": round(float(1.0 - case_ok[clean_mask].mean()), 4) if np.any(clean_mask) else 0.0,
        }

    sham_ok, sham_metrics = _score_states(ev_tr["states"][-1])

    # 1. Record h_r, Delta h_r norms & test whether skill-specific subspaces emerge + z_r = U_k^T h_r update predicts repair!
    H_tr_mid = tr_tr["states"][2].numpy()
    H_ev_mid = ev_tr["states"][2].numpy()
    dH_tr_mid = tr_tr["deltas"][1].numpy()  # Delta h_1 = h_2 - h_1
    dH_ev_mid = ev_tr["deltas"][1].numpy()

    skill_Us_r8 = [_skill_conditioned_subspace(H_tr_mid, Y_tr, S_tr, k, rank=8) for k in range(len(SKILL_NAMES))]
    pairwise_overlap = {
        f"{SKILL_NAMES[i]}__vs__{SKILL_NAMES[j]}": _subspace_overlap(skill_Us_r8[i], skill_Us_r8[j])
        for i in range(len(SKILL_NAMES))
        for j in range(i + 1, len(SKILL_NAMES))
    }

    # Test whether z_r = U_k^T h_r and Delta z_r = U_k^T Delta h_r predict repair success cleanly!
    z_tr_feats = np.stack([
        np.concatenate([H_tr_mid[i] @ skill_Us_r8[S_tr[i]].numpy(), dH_tr_mid[i] @ skill_Us_r8[S_tr[i]].numpy()])
        for i in range(len(H_tr_mid))
    ])
    z_ev_feats = np.stack([
        np.concatenate([H_ev_mid[i] @ skill_Us_r8[S_ev[i]].numpy(), dH_ev_mid[i] @ skill_Us_r8[S_ev[i]].numpy()])
        for i in range(len(H_ev_mid))
    ])
    w_z = _fit_ridge_dir(z_tr_feats, y_tr_apply.astype(np.float32), lam=1.0)
    z_scores = z_ev_feats @ w_z
    pos_z = z_scores[y_ev_apply == 1]
    neg_z = z_scores[y_ev_apply == 0]
    z_auroc = float(np.mean(pos_z[:, None] > neg_z[None, :]) + 0.5 * np.mean(pos_z[:, None] == neg_z[None, :])) if (len(pos_z) and len(neg_z)) else float("nan")

    # 2. Equal-compute extra recurrence controls (R+2, R+4)
    extra_loops_ctrl = {}
    with torch.no_grad():
        for exR in (loops + 2, loops + 4):
            ex_t = base_controller.forward_trace(torch.from_numpy(X_ev_ctrl), loops=exR)
            ex_ok, ex_m = _score_states(ex_t["states"][-1])
            extra_loops_ctrl[f"extra_loops_{exR}"] = {
                **ex_m,
                "delta_vs_sham": round(float((ex_ok - sham_ok).mean()), 4),
                "repaired_errors": int(np.sum((sham_ok == 0) & (ex_ok == 1))),
                "corrupted_clean": int(np.sum((sham_ok == 1) & (ex_ok == 0))),
            }

    # Build public-only compatible TRAIN donors h*_2 keyed by (skill_idx, has_verifier_failure_bit)
    # Zero eval ground-truth peeking!
    donor_bank: dict[tuple[int, int], torch.Tensor] = {}
    tr_h2_t = tr_tr["states"][2]
    for k in range(len(SKILL_NAMES)):
        for fail_bit in (0, 1):
            idxs = [i for i in range(len(S_tr)) if S_tr[i] == k and int(y_tr_apply[i]) == fail_bit]
            if idxs:
                donor_bank[(k, fail_bit)] = tr_h2_t[idxs].mean(dim=0)
    default_donor = tr_h2_t.mean(dim=0)
    # Observable fail indicator in X_ev_skill[:, 9] (1.0 iff verifier_failures == [])
    ev_donors = torch.stack([
        donor_bank.get((int(S_ev[i]), 0 if X_ev_skill[i, 9] > 0.5 else 1), default_donor)
        for i in range(len(S_ev))
    ], dim=0)
    rng_shuf = np.random.default_rng(2026045)
    ev_donors_shuf = tr_h2_t[rng_shuf.integers(0, len(tr_h2_t), size=len(S_ev))]

    # 3. Rank Sweep (ranks 1, 2, 4, 8, 16, 32) across ALL 5 subspace families + ablation & bounded steering!
    rank_sweep: dict[str, Any] = {}
    raw_pvals: dict[str, float] = {}
    ev_h2_t = ev_tr["states"][2]

    for rank in RANKS:
        U_bpd = _bpd_weight_subspace(base_controller, rank)
        U_pca = _pca_activation_subspace(H_tr_mid, rank)
        U_rand = _random_subspace(base_controller.d_model, rank, seed=202604 + rank)
        U_skills_r = [_skill_conditioned_subspace(H_tr_mid, Y_tr, S_tr, k, rank=rank) for k in range(len(SKILL_NAMES))]
        # Pooled skill subspace (top-rank across all skills)
        U_pool_sk = _orthonormal_basis(np.concatenate([u.numpy() for u in U_skills_r], axis=1), rank)
        # Shuffled-label subspace control
        perm_y = Y_tr[rng_shuf.permutation(len(Y_tr))]
        U_shuf_lbl = _skill_conditioned_subspace(H_tr_mid, perm_y, S_tr, 0, rank=rank)

        def _eval_patch(U_mat: torch.Tensor | list[torch.Tensor], d_h: torch.Tensor, a_val: float, *, target_norm: float | None = None, is_steering: bool = False) -> tuple[np.ndarray, dict[str, Any]]:
            # Apply intervention at recurrent step r=2
            with torch.no_grad():
                h0 = base_controller.in_proj(torch.from_numpy(X_ev_ctrl))
                h = h0
                up, dn = base_controller.up_blocks[0], base_controller.down_blocks[0]
                disp_l2 = torch.zeros(len(X_ev_ctrl))
                for step_i in range(loops):
                    if step_i == 2:
                        diff = d_h - h if not is_steering else d_h
                        if isinstance(U_mat, list):
                            proj = torch.zeros_like(h)
                            for k in range(len(SKILL_NAMES)):
                                mk = torch.from_numpy(S_ev == k)
                                if torch.any(mk):
                                    Uk = U_mat[k]
                                    proj[mk] = (diff[mk] @ Uk) @ Uk.T
                        else:
                            proj = (diff @ U_mat) @ U_mat.T
                        patch_vec = a_val * proj
                        if target_norm is not None:
                            cur_n = patch_vec.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                            patch_vec = patch_vec * (target_norm / cur_n)
                        if is_steering:
                            # Bounded steering clamp: ||steer||_2 <= 4.0
                            sn = patch_vec.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                            patch_vec = patch_vec * torch.clamp(4.0 / sn, max=1.0)
                        disp_l2 = patch_vec.norm(dim=-1)
                        h = h + patch_vec
                    h = F.layer_norm(h + dn(F.silu(up(h))) + 0.1 * h0, (base_controller.d_model,))
            ok_vec, met = _score_states(h)
            by_root: dict[str, list[float]] = defaultdict(list)
            for rid, dv in zip(R_ev, ok_vec - sham_ok):
                by_root[rid].append(float(dv))
            r_stats = _paired_root_bootstrap([float(np.mean(v)) for v in by_root.values()], seed=202604 + rank)
            return ok_vec, {
                **met,
                "delta_vs_sham": round(float((ok_vec - sham_ok).mean()), 4),
                "repaired_errors": int(np.sum((sham_ok == 0) & (ok_vec == 1))),
                "corrupted_clean": int(np.sum((sham_ok == 1) & (ok_vec == 0))),
                "net_repair_minus_corrupt": int(np.sum((sham_ok == 0) & (ok_vec == 1)) - np.sum((sham_ok == 1) & (ok_vec == 0))),
                "mean_displacement_l2": round(float(disp_l2.mean().item()), 4),
                "root_paired_vs_sham": r_stats,
            }

        ok_sk, m_sk = _eval_patch(U_skills_r, ev_donors, alpha)
        dose_norm = max(0.5, m_sk["mean_displacement_l2"])
        ok_bpd, m_bpd = _eval_patch(U_bpd, ev_donors, alpha)
        ok_pca, m_pca = _eval_patch(U_pca, ev_donors, alpha)
        ok_rand_raw, m_rand_raw = _eval_patch(U_rand, ev_donors, alpha)
        ok_rand_nm, m_rand_nm = _eval_patch(U_rand, ev_donors, alpha, target_norm=dose_norm)
        ok_shuf_d, m_shuf_d = _eval_patch(U_skills_r, ev_donors_shuf, alpha)
        ok_shuf_l, m_shuf_l = _eval_patch(U_shuf_lbl, ev_donors, alpha)
        # Causal ablation (zeroing out U_k component) & bounded steering (+0.4 toward repair centroid)
        _, m_ablate = _eval_patch(U_skills_r, torch.zeros_like(ev_h2_t), 1.0)
        repair_centroid = tr_h2_t[y_tr_apply == 1].mean(dim=0, keepdim=True).expand_as(ev_h2_t) - tr_h2_t[y_tr_apply == 0].mean(dim=0, keepdim=True).expand_as(ev_h2_t)
        _, m_steer = _eval_patch(U_skills_r, repair_centroid, 0.4, is_steering=True)

        # Paired root comparison: Skill-conditioned U_k minus Norm-Matched Random U_rand
        by_root_sr: dict[str, list[float]] = defaultdict(list)
        for rid, dv in zip(R_ev, ok_sk - ok_rand_nm):
            by_root_sr[rid].append(float(dv))
        sr_root_diffs = [float(np.mean(v)) for v in by_root_sr.values()]
        sr_stats = _paired_root_bootstrap(sr_root_diffs, seed=202610 + rank)
        raw_pvals[f"rank_{rank}_skill_vs_norm_matched_random"] = sr_stats["sign_p"]

        rank_sweep[f"rank_{rank}"] = {
            "skill_conditioned_U_k": m_sk,
            "bpd_weight_svd": m_bpd,
            "pca_activation_svd": m_pca,
            "random_matched_rank_raw": m_rand_raw,
            "random_matched_rank_norm_matched": m_rand_nm,
            "shuffled_donor_control": m_shuf_d,
            "shuffled_label_control": m_shuf_l,
            "causal_ablation_zero": m_ablate,
            "bounded_steering": m_steer,
            "skill_minus_norm_matched_random": sr_stats,
            "_root_diffs_vs_norm_rand": sr_root_diffs,
        }

    holm_p = _holm_adjust(raw_pvals)

    # 4. Train & Compare Recurrent Update Module h_{r+1} = C(h_r, x) + U_k f_k(U_k^T h_r, e_r)
    #    vs Equally Parameterized Ordinary Adapter!
    torch.manual_seed(2026049)
    rec_skill_mod = RecurrentSkillUpdateModule(
        d_model=base_controller.d_model, e_dim=SKILL_FEAT_DIM, rank=8,
        n_skills=len(SKILL_NAMES), out_dim=Y_tr.shape[1], skill_Us=skill_Us_r8,
    )
    skill_adapter_params = sum(p.numel() for p in rec_skill_mod.f_skills.parameters())
    ord_adapter = EqualParamOrdinaryAdapter(
        d_model=base_controller.d_model, e_dim=SKILL_FEAT_DIM,
        out_dim=Y_tr.shape[1], target_adapter_params=skill_adapter_params,
    )

    xt_c, xt_e, st_t, yt_t = torch.from_numpy(X_tr_ctrl), torch.from_numpy(X_tr_skill), torch.from_numpy(S_tr), torch.from_numpy(Y_tr)
    xe_c, xe_e, se_t = torch.from_numpy(X_ev_ctrl), torch.from_numpy(X_ev_skill), torch.from_numpy(S_ev)

    for mod, is_sk in ((rec_skill_mod, True), (ord_adapter, False)):
        opt_m = torch.optim.AdamW(mod.parameters(), lr=4e-3, weight_decay=1e-3)
        mod.train()
        for _ in range(90):
            opt_m.zero_grad()
            logits = mod(base_controller, xt_c, xt_e, st_t, loops=loops)[0] if is_sk else mod(base_controller, xt_c, xt_e, loops=loops)
            loss = F.binary_cross_entropy_with_logits(logits, yt_t)
            loss.backward()
            opt_m.step()
        mod.eval()

    def _eval_logits(logits: torch.Tensor) -> dict[str, Any]:
        probs = torch.sigmoid(logits).detach().numpy()
        pred_apply = (probs[:, n_ops] >= 0.5).astype(np.int64)
        pred_ops = (probs[:, :n_ops] >= 0.5).astype(np.int64)
        true_ops = (Y_ev[:, :n_ops] >= 0.5).astype(np.int64)
        ok = np.zeros(len(Y_ev), dtype=np.float32)
        for i in range(len(Y_ev)):
            if y_ev_apply[i] == 0:
                ok[i] = 1.0 if pred_apply[i] == 0 else 0.0
            else:
                req = true_ops[i] == 1
                ok[i] = 1.0 if (pred_apply[i] == 1 and np.all(pred_ops[i][req] == 1)) else 0.0
        cl, br = (y_ev_apply == 0), (y_ev_apply == 1)
        return {
            "overall_acc": round(float(ok.mean()), 4),
            "repair_success": round(float(ok[br].mean()), 4) if np.any(br) else 1.0,
            "clean_corruption_rate": round(float(1.0 - ok[cl].mean()), 4) if np.any(cl) else 0.0,
            "brier": round(float(np.mean((probs - Y_ev) ** 2)), 5),
        }

    with torch.no_grad():
        sk_logits, _ = rec_skill_mod(base_controller, xe_c, xe_e, se_t, loops=loops)
        ord_logits = ord_adapter(base_controller, xe_c, xe_e, loops=loops)

    recurrent_update_comparison = {
        "bpd_skill_conditioned_update_module": {
            "trainable_params_total": int(sum(p.numel() for p in rec_skill_mod.parameters())),
            "adapter_core_params": int(skill_adapter_params),
            **_eval_logits(sk_logits),
        },
        "equal_param_ordinary_adapter": {
            "trainable_params_total": int(sum(p.numel() for p in ord_adapter.parameters())),
            "adapter_core_params": int(sum(p.numel() for p in ord_adapter.down.parameters()) + sum(p.numel() for p in ord_adapter.up.parameters())),
            **_eval_logits(ord_logits),
        },
    }

    # 5. EvalMath prospective power preflight on independent dev roots (if requested)
    preflight_receipt = None
    if preflight_out is not None:
        r8_diffs = rank_sweep["rank_8"]["_root_diffs_vs_norm_rand"]
        # Calibrate matched sham variation from raw random vs sham root diffs
        by_root_sham: dict[str, list[float]] = defaultdict(list)
        # Use norm-matched random vs sham deltas per root as empirical sham envelope!
        with torch.no_grad():
            ok_r8_rand, _ = _eval_patch(_random_subspace(base_controller.d_model, 8, seed=202612), ev_donors, alpha, target_norm=rank_sweep["rank_8"]["skill_conditioned_U_k"]["mean_displacement_l2"])
        for rid, dv in zip(R_ev, ok_r8_rand - sham_ok):
            by_root_sham[rid].append(float(dv))
        sham_diffs = [float(np.mean(v)) for v in by_root_sham.values()]
        preflight_receipt = run_evalmath_preflight(r8_diffs, sham_diffs, out_json=preflight_out, delta_mech=0.05, n_comparisons=len(RANKS))

    # Strip internal scratch lists before returning JSON report
    for rk in rank_sweep.values():
        rk.pop("_root_diffs_vs_norm_rand", None)

    report = {
        "schema": "QANDIL-GYM-04/phase_c_bpd_geometry/v1",
        "executed_utc": datetime.now(timezone.utc).isoformat(),
        "split": split_label,
        "n_train_roots": len(set(R_tr)),
        "n_eval_roots": len(set(R_ev)),
        "n_eval_samples": len(R_ev),
        "sham_baseline": {
            **sham_metrics,
            "state_radii_h0_to_hR": [round(float(s.norm(dim=-1).mean().item()), 4) for s in ev_tr["states"]],
            "delta_h_norms": [round(float(d.norm(dim=-1).mean().item()), 4) for d in ev_tr["deltas"]],
        },
        "skill_subspace_emergence": {
            "rank": 8,
            "pairwise_subspace_overlap": pairwise_overlap,
            "mean_off_diagonal_overlap": round(float(np.mean(list(pairwise_overlap.values()))), 4),
            "z_and_delta_z_repair_auroc": round(z_auroc, 4) if not math.isnan(z_auroc) else None,
        },
        "equal_compute_extra_recurrence": extra_loops_ctrl,
        "rank_sweep": rank_sweep,
        "holm_adjusted_pvals_skill_vs_norm_matched_random": holm_p,
        "recurrent_update_module_comparison": recurrent_update_comparison,
        "evalmath_preflight": preflight_receipt,
    }
    artifacts = {
        "skill_Us_r8": skill_Us_r8,
        "donor_bank": donor_bank,
        "rec_skill_mod": rec_skill_mod,
        "ord_adapter": ord_adapter,
        "readout_head": head,
    }
    return artifacts, report
