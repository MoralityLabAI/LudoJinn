"""QG-05: BPD Mechanistic Interpretability on Recurrent Computational States h_0..h_R.

Follows BPD/AGENTS.md & EvalMath/AGENTS.md rigor:
  - Captures h_0..h_R and Delta h_r = h_{r+1} - h_r on the exact FP32 reference implementation
    (explicitly noting NPU Q4_1 intermediate activation readback is unsupported on hardware, with
    deployment parity validated separately by QG-04).
  - Trains all probes & candidate subspaces U STRICTLY on training roots (`root_id` disjoint!).
  - Evaluates causal interventions:
        h'_r = h_r + alpha * U @ U^T @ (h*_r - h_r)
    against FOUR controls:
        1. Matched-rank random orthonormal subspace U_rand (with displacement audit)
        2. Shuffled donor h*_shuf from training trajectories
        3. Sham intervention (alpha = 0)
        4. Equal-compute extra recurrence (R+2, R+4 unperturbed loops)
  - Reports recovery vs corruption accounting separately, state-radius & actual displacement,
    root-grouped paired bootstrap 95% CIs, Holm-adjusted sign tests, and honest claim-local verdicts.
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import math
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from ..routing.agonist_instrumented import InstrumentedLoopedAgonist
from ..routing.qg04_npu_router import build_routing_dataset

CONCEPTS: tuple[str, ...] = (
    "constraint_satisfaction",
    "spatial_consistency",
    "error_detection",
    "state_tracking",
    "successful_repair",
    "escalation_decision",
)


def _concept_labels(records: list[dict[str, Any]]) -> dict[str, np.ndarray]:
    y: dict[str, list[float]] = {c: [] for c in CONCEPTS}
    for r in records:
        f_txt = " ".join(r.get("verifier_failures", [])).lower()
        loc_v = 1.0 if r["local_valid"] else 0.0
        rep_v = 1.0 if (not r["local_valid"] and r["local_repair_valid"]) else 0.0
        esc_v = 1.0 if (not r["local_valid"] and not r["local_repair_valid"]) else 0.0
        y["constraint_satisfaction"].append(loc_v)
        y["spatial_consistency"].append(0.0 if any(k in f_txt for k in ("sprite", "grid", "wall", "pingpong", "reachable", "deadlock")) else 1.0)
        y["error_detection"].append(1.0 if len(r.get("verifier_failures", [])) > 0 else 0.0)
        y["state_tracking"].append(1.0 if (r["parsed_ok"] and float(r["key_coverage"]) >= 0.99) else 0.0)
        y["successful_repair"].append(rep_v)
        y["escalation_decision"].append(esc_v)
    return {k: np.array(v, dtype=np.float32) for k, v in y.items()}


def _fit_ridge_probe(H_tr: np.ndarray, y_tr: np.ndarray, lam: float = 1.0) -> tuple[np.ndarray, float]:
    """Closed-form L2-regularized linear probe trained strictly on training roots."""
    n, d = H_tr.shape
    mu = H_tr.mean(axis=0, keepdims=True)
    Hc = H_tr - mu
    ym = float(y_tr.mean())
    yc = y_tr - ym
    # Dual solve when n < d (fast & exact for D=1024!)
    K = Hc @ Hc.T + lam * np.eye(n, dtype=np.float64)
    alpha = np.linalg.solve(K, yc.astype(np.float64))
    w = (Hc.T @ alpha).astype(np.float32)
    b = ym - float((mu @ w).item())
    return w, b


def _eval_binary_probe(H_ev: np.ndarray, y_ev: np.ndarray, w: np.ndarray, b: float) -> dict[str, float]:
    scores = H_ev @ w + b
    preds = (scores >= 0.5).astype(np.float32)
    acc = float(np.mean(preds == y_ev))
    # Exact rank-based AUROC when both classes appear
    pos = scores[y_ev > 0.5]
    neg = scores[y_ev <= 0.5]
    if len(pos) > 0 and len(neg) > 0:
        auroc = float(np.mean(pos[:, None] > neg[None, :]) + 0.5 * np.mean(pos[:, None] == neg[None, :]))
    else:
        auroc = float("nan")
    return {"accuracy": round(acc, 4), "auroc": round(auroc, 4) if not math.isnan(auroc) else None}


def _build_orthonormal_subspace(H_tr: np.ndarray, y_concepts: dict[str, np.ndarray], *, rank: int = 8) -> torch.Tensor:
    """Construct orthonormal candidate repair subspace U [D, rank] from training roots ONLY.

    Combines ridge concept directions + top singular vectors of the (successful_repair - failed_repair)
    difference cloud, mirroring BPD low-rank SVD geometry.
    """
    dirs: list[np.ndarray] = []
    for cname in ("successful_repair", "constraint_satisfaction", "error_detection", "escalation_decision", "state_tracking", "spatial_consistency"):
        w, _ = _fit_ridge_probe(H_tr, y_concepts[cname], lam=2.0)
        nrm = float(np.linalg.norm(w))
        if nrm > 1e-8:
            dirs.append(w / nrm)

    # Add top contrastive SVD directions between positive repair/valid states and failed states
    pos_mask = (y_concepts["constraint_satisfaction"] > 0.5) | (y_concepts["successful_repair"] > 0.5)
    neg_mask = ~pos_mask
    if np.any(pos_mask) and np.any(neg_mask):
        diff_mean = H_tr[pos_mask].mean(axis=0) - H_tr[neg_mask].mean(axis=0)
        centered = H_tr[pos_mask] - H_tr[pos_mask].mean(axis=0, keepdims=True)
        _, _, vh = np.linalg.svd(centered, full_matrices=False)
        dirs.insert(0, diff_mean / max(1e-8, float(np.linalg.norm(diff_mean))))
        for k in range(min(rank, vh.shape[0])):
            dirs.append(vh[k])

    M = np.stack(dirs, axis=1).astype(np.float64)  # [D, m]
    Q, _ = np.linalg.qr(M, mode="reduced")
    U = Q[:, : min(rank, Q.shape[1])].astype(np.float32)
    return torch.from_numpy(U)


def _random_matched_rank_subspace(d_model: int, rank: int, seed: int) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    G = rng.standard_normal((d_model, rank)).astype(np.float64)
    Q, _ = np.linalg.qr(G, mode="reduced")
    return torch.from_numpy(Q[:, :rank].astype(np.float32))


def _paired_root_bootstrap(root_diffs: list[float], *, n_boot: int = 2000, seed: int = 202605) -> dict[str, Any]:
    arr = np.array(root_diffs, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return {"n_roots": 0, "mean": 0.0, "ci95": [0.0, 0.0], "pos": 0, "neg": 0, "ties": 0, "sign_p": 1.0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    pos = int(np.sum(arr > 1e-9))
    neg = int(np.sum(arr < -1e-9))
    ties = int(n - pos - neg)
    nz = pos + neg
    # Exact two-sided binomial sign test over nonzero roots
    if nz == 0:
        sign_p = 1.0
    else:
        k = max(pos, neg)
        tail = sum(math.comb(nz, i) for i in range(k, nz + 1)) / (2 ** nz)
        sign_p = min(1.0, 2.0 * tail)
    return {
        "n_roots": n,
        "mean": round(float(arr.mean()), 5),
        "ci95": [round(float(lo), 5), round(float(hi), 5)],
        "pos": pos,
        "neg": neg,
        "ties": ties,
        "sign_p": round(float(sign_p), 6),
    }


def _holm_adjust(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    adj: dict[str, float] = {}
    running = 0.0
    for i, (k, p) in enumerate(items):
        val = min(1.0, p * (m - i))
        running = max(running, val)
        adj[k] = round(running, 6)
    return adj


def run_qg05_bpd_study(
    model: InstrumentedLoopedAgonist,
    train_records: list[dict[str, Any]],
    eval_records: list[dict[str, Any]],
    *,
    loops: int = 4,
    rank: int = 8,
    alpha: float = 0.85,
    split_label: str = "dev",
) -> dict[str, Any]:
    """Execute full QG-05 BPD probe, ablation, and causal subspace intervention suite."""
    model.eval()
    X_tr, Yp_tr, Ya_tr, r_tr = build_routing_dataset(train_records)
    X_ev, Yp_ev, Ya_ev, r_ev = build_routing_dataset(eval_records)

    overlap = set(r_tr) & set(r_ev)
    if overlap:
        raise RuntimeError(f"Split leakage in QG-05! Overlapping roots: {sorted(overlap)}")

    yc_tr = _concept_labels(train_records)
    yc_ev = _concept_labels(eval_records)

    with torch.no_grad():
        tr_trace = model.forward_trace(torch.from_numpy(X_tr), loops=loops)
        ev_trace = model.forward_trace(torch.from_numpy(X_ev), loops=loops)

    # 1. Trajectory norms h_0..h_R and Delta h_r
    state_radii = [round(float(s.norm(dim=-1).mean().item()), 4) for s in ev_trace["states"]]
    delta_norms = [round(float(d.norm(dim=-1).mean().item()), 4) for d in ev_trace["deltas"]]

    # 2. Observational probes across all 6 concepts at EVERY recurrent depth r = 0..R (trained on train roots ONLY!)
    probes_by_depth: dict[str, dict[str, Any]] = {}
    for r in range(loops + 1):
        H_tr_r = tr_trace["states"][r].numpy()
        H_ev_r = ev_trace["states"][r].numpy()
        probes_by_depth[f"h_{r}"] = {}
        for cname in CONCEPTS:
            w, b = _fit_ridge_probe(H_tr_r, yc_tr[cname], lam=2.0)
            probes_by_depth[f"h_{r}"][cname] = _eval_binary_probe(H_ev_r, yc_ev[cname], w, b)

    # 3. Causal Subspace Interventions across multiple depths r in {1, 2, 3, 4}:
    #    h'_r = h_r + alpha * U @ U^T @ (h*_r - h_r)
    #    Target: improve repair/routing action correctness on eval trajectories using class-matched
    #    donors strictly from training trajectories (matched by public verifier failure count/genre,
    #    NEVER peeking at eval ground truth!).
    sham_logits = ev_trace["final_action_logits"]
    sham_preds = sham_logits.argmax(-1).numpy()
    sham_correct = (sham_preds == Ya_ev).astype(np.float32)

    # Equal-compute extra recurrence controls (R+2 and R+4 unperturbed loops)
    extra_loop_controls: dict[str, Any] = {}
    with torch.no_grad():
        for extra_R in (loops + 2, loops + 4):
            ex_tr = model.forward_trace(torch.from_numpy(X_ev), loops=extra_R)
            ex_preds = ex_tr["final_action_logits"].argmax(-1).numpy()
            ex_corr = (ex_preds == Ya_ev).astype(np.float32)
            extra_loop_controls[f"extra_loops_{extra_R}"] = {
                "accuracy": round(float(ex_corr.mean()), 4),
                "delta_vs_sham": round(float((ex_corr - sham_correct).mean()), 4),
                "recovered_errors": int(np.sum((sham_correct == 0) & (ex_corr == 1))),
                "corrupted_clean": int(np.sum((sham_correct == 1) & (ex_corr == 0))),
            }

    # Build public-only donor matcher from training trajectories:
    # For each eval case, select the mean training donor h*_r whose public observation shares
    # the same (parsed_ok, n_failures_bucket, contract_kind) AND achieved optimal local/repair action!
    def _public_bucket(rec: dict[str, Any]) -> tuple[str, int]:
        nf = min(2, len(rec.get("verifier_failures", [])))
        return (rec["contract_kind"], nf)

    train_buckets: dict[tuple[str, int], list[int]] = defaultdict(list)
    for idx, rec in enumerate(train_records):
        train_buckets[_public_bucket(rec)].append(idx)

    interventions_by_depth: dict[str, Any] = {}
    raw_pvals: dict[str, float] = {}
    rng_shuf = np.random.default_rng(2026051)

    for r in (1, 2, 3, loops):
        H_tr_r = tr_trace["states"][r]
        H_ev_r = ev_trace["states"][r]
        U_cand = _build_orthonormal_subspace(H_tr_r.numpy(), yc_tr, rank=rank)
        U_rand = _random_matched_rank_subspace(model.d_model, U_cand.shape[1], seed=202605 + r)

        # Build compatible training donors h*_r using ONLY public bucket keys (zero eval label peeking!)
        donors = []
        for rec in eval_records:
            bkey = _public_bucket(rec)
            idxs = train_buckets.get(bkey) or list(range(len(train_records)))
            # Pick training examples in that public bucket that resolved without false acceptance
            good = [i for i in idxs if (train_records[i]["local_valid"] or train_records[i]["local_repair_valid"])]
            pool = good if good else idxs
            donors.append(H_tr_r[pool].mean(dim=0))
        donor_h = torch.stack(donors, dim=0)

        # Shuffled donor control: random permutation of training states
        shuf_idx = rng_shuf.integers(0, len(train_records), size=len(eval_records))
        donor_shuf = H_tr_r[shuf_idx]

        def _run_patch(U_mat: torch.Tensor, d_h: torch.Tensor, a_val: float) -> dict[str, Any]:
            with torch.no_grad():
                pt = model.forward_trace(
                    torch.from_numpy(X_ev),
                    loops=loops,
                    intervene_step=r,
                    subspace_U=U_mat,
                    donor_h=d_h,
                    alpha=a_val,
                )
                # Measure exact physical displacement ||h'_r - h_r||_2
                diff = d_h - H_ev_r
                disp = (a_val * ((diff @ U_mat) @ U_mat.T)).norm(dim=-1)
                preds = pt["final_action_logits"].argmax(-1).numpy()
                probs = torch.sigmoid(pt["final_prob_logits"]).numpy()
                corr = (preds == Ya_ev).astype(np.float32)
                # Compute root-grouped paired differences vs sham
                by_root: dict[str, list[float]] = defaultdict(list)
                for rid, dval in zip(r_ev, corr - sham_correct):
                    by_root[rid].append(float(dval))
                root_diffs = [float(np.mean(v)) for v in by_root.values()]
                stats = _paired_root_bootstrap(root_diffs, seed=202605 + r)
                # Also measure mean probability shift on repair/valid calibration
                prob_brier = float(np.mean((probs - Yp_ev) ** 2))
                return {
                    "accuracy": round(float(corr.mean()), 4),
                    "delta_vs_sham": round(float((corr - sham_correct).mean()), 4),
                    "recovered_errors": int(np.sum((sham_correct == 0) & (corr == 1))),
                    "corrupted_clean": int(np.sum((sham_correct == 1) & (corr == 0))),
                    "net_recovery_minus_corruption": int(np.sum((sham_correct == 0) & (corr == 1)) - np.sum((sham_correct == 1) & (corr == 0))),
                    "mean_displacement_l2": round(float(disp.mean().item()), 4),
                    "mean_post_state_radius": round(float(pt["states"][-1].norm(dim=-1).mean().item()), 4),
                    "prob_brier": round(prob_brier, 5),
                    "root_paired_stats": stats,
                }

        cand_res = _run_patch(U_cand, donor_h, alpha)
        rand_res = _run_patch(U_rand, donor_h, alpha)
        shuf_res = _run_patch(U_cand, donor_shuf, alpha)
        # Ablation control: zero-out candidate subspace component (alpha=-1.0 toward 0)
        ablate_res = _run_patch(U_cand, torch.zeros_like(H_ev_r), 1.0)

        # Paired root difference: Candidate U minus Matched-Rank Random U_rand
        # Recompute casewise to get exact paired root contrast!
        with torch.no_grad():
            pc = model.forward_trace(torch.from_numpy(X_ev), loops=loops, intervene_step=r, subspace_U=U_cand, donor_h=donor_h, alpha=alpha)["final_action_logits"].argmax(-1).numpy()
            pr = model.forward_trace(torch.from_numpy(X_ev), loops=loops, intervene_step=r, subspace_U=U_rand, donor_h=donor_h, alpha=alpha)["final_action_logits"].argmax(-1).numpy()
        cc = (pc == Ya_ev).astype(np.float32)
        cr = (pr == Ya_ev).astype(np.float32)
        by_root_cr: dict[str, list[float]] = defaultdict(list)
        for rid, dval in zip(r_ev, cc - cr):
            by_root_cr[rid].append(float(dval))
        vs_rand_stats = _paired_root_bootstrap([float(np.mean(v)) for v in by_root_cr.values()], seed=202609 + r)
        raw_pvals[f"depth_{r}_vs_random"] = vs_rand_stats["sign_p"]

        interventions_by_depth[f"depth_{r}"] = {
            "candidate_U_patch": cand_res,
            "matched_rank_random_U": rand_res,
            "shuffled_donor_control": shuf_res,
            "subspace_ablation_zero": ablate_res,
            "candidate_minus_random_root_stats": vs_rand_stats,
        }

    holm_p = _holm_adjust(raw_pvals)

    # Honest EvalMath / BPD claim-local verdict (never overclaim on small n_roots!)
    best_depth = max(interventions_by_depth.items(), key=lambda kv: kv[1]["candidate_U_patch"]["delta_vs_sham"])
    best_name, best_obj = best_depth
    cand_gain = best_obj["candidate_U_patch"]["delta_vs_sham"]
    rand_gain = best_obj["matched_rank_random_U"]["delta_vs_sham"]
    extra_best = max(v["delta_vs_sham"] for v in extra_loop_controls.values())
    n_roots_ev = len(set(r_ev))

    qualifies_followup = bool(
        cand_gain > rand_gain
        and cand_gain > extra_best
        and best_obj["candidate_U_patch"]["net_recovery_minus_corruption"] > 0
        and best_obj["candidate_U_patch"]["corrupted_clean"] == 0
    )
    if n_roots_ev < 59:
        evidence_class = "pilot_power_limited_observational_and_causal_diagnostic"
        verdict_note = (
            f"n_roots={n_roots_ev} (<59 required by EvalMath nonparametric 95/95 sham floor); "
            f"best candidate depth={best_name} delta_vs_sham={cand_gain:+.4f}, vs_random={cand_gain - rand_gain:+.4f}, "
            f"Holm_p={holm_p.get(best_name + '_vs_random', 1.0)}. Retain as pilot mechanistic diagnostic."
        )
    else:
        evidence_class = "measured_causal_effect_with_prospective_heldout" if qualifies_followup else "null_or_negative_control_dominant"
        verdict_note = f"Best depth={best_name}, gain={cand_gain:+.4f}."

    return {
        "schema": "QANDIL-GYM-03/qg05_bpd_causal/v1",
        "executed_utc": datetime.now(timezone.utc).isoformat(),
        "split": split_label,
        "instrumented_model": "InstrumentedLoopedAgonist (FP32 white-box reference; XDNA2 Q4_1 parity verified separately in QG-04)",
        "npu_activation_access_status": "unavailable_on_xdna2_hardware_kernel_validated_via_fp32_parity_reference",
        "independent_unit": "root_id",
        "n_train_roots": len(set(r_tr)),
        "n_eval_roots": n_roots_ev,
        "n_eval_cases": len(eval_records),
        "subspace_rank": rank,
        "intervention_alpha": alpha,
        "sham_baseline": {
            "accuracy": round(float(sham_correct.mean()), 4),
            "state_radii_h0_to_hR": state_radii,
            "delta_h_norms": delta_norms,
        },
        "observational_probes_by_depth": probes_by_depth,
        "equal_compute_extra_recurrence": extra_loop_controls,
        "causal_interventions_by_depth": interventions_by_depth,
        "holm_adjusted_pvals_vs_random": holm_p,
        "qualifies_for_mechanistic_followup": qualifies_followup,
        "evidence_class": evidence_class,
        "evalmath_preflight_note": verdict_note,
    }
