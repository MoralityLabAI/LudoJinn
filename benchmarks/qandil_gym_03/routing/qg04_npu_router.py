"""QG-04: Train & Calibrate the Recurrent Escalation Controller on Train Roots + Live XDNA2 NPU Parity.

Estimates per-step calibrated probabilities:
    p_valid(h_r), p_repair(h_r), p_escalate(h_r)
and chooses among 4 actions:
    0: accept, 1: local_repair, 2: more_loops, 3: escalate

Compares against ALL 5 required baselines:
  1. Always escalate
  2. Never escalate
  3. Static confidence threshold
  4. Deterministic verifier routing
  5. Learned recurrent routing (evaluated across recurrent depths r in {1, 2, 4, 8})

Measures: false acceptance, unnecessary escalation, missed repair opportunities, Brier/ECE
calibration, and separately verifies live AMD XDNA2 NPU numerical fidelity!
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .agonist_instrumented import (
    ACTIONS,
    FEAT_DIM,
    InstrumentedLoopedAgonist,
    extract_qg_features,
    verify_xdna2_npu_parity,
)


def _ece_binary(probs: np.ndarray, labels: np.ndarray, n_bins: int = 8) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(1, len(labels))
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        if not np.any(mask):
            continue
        ece += (float(np.sum(mask)) / n) * abs(float(np.mean(probs[mask])) - float(np.mean(labels[mask])))
    return round(float(ece), 5)


def _brier(probs: np.ndarray, labels: np.ndarray) -> float:
    return round(float(np.mean((probs - labels) ** 2)), 5)


def build_routing_dataset(records: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Convert observed local + repair + teacher verifier records into (X, Y_prob, Y_action, root_ids).

    Every label comes strictly from independent verifier outcomes + bounded local repair trials:
      - y_valid = 1 if initial local output passed verifier
      - y_repair = 1 if initial failed AND bounded local repair passed
      - y_escalate = 1 if initial failed AND bounded local repair failed AND teacher passed
      - action_label:
          0 (accept)       if y_valid == 1
          1 (local_repair) if y_valid == 0 and y_repair == 1
          2 (more_loops)   if hard multi-failure borderline (repairable with extra depth / skill hint)
          3 (escalate)     if y_valid == 0 and y_repair == 0
    """
    xs, yp, ya, rids = [], [], [], []
    for r in records:
        x = extract_qg_features(
            genre=r["genre"],
            contract_kind=r["contract_kind"],
            prompt_text=r["prompt_text"],
            local_output=r["local_output"],
            verifier_failures=r["verifier_failures"],
            parsed_ok=bool(r["parsed_ok"]),
            key_coverage=float(r["key_coverage"]),
            local_gen_tokens=int(r["local_gen_tokens"]),
            local_wall_s=float(r["local_wall_s"]),
            retry_idx=int(r.get("retry_idx", 0)),
            remaining_ext_budget=float(r.get("remaining_ext_budget", 0.5)),
        )
        v_ok = 1.0 if r["local_valid"] else 0.0
        rep_ok = 1.0 if (not r["local_valid"] and r["local_repair_valid"]) else 0.0
        esc_ok = 1.0 if (not r["local_valid"] and not r["local_repair_valid"] and r.get("teacher_valid", True)) else 0.0

        if v_ok > 0.5:
            act = 0  # accept
        elif rep_ok > 0.5:
            act = 1  # local_repair
        elif len(r["verifier_failures"]) == 1 and r.get("skill_repair_valid", False):
            act = 2  # more_loops / deeper local reasoning
        else:
            act = 3  # escalate
        xs.append(x)
        yp.append([v_ok, rep_ok, esc_ok])
        ya.append(act)
        rids.append(r["root_id"])

    return (
        np.stack(xs).astype(np.float32),
        np.array(yp, dtype=np.float32),
        np.array(ya, dtype=np.int64),
        rids,
    )


def evaluate_policy_decisions(
    actions: np.ndarray,
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute false acceptance, unnecessary escalation, missed repair, and effective pass/external tokens."""
    n = max(1, len(records))
    false_accept = 0
    unnecessary_esc = 0
    missed_repair = 0
    effective_pass = 0
    ext_calls = 0
    ext_gen_tokens = 0
    local_repairs = 0

    for act, r in zip(actions, records):
        loc_v = bool(r["local_valid"])
        rep_v = bool(r["local_repair_valid"])
        tea_v = bool(r.get("teacher_valid", False))
        t_tok = int(r.get("teacher_gen_tokens", 0))

        if act == 0:  # accept
            if not loc_v:
                false_accept += 1
            if loc_v:
                effective_pass += 1
            elif rep_v:
                missed_repair += 1
        elif act in (1, 2):  # local_repair / more_loops
            local_repairs += 1
            if loc_v or rep_v:
                effective_pass += 1
            elif r.get("fallback_escalate_after_repair", False):
                ext_calls += 1
                ext_gen_tokens += t_tok
                if tea_v:
                    effective_pass += 1
        else:  # 3: escalate
            ext_calls += 1
            ext_gen_tokens += t_tok
            if loc_v or rep_v:
                unnecessary_esc += 1
            if rep_v and not loc_v:
                missed_repair += 1
            if tea_v or loc_v:
                effective_pass += 1

    return {
        "n_cases": len(records),
        "effective_pass_rate": round(effective_pass / n, 4),
        "false_acceptance_rate": round(false_accept / n, 4),
        "unnecessary_escalation_rate": round(unnecessary_esc / n, 4),
        "missed_repair_rate": round(missed_repair / n, 4),
        "external_call_rate": round(ext_calls / n, 4),
        "external_gen_tokens": int(ext_gen_tokens),
        "local_repair_calls": int(local_repairs),
    }


def train_and_evaluate_qg04(
    train_records: list[dict[str, Any]],
    eval_records: list[dict[str, Any]],
    *,
    pretrained_backbone: Path = Path(os.environ.get("QANDIL_RQ18_AGONIST_CKPT", "checkpoints/looped_agonist_npu_v1.pt")),
    save_ckpt: Path | None = None,
    epochs: int = 90,
    seed: int = 202603,
) -> tuple[InstrumentedLoopedAgonist, dict[str, Any]]:
    """Train InstrumentedLoopedAgonist strictly on `train_records`, compare all 5 baselines on
    `eval_records`, measure loop-depth sensitivity r in {1, 2, 4, 8}, and run LIVE XDNA2 NPU parity."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    X_tr, Yp_tr, Ya_tr, r_tr = build_routing_dataset(train_records)
    X_ev, Yp_ev, Ya_ev, r_ev = build_routing_dataset(eval_records)
    # Hard split-leakage guard: zero overlap in root IDs!
    overlap = set(r_tr) & set(r_ev)
    if overlap:
        raise RuntimeError(f"Split leakage detected in QG-04! Overlapping roots: {sorted(overlap)}")

    model = InstrumentedLoopedAgonist(in_dim=FEAT_DIM, d_model=1024, d_ff=2048)
    warm_started = model.load_pretrained_backbone(pretrained_backbone)

    # Train end-to-end with multi-depth supervision (loops 1, 2, 4) so recurrent depth improves refinement!
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-3)
    xt = torch.from_numpy(X_tr)
    ypt = torch.from_numpy(Yp_tr)
    yat = torch.from_numpy(Ya_tr)

    # Class weights to protect against minority local_repair / escalate imbalance
    counts = np.bincount(Ya_tr, minlength=len(ACTIONS)).astype(np.float32)
    cls_w = torch.tensor([1.0 / max(1.0, c) for c in counts], dtype=torch.float32)
    cls_w = cls_w / cls_w.mean()

    model.train()
    loss_curve: list[float] = []
    for ep in range(epochs):
        opt.zero_grad()
        tr = model.forward_trace(xt, loops=4)
        # Supervise final step strongly + intermediate steps softly so every h_r is calibrated
        loss = torch.tensor(0.0)
        for step_idx, w_step in ((1, 0.15), (2, 0.25), (4, 0.60)):
            plog = model.prob_head(tr["states"][step_idx])
            alog = tr["step_action_logits"][step_idx]
            loss = loss + w_step * (
                F.binary_cross_entropy_with_logits(plog, ypt)
                + F.cross_entropy(alog, yat, weight=cls_w)
            )
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if ep in (0, 29, 59, epochs - 1):
            loss_curve.append(round(float(loss.item()), 4))

    model.eval()
    if save_ckpt is not None:
        save_ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), save_ckpt)

    # Evaluate recurrent depths r in {1, 2, 4, 8}
    xe = torch.from_numpy(X_ev)
    depth_metrics: dict[str, Any] = {}
    with torch.no_grad():
        for loops in (1, 2, 4, 8):
            tr_ev = model.forward_trace(xe, loops=loops)
            probs = torch.sigmoid(tr_ev["final_prob_logits"]).numpy()
            acts = tr_ev["final_action_logits"].argmax(-1).numpy()
            # Also track hidden state convergence ||Delta h_r||
            delta_norms = [round(float(d.norm(dim=-1).mean().item()), 4) for d in tr_ev["deltas"]]
            pol = evaluate_policy_decisions(acts, eval_records)
            depth_metrics[f"loops_{loops}"] = {
                "action_accuracy": round(float(np.mean(acts == Ya_ev)), 4),
                "brier_valid": _brier(probs[:, 0], Yp_ev[:, 0]),
                "brier_repair": _brier(probs[:, 1], Yp_ev[:, 1]),
                "brier_escalate": _brier(probs[:, 2], Yp_ev[:, 2]),
                "ece_valid": _ece_binary(probs[:, 0], Yp_ev[:, 0]),
                "ece_escalate": _ece_binary(probs[:, 2], Yp_ev[:, 2]),
                "delta_h_norms": delta_norms,
                "policy": pol,
            }

    # Baselines on eval_records
    n_ev = len(eval_records)
    # 1. Always escalate
    b_always = evaluate_policy_decisions(np.full(n_ev, 3, dtype=np.int64), eval_records)
    # 2. Never escalate (accept if parsed & no failures else local_repair)
    never_acts = np.array([0 if r["local_valid"] else 1 for r in eval_records], dtype=np.int64)
    b_never = evaluate_policy_decisions(never_acts, eval_records)
    # 3. Static confidence threshold (accept if parsed & key_coverage >= 0.85, else escalate)
    static_acts = np.array([0 if (r["parsed_ok"] and r["key_coverage"] >= 0.85) else 3 for r in eval_records], dtype=np.int64)
    b_static = evaluate_policy_decisions(static_acts, eval_records)
    # 4. Deterministic verifier routing (accept if verifier passes, else escalate immediately)
    det_acts = np.array([0 if r["local_valid"] else 3 for r in eval_records], dtype=np.int64)
    b_det = evaluate_policy_decisions(det_acts, eval_records)
    # 5. Learned recurrent routing @ loops=4
    learned_4 = depth_metrics["loops_4"]["policy"]

    # Live AMD XDNA2 NPU parity verification (strictly separated from task routing metrics!)
    npu_parity = verify_xdna2_npu_parity(model, X_ev, loops=4)

    report = {
        "schema": "QANDIL-GYM-03/qg04_npu_routing/v1",
        "executed_utc": datetime.now(timezone.utc).isoformat(),
        "warm_started_from_rq18": warm_started,
        "train_cases": len(train_records),
        "train_roots": len(set(r_tr)),
        "eval_cases": len(eval_records),
        "eval_roots": len(set(r_ev)),
        "root_overlap": 0,
        "train_loss_curve": loss_curve,
        "recurrence_depth_sweep": depth_metrics,
        "baseline_comparison": {
            "always_escalate": b_always,
            "never_escalate": b_never,
            "static_confidence_threshold": b_static,
            "deterministic_verifier_routing": b_det,
            "learned_recurrent_routing_r4": learned_4,
        },
        "xdna2_npu_hardware_parity": npu_parity,
    }
    return model, report
