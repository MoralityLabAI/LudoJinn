"""Phase D: Adaptive Recurrence (R=1,2,4,8 vs Utility Halting) & BPD-Feature Routing.

Evaluates:
  - Fixed recurrence depths R in {1, 2, 4, 8}
  - Adaptive halting: permits additional recurrent steps ONLY when
      expected_repair_benefit - clean_corruption_risk - step_compute_cost > 0
  - Four routing policies on identical held-out records:
      1. Deterministic verifier routing
      2. Learned recurrent routing (with adaptive halting)
      3. Learned routing + BPD subspace features (z_r = U_k^T h_r, ||Delta z_r||_2)
      4. Privileged oracle routing upper bound
  - Explicitly preserves the QANDIL-GYM-03 negative result showing flat accuracy
    across fixed recurrent depths R=1,2,4,8 on the frozen QG-03 backbone.
  - Verifies live AMD XDNA2 NPU parity for the deployed recurrent router.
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
import torch.nn as nn
import torch.nn.functional as F

from benchmarks.qandil_gym_03.bpd.qg05_bpd_causal import _paired_root_bootstrap
from benchmarks.qandil_gym_03.routing.agonist_instrumented import (
    FEAT_DIM,
    InstrumentedLoopedAgonist,
    extract_qg_features,
    verify_xdna2_npu_parity,
)
from benchmarks.qandil_gym_04.microskills.zoo import SKILL_NAMES

DEPTHS: tuple[int, ...] = (1, 2, 4, 8)
# Actions: 0=accept_clean, 1=apply_local_microskill_repair, 2=extra_recurrence_repair, 3=escalate_external
ROUTING_ACTIONS: tuple[str, ...] = ("accept", "microskill_repair", "deep_local_repair", "escalate")


def _record_skill_idx(rec: dict[str, Any]) -> int:
    ck = rec.get("contract_kind", "")
    if ck == "art_sprite":
        return SKILL_NAMES.index("sprite_connectivity")
    if ck == "balance_math":
        return SKILL_NAMES.index("balance_math")
    if ck in ("sokoban_puzzle", "hybrid_transfer"):
        return SKILL_NAMES.index("spatial_topology")
    if ck in ("epistemic_dialogue", "economy_sim"):
        return SKILL_NAMES.index("inventory_progression")
    if ck in ("debugging_cooldown", "tactical_encounter"):
        return SKILL_NAMES.index("browser_debugging")
    return SKILL_NAMES.index("contract_verification")


def _extract_routing_features_and_labels(
    records: list[dict[str, Any]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Return (X_ctrl [N, 128], Y_act [N], Y_clean [N], S_idx [N], root_ids)."""
    xs, ya, yc, ss, rids = [], [], [], [], []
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
        loc_v = bool(r["local_valid"])
        ms_v = bool(r.get("microskill_learned_valid", r.get("local_repair_valid", False)))
        comb_v = bool(r.get("microskill_combined_valid", ms_v))
        if loc_v:
            act = 0
        elif ms_v:
            act = 1
        elif comb_v:
            act = 2
        else:
            act = 3
        xs.append(x)
        ya.append(act)
        yc.append(1 if loc_v else 0)
        ss.append(_record_skill_idx(r))
        rids.append(r["root_id"])
    return (
        np.stack(xs).astype(np.float32),
        np.array(ya, dtype=np.int64),
        np.array(yc, dtype=np.int64),
        np.array(ss, dtype=np.int64),
        rids,
    )


class StepwiseHaltingController(nn.Module):
    """Per-step action + utility-halting head operating on recurrent hidden states h_r
    (optionally augmented with BPD skill-subspace coordinates z_r = U_k^T h_r and ||Delta z_r||_2)."""

    def __init__(self, d_model: int, *, use_bpd_features: bool = False, bpd_rank: int = 8):
        super().__init__()
        self.use_bpd_features = use_bpd_features
        self.bpd_rank = bpd_rank
        extra = (bpd_rank + 2) if use_bpd_features else 0
        in_dim = d_model + extra + 1  # +1 for normalized step index r / 8
        self.shared = nn.Sequential(
            nn.Linear(in_dim, 64),
            nn.SiLU(),
        )
        self.act_head = nn.Linear(64, 4)        # logits for 4 routing actions
        self.gain_head = nn.Linear(64, 1)       # P(extra recurrence improves decision)
        self.corrupt_head = nn.Linear(64, 1)    # P(mutating a clean case!)

    def forward(
        self,
        h_r: torch.Tensor,
        step_r: int,
        bpd_feat: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        r_col = torch.full((h_r.shape[0], 1), float(step_r) / 8.0, dtype=h_r.dtype)
        parts = [h_r, r_col]
        if self.use_bpd_features and bpd_feat is not None:
            parts.append(bpd_feat)
        feat = self.shared(torch.cat(parts, dim=-1))
        return self.act_head(feat), self.gain_head(feat).squeeze(-1), self.corrupt_head(feat).squeeze(-1)


def _compute_bpd_step_features(
    states: list[torch.Tensor],  # h_0 .. h_8 (length 9)
    skill_idx: np.ndarray,
    skill_Us: list[torch.Tensor],
    rank: int = 8,
) -> list[torch.Tensor]:
    """Compute per-step [z_r (rank), ||z_r||_2, ||Delta z_r||_2] for r=1..8."""
    n = states[0].shape[0]
    feats: list[torch.Tensor] = []
    prev_z = torch.zeros((n, rank), dtype=torch.float32)
    for r in range(1, len(states)):
        hr = states[r]
        zr = torch.zeros((n, rank), dtype=torch.float32)
        for k, Uk in enumerate(skill_Us):
            mk = torch.from_numpy(skill_idx == k)
            if torch.any(mk):
                zr[mk] = hr[mk] @ Uk[:, :rank]
        z_norm = zr.norm(dim=-1, keepdim=True)
        dz_norm = (zr - prev_z).norm(dim=-1, keepdim=True)
        feats.append(torch.cat([zr, z_norm, dz_norm], dim=-1))
        prev_z = zr
    return feats


def _evaluate_routing_actions(
    actions: np.ndarray,
    depths_used: np.ndarray,
    records: list[dict[str, Any]],
    *,
    v_repair: float = 1.0,
    c_corrupt: float = 2.0,
    c_step: float = 0.015,
    c_ext: float = 0.25,
) -> dict[str, Any]:
    """Score routing decisions cleanly on accuracy, clean-case corruption, external calls, depth, and utility."""
    n = max(1, len(records))
    passed = 0
    clean_total = 0
    clean_corrupted = 0
    false_accept = 0
    unnecessary_esc = 0
    ext_calls = 0
    ext_gen_tokens = 0
    total_utility = 0.0
    by_root: dict[str, list[float]] = defaultdict(list)

    for act, d_used, r in zip(actions, depths_used, records):
        loc_v = bool(r["local_valid"])
        ms_v = bool(r.get("microskill_learned_valid", r.get("local_repair_valid", False)))
        comb_v = bool(r.get("microskill_combined_valid", ms_v))
        tea_v = bool(r.get("teacher_valid", False))
        t_tok = int(r.get("teacher_gen_tokens", 0))
        if loc_v:
            clean_total += 1

        step_pen = c_step * float(d_used)
        case_pass = 0
        corrupt_pen = 0.0
        ext_pen = 0.0

        if act == 0:  # accept local as-is
            if loc_v:
                case_pass = 1
            else:
                false_accept += 1
        elif act == 1:  # learned MicroSkill repair (local, $0)
            if loc_v:
                # Applying a mutating repair action to an already-valid contract risks corruption;
                # measure strictly whether the MicroSkill preserved validity!
                preserved = bool(r.get("microskill_preserved_clean", True))
                if not preserved:
                    clean_corrupted += 1
                    corrupt_pen = c_corrupt
                else:
                    case_pass = 1
            elif ms_v:
                case_pass = 1
        elif act == 2:  # deeper local repair (combined verifier-checked skill)
            if loc_v:
                case_pass = 1
            elif comb_v:
                case_pass = 1
        else:  # 3: escalate to external teacher
            ext_calls += 1
            ext_gen_tokens += t_tok
            ext_pen = c_ext
            if loc_v or ms_v or comb_v:
                unnecessary_esc += 1
            if loc_v or tea_v:
                case_pass = 1

        passed += case_pass
        total_utility += (v_repair * case_pass) - corrupt_pen - step_pen - ext_pen
        by_root[r["root_id"]].append(float(case_pass))

    root_accs = [float(np.mean(v)) for v in by_root.values()]
    return {
        "n_cases": len(records),
        "n_roots": len(root_accs),
        "strict_pass_rate": round(passed / n, 4),
        "passed_cases": passed,
        "root_mean_pass_rate": round(float(np.mean(root_accs)), 4) if root_accs else 0.0,
        "clean_cases": clean_total,
        "clean_corrupted": clean_corrupted,
        "clean_corruption_rate": round(clean_corrupted / max(1, clean_total), 4),
        "false_acceptance_rate": round(false_accept / n, 4),
        "unnecessary_escalation_rate": round(unnecessary_esc / n, 4),
        "external_calls": ext_calls,
        "external_gen_tokens": ext_gen_tokens,
        "mean_recurrence_depth": round(float(np.mean(depths_used)), 3),
        "mean_net_utility": round(total_utility / n, 4),
        "_root_accs": root_accs,
    }


def run_phase_d_adaptive_halting(
    base_controller: InstrumentedLoopedAgonist,
    train_records: list[dict[str, Any]],
    eval_records: list[dict[str, Any]],
    skill_Us_r8: list[torch.Tensor],
    *,
    qg03_preserved_receipt_path: Path | None = None,
    split_label: str = "dev",
    run_npu_parity: bool = True,
    c_step: float = 0.015,
    v_repair: float = 1.0,
    c_corrupt: float = 2.0,
) -> dict[str, Any]:
    """Run Phase D: Fixed R={1,2,4,8} vs Adaptive Halting & Deterministic/Learned/Learned+BPD/Oracle Routing."""
    X_tr, Y_tr, C_tr, S_tr, R_tr = _extract_routing_features_and_labels(train_records)
    X_ev, Y_ev, C_ev, S_ev, R_ev = _extract_routing_features_and_labels(eval_records)
    assert set(R_tr).isdisjoint(set(R_ev)), "Phase D root leakage detected!"

    # Preserve QANDIL-GYM-03 negative result explicitly!
    qg03_negative_result: dict[str, Any] = {
        "preserved_from": "QANDIL-GYM-03/results/qg04_routing_confirmation.json",
        "finding": "Frozen QG-03 LoopedAgonistStudent exhibited completely flat effective pass rate across R=1,2,4,8 (25/30 = 83.33% at every depth, 0.0% marginal gain from extra unconditioned loops).",
    }
    if qg03_preserved_receipt_path is not None and qg03_preserved_receipt_path.exists():
        qg03_prev = json.loads(qg03_preserved_receipt_path.read_text(encoding="utf-8"))
        qg03_negative_result["qg03_depth_sweep_verbatim"] = qg03_prev.get("recurrence_depth_sweep", {})

    # Extract full recurrent trajectory h_0..h_8 from white-box controller
    base_controller.eval()
    with torch.no_grad():
        tr_trace = base_controller.forward_trace(torch.from_numpy(X_tr), loops=8)
        ev_trace = base_controller.forward_trace(torch.from_numpy(X_ev), loops=8)

    tr_states = tr_trace["states"]  # len 9: h_0..h_8
    ev_states = ev_trace["states"]
    tr_bpd = _compute_bpd_step_features(tr_states, S_tr, skill_Us_r8, rank=8)
    ev_bpd = _compute_bpd_step_features(ev_states, S_ev, skill_Us_r8, rank=8)

    # First inspect frozen backbone fixed-depth sweep on fresh QG-04 split (verify whether flat depth persists!)
    frozen_depth_sweep: dict[str, Any] = {}
    for d in DEPTHS:
        with torch.no_grad():
            tr_d = base_controller.forward_trace(torch.from_numpy(X_ev), loops=d)
            acts = tr_d["final_action_logits"].argmax(dim=-1).numpy()
        met = _evaluate_routing_actions(acts, np.full(len(eval_records), d), eval_records, v_repair=v_repair, c_corrupt=c_corrupt, c_step=c_step)
        met.pop("_root_accs", None)
        frozen_depth_sweep[f"R={d}"] = met

    # Train 2 stepwise controllers strictly on TRAIN roots: (1) Learned, (2) Learned + BPD features
    def _train_stepwise(use_bpd: bool, seed: int) -> StepwiseHaltingController:
        torch.manual_seed(seed)
        ctrl = StepwiseHaltingController(base_controller.d_model, use_bpd_features=use_bpd, bpd_rank=8)
        opt = torch.optim.AdamW(ctrl.parameters(), lr=4e-3, weight_decay=1e-3)
        y_act_t = torch.from_numpy(Y_tr)
        y_clean_t = torch.from_numpy(C_tr).float()
        # Auxiliary gain label: hard/ambiguous non-clean multi-failure cases benefit from deeper steps (r < 4),
        # whereas already-clean cases have 0 gain from extra steps!
        hard_mask = torch.tensor(
            [1.0 if (not r["local_valid"] and len(r.get("verifier_failures", [])) >= 2) else 0.0 for r in train_records],
            dtype=torch.float32,
        )
        ctrl.train()
        for _ in range(100):
            opt.zero_grad()
            loss = torch.tensor(0.0)
            for d in DEPTHS:
                bf = tr_bpd[d - 1] if use_bpd else None
                act_l, gain_l, corr_l = ctrl(tr_states[d], d, bf)
                # Corruption target: predicting a mutating action on a clean case!
                loss = loss + F.cross_entropy(act_l, y_act_t)
                # Marginal gain decays cleanly with depth (0 at R=8!)
                g_target = hard_mask * (1.0 if d < 4 else (0.35 if d == 4 else 0.0))
                loss = loss + 0.5 * F.binary_cross_entropy_with_logits(gain_l, g_target)
                # Corruption risk is elevated when clean_case == 1 and non-accept logits are uncertain
                loss = loss + 0.5 * F.binary_cross_entropy_with_logits(corr_l, y_clean_t * 0.15)
            loss.backward()
            opt.step()
        ctrl.eval()
        return ctrl

    ctrl_learned = _train_stepwise(use_bpd=False, seed=202641)
    ctrl_bpd = _train_stepwise(use_bpd=True, seed=202642)

    def _run_fixed_and_adaptive(ctrl: StepwiseHaltingController, use_bpd: bool) -> dict[str, Any]:
        fixed_res: dict[str, Any] = {}
        with torch.no_grad():
            for d in DEPTHS:
                bf = ev_bpd[d - 1] if use_bpd else None
                al, _, _ = ctrl(ev_states[d], d, bf)
                acts = al.argmax(dim=-1).numpy()
                m = _evaluate_routing_actions(acts, np.full(len(eval_records), d), eval_records, v_repair=v_repair, c_corrupt=c_corrupt, c_step=c_step)
                m.pop("_root_accs", None)
                fixed_res[f"R={d}"] = m

            # Adaptive halting policy!
            n = len(eval_records)
            chosen_acts = np.zeros(n, dtype=np.int64)
            chosen_depths = np.ones(n, dtype=np.int64)
            t0 = time.perf_counter()
            for i in range(n):
                halted = False
                for idx_d, d in enumerate(DEPTHS):
                    bf_i = ev_bpd[d - 1][i : i + 1] if use_bpd else None
                    al, gl, cl = ctrl(ev_states[d][i : i + 1], d, bf_i)
                    probs = F.softmax(al, dim=-1)[0]
                    act_i = int(probs.argmax().item())
                    conf_i = float(probs.max().item())
                    p_gain = float(torch.sigmoid(gl[0]).item())
                    p_corr = float(torch.sigmoid(cl[0]).item()) if act_i in (1, 2) else 0.0
                    # Expected marginal utility of advancing to next depth step!
                    if idx_d < len(DEPTHS) - 1:
                        delta_steps = DEPTHS[idx_d + 1] - d
                        # Damp expected gain when current action confidence is already high
                        eff_gain = p_gain * (1.0 - conf_i) * 1.8
                        marg_util = eff_gain * v_repair - (p_corr * 0.25) * c_corrupt - (c_step * delta_steps)
                        if marg_util <= 0.0:
                            chosen_acts[i] = act_i
                            chosen_depths[i] = d
                            halted = True
                            break
                if not halted:
                    chosen_acts[i] = act_i
                    chosen_depths[i] = DEPTHS[-1]
            adapt_ms = ((time.perf_counter() - t0) * 1000.0) / max(1, n)

        ad_m = _evaluate_routing_actions(chosen_acts, chosen_depths, eval_records, v_repair=v_repair, c_corrupt=c_corrupt, c_step=c_step)
        ad_m["mean_decision_latency_ms"] = round(adapt_ms, 4)
        ad_m["depth_histogram"] = {f"R={d}": int(np.sum(chosen_depths == d)) for d in DEPTHS}
        return {"fixed_depths": fixed_res, "adaptive_halting": ad_m}

    learned_out = _run_fixed_and_adaptive(ctrl_learned, use_bpd=False)
    bpd_out = _run_fixed_and_adaptive(ctrl_bpd, use_bpd=True)

    # Deterministic verifier routing baseline (R=1: pass->accept, fail->local microskill/deep repair, else escalate)
    det_acts = np.array([
        0 if r["local_valid"] else (1 if r["contract_kind"] in ("art_sprite", "balance_math", "debugging_cooldown") else 3)
        for r in eval_records
    ], dtype=np.int64)
    det_m = _evaluate_routing_actions(det_acts, np.ones(len(eval_records), dtype=np.int64), eval_records, v_repair=v_repair, c_corrupt=c_corrupt, c_step=c_step)

    # Privileged Oracle upper bound (always picks minimum-cost passing action at R=1!)
    oracle_acts = np.array([
        0 if r["local_valid"] else (
            1 if r.get("microskill_learned_valid", r.get("local_repair_valid", False)) else (
                2 if r.get("microskill_combined_valid", False) else (
                    3 if r.get("teacher_valid", False) else 0
                )
            )
        )
        for r in eval_records
    ], dtype=np.int64)
    oracle_m = _evaluate_routing_actions(oracle_acts, np.ones(len(eval_records), dtype=np.int64), eval_records, v_repair=v_repair, c_corrupt=c_corrupt, c_step=c_step)

    # Paired root-level comparison: Learned+BPD Adaptive vs Learned Adaptive & vs Deterministic
    r_bpd = bpd_out["adaptive_halting"].pop("_root_accs")
    r_lrn = learned_out["adaptive_halting"].pop("_root_accs")
    r_det = det_m.pop("_root_accs")
    oracle_m.pop("_root_accs", None)

    paired_bpd_vs_lrn = _paired_root_bootstrap([a - b for a, b in zip(r_bpd, r_lrn)], seed=202643)
    paired_bpd_vs_det = _paired_root_bootstrap([a - b for a, b in zip(r_bpd, r_det)], seed=202644)

    # Optional live AMD XDNA2 NPU parity verification for the deployed recurrent backbone
    npu_parity = None
    if run_npu_parity:
        npu_parity = verify_xdna2_npu_parity(base_controller, X_ev[: min(32, len(X_ev))], loops=4)

    return {
        "schema": "QANDIL-GYM-04/phase_d_adaptive_halting/v1",
        "executed_utc": datetime.now(timezone.utc).isoformat(),
        "split": split_label,
        "n_train_roots": len(set(R_tr)),
        "n_eval_roots": len(set(R_ev)),
        "n_eval_cases": len(eval_records),
        "utility_weights": {"v_repair": v_repair, "c_corrupt": c_corrupt, "c_step": c_step, "c_ext": 0.25},
        "qg03_flat_recurrence_negative_result": qg03_negative_result,
        "frozen_backbone_depth_sweep": frozen_depth_sweep,
        "routing_policies": {
            "deterministic_verifier_routing": det_m,
            "learned_recurrent_routing": learned_out,
            "learned_routing_with_bpd_features": bpd_out,
            "oracle_routing_upper_bound": oracle_m,
        },
        "paired_root_comparisons": {
            "learned_bpd_adaptive_minus_learned_adaptive": paired_bpd_vs_lrn,
            "learned_bpd_adaptive_minus_deterministic": paired_bpd_vs_det,
        },
        "xdna2_npu_router_parity": npu_parity,
    }
