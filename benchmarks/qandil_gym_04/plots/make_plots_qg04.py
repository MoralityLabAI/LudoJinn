"""Generate 4 Publication-Grade Matplotlib Figures for QANDIL-GYM-04."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

GYM04 = Path(__file__).resolve().parent.parent
RESULTS = GYM04 / "results"
RECEIPTS = GYM04 / "receipts"
REPORTS = GYM04 / "reports"


def _style():
    plt.rcParams.update({
        "figure.facecolor": "#0d1628",
        "axes.facecolor": "#121f38",
        "axes.edgecolor": "#4a638a",
        "axes.labelcolor": "#f2e9d8",
        "text.color": "#f2e9d8",
        "xtick.color": "#d6e0f0",
        "ytick.color": "#d6e0f0",
        "grid.color": "#263a5e",
        "grid.linestyle": "--",
        "grid.alpha": 0.6,
        "font.size": 10,
    })


def plot_microskill_scaling() -> Path:
    _style()
    pb = json.loads((RESULTS / "phase_b_microskill_zoo.json").read_text(encoding="utf-8"))
    budgets = ["1K", "4K", "8K", "16K", "29K", "64K"]
    params = [pb["budget_sweep"][b]["params_per_module"] / 1000.0 for b in budgets]
    sh_rep = [pb["budget_sweep"][b]["shared_adapter"]["strict_repair_success"] * 100.0 for b in budgets]
    cp_rep = [pb["budget_sweep"][b]["compositional_specialized"]["strict_repair_success"] * 100.0 for b in budgets]
    sh_ex = [pb["budget_sweep"][b]["shared_adapter"]["operator_exact_match"] * 100.0 for b in budgets]
    cp_ex = [pb["budget_sweep"][b]["compositional_specialized"]["operator_exact_match"] * 100.0 for b in budgets]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=160)
    ax1.plot(params, cp_rep, "o-", color="#5ce1e6", lw=2.5, ms=7, label="Compositional Specialized Zoo")
    ax1.plot(params, sh_rep, "s--", color="#f5a623", lw=2.2, ms=6, label="Shared Monolithic Adapter")
    ax1.axhline(100.0, color="#7ed321", ls=":", lw=1.4, label="Deterministic Constructive Ceiling (100%)")
    ax1.axhline(0.0, color="#ff6b6b", ls=":", lw=1.4, label="Untrained 16K Control (0%)")
    ax1.set_xscale("log")
    ax1.set_xticks(params)
    ax1.set_xticklabels(budgets)
    ax1.set_ylim(-5, 110)
    ax1.set_xlabel("Parameters per Module")
    ax1.set_ylabel("Strict Repair Success (%)")
    ax1.set_title("Phase B: MicroSkill Repair Scaling (0% Clean Corruption)")
    ax1.grid(True)
    ax1.legend(loc="lower right", fontsize=8.5, facecolor="#0d1628", edgecolor="#4a638a")

    ax2.plot(params, cp_ex, "o-", color="#5ce1e6", lw=2.5, ms=7, label="Compositional Specialized")
    ax2.plot(params, sh_ex, "s--", color="#f5a623", lw=2.2, ms=6, label="Shared Monolithic")
    ax2.set_xscale("log")
    ax2.set_xticks(params)
    ax2.set_xticklabels(budgets)
    ax2.set_ylim(20, 108)
    ax2.set_xlabel("Parameters per Module")
    ax2.set_ylabel("Exact Atomic Operator Match (%)")
    ax2.set_title("Exact Operator-Set Prediction (Dev 16 Roots)")
    ax2.grid(True)
    ax2.legend(loc="lower right", fontsize=8.5, facecolor="#0d1628", edgecolor="#4a638a")

    fig.tight_layout()
    out = REPORTS / "microskill_param_scaling.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_bpd_rank_geometry() -> Path:
    _style()
    pc = json.loads((RESULTS / "phase_c_bpd_geometry_confirmation.json").read_text(encoding="utf-8"))
    ranks = [1, 2, 4, 8, 16, 32]
    sham = pc["sham_baseline"]["overall_acc"] * 100.0
    uk = [pc["rank_sweep"][f"rank_{r}"]["skill_conditioned_U_k"]["overall_acc"] * 100.0 for r in ranks]
    bpd = [pc["rank_sweep"][f"rank_{r}"]["bpd_weight_svd"]["overall_acc"] * 100.0 for r in ranks]
    pca = [pc["rank_sweep"][f"rank_{r}"]["pca_activation_svd"]["overall_acc"] * 100.0 for r in ranks]
    r_nm = [pc["rank_sweep"][f"rank_{r}"]["random_matched_rank_norm_matched"]["overall_acc"] * 100.0 for r in ranks]
    shuf = [pc["rank_sweep"][f"rank_{r}"]["shuffled_donor_control"]["overall_acc"] * 100.0 for r in ranks]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.7), dpi=160)
    ax1.plot(ranks, uk, "o-", color="#5ce1e6", lw=2.5, ms=7, label="Skill-Conditioned $U_k$")
    ax1.plot(ranks, pca, "^-", color="#a78bfa", lw=2.0, ms=6, label="Activation PCA/SVD")
    ax1.plot(ranks, bpd, "d-", color="#f5a623", lw=2.0, ms=6, label="BPD Weight SVD")
    ax1.plot(ranks, r_nm, "s--", color="#ff6b6b", lw=1.9, ms=6, label="Norm-Matched Random $U_{rand}$")
    ax1.plot(ranks, shuf, "x:", color="#94a3b8", lw=1.6, ms=6, label="Shuffled Donor")
    ax1.axhline(sham, color="#7ed321", ls="--", lw=1.4, label=f"Sham Baseline ({sham:.1f}%)")
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(ranks)
    ax1.set_xticklabels([str(r) for r in ranks])
    ax1.set_xlabel("Subspace Rank $k$")
    ax1.set_ylabel("Held-Out Decision Accuracy (%)")
    ax1.set_title("Phase C: Causal Subspace Patching (64 Sealed Roots)")
    ax1.grid(True)
    ax1.legend(loc="best", fontsize=8, facecolor="#0d1628", edgecolor="#4a638a")

    ru = pc["recurrent_update_module_comparison"]
    sk_m = ru["bpd_skill_conditioned_update_module"]
    or_m = ru["equal_param_ordinary_adapter"]
    labels = ["Overall Acc", "Repair Success", "Clean Preserved"]
    v_sk = [sk_m["overall_acc"] * 100, sk_m["repair_success"] * 100, (1.0 - sk_m["clean_corruption_rate"]) * 100]
    v_or = [or_m["overall_acc"] * 100, or_m["repair_success"] * 100, (1.0 - or_m["clean_corruption_rate"]) * 100]
    x = np.arange(len(labels))
    w = 0.35
    ax2.bar(x - w / 2, v_sk, w, color="#5ce1e6", label=f"BPD Update $U_k f_k$ ({sk_m['adapter_core_params']:,}p)")
    ax2.bar(x + w / 2, v_or, w, color="#f5a623", label=f"Equal-Param Ordinary ({or_m['adapter_core_params']:,}p)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylim(0, 112)
    ax2.set_ylabel("Score (%)")
    ax2.set_title("Recurrent Skill Update vs Equal-Param Ordinary Adapter")
    ax2.grid(True, axis="y")
    ax2.legend(loc="lower right", fontsize=8.5, facecolor="#0d1628", edgecolor="#4a638a")
    for xi, a, b in zip(x, v_sk, v_or):
        ax2.text(xi - w / 2, a + 1.5, f"{a:.1f}%", ha="center", fontsize=8.5)
        ax2.text(xi + w / 2, b + 1.5, f"{b:.1f}%", ha="center", fontsize=8.5)

    fig.tight_layout()
    out = REPORTS / "bpd_rank_geometry.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_adaptive_halting() -> Path:
    _style()
    pd = json.loads((RESULTS / "phase_d_adaptive_halting_confirmation.json").read_text(encoding="utf-8"))
    depths = [1, 2, 4, 8]
    frz = [pd["frozen_backbone_depth_sweep"][f"R={d}"]["strict_pass_rate"] * 100.0 for d in depths]
    lrn = pd["routing_policies"]["learned_recurrent_routing"]
    bpd = pd["routing_policies"]["learned_routing_with_bpd_features"]
    lrn_fx = [lrn["fixed_depths"][f"R={d}"]["strict_pass_rate"] * 100.0 for d in depths]
    bpd_fx = [bpd["fixed_depths"][f"R={d}"]["strict_pass_rate"] * 100.0 for d in depths]
    lrn_ad = lrn["adaptive_halting"]
    bpd_ad = bpd["adaptive_halting"]
    det_m = pd["routing_policies"]["deterministic_verifier_routing"]
    ora_m = pd["routing_policies"]["oracle_routing_upper_bound"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=160)
    ax1.plot(depths, bpd_fx, "o-", color="#5ce1e6", lw=2.3, label="Learned + BPD Fixed $R$")
    ax1.plot(depths, lrn_fx, "s--", color="#f5a623", lw=2.0, label="Learned Fixed $R$")
    ax1.plot(depths, frz, "^:", color="#ff6b6b", lw=1.9, label="Frozen QG-03 Backbone (Flat Depth)")
    ax1.scatter([bpd_ad["mean_recurrence_depth"]], [bpd_ad["strict_pass_rate"] * 100], s=140, marker="*", color="#7ed321", zorder=6, label=f"Learned+BPD Adaptive ($\\bar{{R}}={bpd_ad['mean_recurrence_depth']:.2f}$)")
    ax1.scatter([lrn_ad["mean_recurrence_depth"]], [lrn_ad["strict_pass_rate"] * 100], s=110, marker="P", color="#facc15", zorder=6, label=f"Learned Adaptive ($\\bar{{R}}={lrn_ad['mean_recurrence_depth']:.2f}$)")
    ax1.set_xticks(depths)
    ax1.set_xlabel("Recurrence Depth $R$")
    ax1.set_ylabel("Strict Pass Rate (%)")
    ax1.set_title("Phase D: Fixed Recurrence vs Utility Adaptive Halting")
    ax1.grid(True)
    ax1.legend(loc="lower right", fontsize=8, facecolor="#0d1628", edgecolor="#4a638a")

    pol_names = ["Det.\nVerifier", "Learned\nAdaptive", "Learned+BPD\nAdaptive", "Oracle\nUpper"]
    pol_vals = [
        det_m["mean_net_utility"],
        lrn_ad["mean_net_utility"],
        bpd_ad["mean_net_utility"],
        ora_m["mean_net_utility"],
    ]
    colors = ["#94a3b8", "#f5a623", "#5ce1e6", "#7ed321"]
    bars = ax2.bar(pol_names, pol_vals, color=colors, width=0.55)
    ax2.set_ylabel("Mean Net Routing Utility")
    ax2.set_title("Utility-Aware Routing Comparison (64 Sealed Roots)")
    ax2.grid(True, axis="y")
    for b, v in zip(bars, pol_vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", fontsize=9)

    fig.tight_layout()
    out = REPORTS / "adaptive_halting_pareto.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_compactification_frontier() -> Path:
    _style()
    pe = json.loads((RESULTS / "phase_e_arms_confirmation.json").read_text(encoding="utf-8"))
    fr = pe["compactification_frontier"]
    budgets = [f["external_budget_pct"] for f in fr]
    acc = [f["strict_pass_rate"] * 100.0 for f in fr]
    a_acc = pe["arms"]["A_inky_alone"]["strict_pass_rate"] * 100.0
    c_acc = pe["arms"]["C_bonsai_lora_local"]["strict_pass_rate"] * 100.0
    h_prev = pe["arms"]["H_prev_qg03_pocket_goblin"]["strict_pass_rate"] * 100.0
    h_lrn = pe["arms"]["H_learned_microskill_16K"]["strict_pass_rate"] * 100.0
    h_comb = pe["arms"]["H_combined_cloud_disabled"]["strict_pass_rate"] * 100.0

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.7), dpi=160)
    ax1.plot(budgets, acc, "o-", color="#5ce1e6", lw=2.6, ms=7, label="QG-04 Compactification Frontier")
    ax1.axhline(a_acc, color="#f5a623", ls="--", lw=1.6, label=f"Arm A: Free Inkling-2-Mini ({a_acc:.1f}%)")
    ax1.scatter([0], [h_comb], s=140, marker="*", color="#7ed321", zorder=6, label=f"QG-04 Cloud-OFF Combined ({h_comb:.1f}%)")
    ax1.scatter([0], [h_lrn], s=95, marker="D", color="#a78bfa", zorder=6, label=f"QG-04 Pure Learned 16K MS ({h_lrn:.1f}%)")
    ax1.scatter([0], [h_prev], s=85, marker="s", color="#fb923c", zorder=5, label=f"QG-03 Cloud-OFF Pocket Goblin ({h_prev:.1f}%)")
    ax1.scatter([0], [c_acc], s=75, marker="x", color="#ff6b6b", zorder=5, label=f"Arm C: Bonsai arm_6 Raw ({c_acc:.1f}%)")
    ax1.invert_xaxis()
    ax1.set_xticks(budgets)
    ax1.set_xticklabels([f"{b}%" for b in budgets])
    ax1.set_ylim(max(0, min(c_acc, h_prev) - 12), 105)
    ax1.set_xlabel("External Teacher Token Budget (% of Arm A)")
    ax1.set_ylabel("Strict Contract Accuracy (%)")
    ax1.set_title("Phase E: Capability Compactification Frontier (64 Sealed Roots)")
    ax1.grid(True)
    ax1.legend(loc="lower left", fontsize=7.8, facecolor="#0d1628", edgecolor="#4a638a")

    # Right panel: IID (48 roots) vs Unseen Composition (16 roots) arm comparison!
    arm_keys = ["A_inky_alone", "C_bonsai_lora_local", "H_prev_qg03_pocket_goblin", "H_learned_microskill_16K", "H_combined_cloud_disabled"]
    arm_lbls = ["Arm A\n(Inky)", "Arm C\n(Bonsai)", "H_prev\n(QG-03)", "H_learned\n(16K MS)", "H_comb\n(Cloud-OFF)"]
    iid_v = [pe["arms"][k]["iid_pass_rate"] * 100.0 for k in arm_keys]
    ood_v = [pe["arms"][k]["unseen_composition_pass_rate"] * 100.0 for k in arm_keys]
    x = np.arange(len(arm_keys))
    w = 0.36
    ax2.bar(x - w / 2, iid_v, w, color="#5ce1e6", label="IID (48 Sealed Roots)")
    ax2.bar(x + w / 2, ood_v, w, color="#f5a623", label="Unseen Composition (16 Sealed Roots)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(arm_lbls, fontsize=8.5)
    ax2.set_ylim(0, 114)
    ax2.set_ylabel("Strict Pass Rate (%)")
    ax2.set_title("IID vs Unseen-Composition Generalization")
    ax2.grid(True, axis="y")
    ax2.legend(loc="lower right", fontsize=8.5, facecolor="#0d1628", edgecolor="#4a638a")
    for xi, iv, ov in zip(x, iid_v, ood_v):
        ax2.text(xi - w / 2, iv + 1.5, f"{iv:.0f}%", ha="center", fontsize=8)
        ax2.text(xi + w / 2, ov + 1.5, f"{ov:.0f}%", ha="center", fontsize=8)

    fig.tight_layout()
    out = REPORTS / "compactification_frontier_qg04.png"
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def main() -> int:
    REPORTS.mkdir(parents=True, exist_ok=True)
    outs = [
        plot_microskill_scaling(),
        plot_bpd_rank_geometry(),
        plot_adaptive_halting(),
        plot_compactification_frontier(),
    ]
    for p in outs:
        print(f"Generated plot: {p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
