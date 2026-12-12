"""Generate clean publication-grade figures for LUDO-OMNI-01 directly from verified JSON receipts."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ARM_LABELS = {
    "text_only": "A: Text-Only",
    "image_only": "B: Image-Only",
    "fused_spatial": "C: Fused Spatial",
    "fused_wemm": "D: Fused + WeMM",
    "fused_wemm_shuffled": "E: Shuffled WeMM",
}


def make_all_plots(receipts_dir: Path, figures_dir: Path) -> list[str]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    dev_p = receipts_dir / "phase1b_dev_summary.json"
    conf_p = receipts_dir / "phase1b_confirm_final.json"
    bpd_p = receipts_dir / "phase2a_bpd_recurrent.json"
    theta_p = receipts_dir / "phase2b_theta200m.json"
    wemm_p = receipts_dir / "phase1a_wemm09b_cache.json"
    smoke32_p = receipts_dir / "phase3_lowmem_smoke32.json"

    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})

    # Fig 1: Modality Ablations (Sealed Confirm Accuracy, Complementary Visual vs Matched Info, Closed-Loop Rollout Score)
    if conf_p.exists():
        conf = json.loads(conf_p.read_text(encoding="utf-8"))
        arms = list(ARM_LABELS.keys())
        labels = [ARM_LABELS[a] for a in arms]
        x = np.arange(len(arms))

        fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

        # Panel 1: Sealed confirm overall legal action accuracy + std across seeds
        accs = [conf["summary_by_arm"][a]["legal_action_acc_mean"] for a in arms]
        stds = [conf["summary_by_arm"][a]["legal_action_acc_std"] for a in arms]
        colors = ["#64748b", "#0ea5e9", "#2563eb", "#16a34a", "#f59e0b"]
        axes[0].bar(x, accs, yerr=stds, capsize=4, color=colors, edgecolor="#0f172a", linewidth=0.8)
        f_heur = conf["arm_f_controls"]["F_scripted_heuristic"]["transitions"]["legal_action_acc"]
        f_frz = conf["arm_f_controls"]["F_frozen_basil"]["transitions"]["legal_action_acc"]
        axes[0].axhline(f_heur, color="#dc2626", linestyle="--", linewidth=1.2, label=f"F: Heuristic ({f_heur:.3f})")
        axes[0].axhline(f_frz, color="#7c3aed", linestyle=":", linewidth=1.2, label=f"F: Frozen Basil ({f_frz:.3f})")
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(labels, rotation=22, ha="right")
        axes[0].set_ylim(0.0, 1.05)
        axes[0].set_ylabel("Acceptable Legal Action Acc")
        axes[0].set_title("Sealed Confirm: Overall Policy Accuracy")
        axes[0].legend(fontsize=8, loc="lower right")

        # Panel 2: Matched-Info vs Complementary-Visual regime breakdown
        w = 0.36
        mi = [conf["summary_by_arm"][a]["matched_info_acc_mean"] for a in arms]
        cv = [conf["summary_by_arm"][a]["complementary_visual_acc_mean"] for a in arms]
        axes[1].bar(x - w / 2, mi, width=w, label="Matched-Info", color="#94a3b8", edgecolor="#0f172a")
        axes[1].bar(x + w / 2, cv, width=w, label="Complementary-Visual", color="#0284c7", edgecolor="#0f172a")
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(labels, rotation=22, ha="right")
        axes[1].set_ylim(0.0, 1.05)
        axes[1].set_ylabel("Acceptable Legal Action Acc")
        axes[1].set_title("Regime Split: Matched vs Visual-Complementary")
        axes[1].legend(fontsize=8)

        # Panel 3: Closed-Loop Whole-Episode Mean Score (32 sealed episodes)
        sc = [conf["summary_by_arm"][a]["rollout_score_mean"] for a in arms]
        axes[2].bar(x, sc, color=colors, edgecolor="#0f172a", linewidth=0.8)
        f_opt_sc = conf["arm_f_controls"]["F_scripted_pomdp_ceiling"]["rollouts"]["mean_episode_score"]
        f_heur_sc = conf["arm_f_controls"]["F_scripted_heuristic"]["rollouts"]["mean_episode_score"]
        axes[2].axhline(f_opt_sc, color="#15803d", linestyle="--", linewidth=1.2, label=f"POMDP Ceiling ({f_opt_sc:.2f})")
        axes[2].axhline(f_heur_sc, color="#dc2626", linestyle=":", linewidth=1.2, label=f"Heuristic ({f_heur_sc:.2f})")
        axes[2].set_xticks(x)
        axes[2].set_xticklabels(labels, rotation=22, ha="right")
        axes[2].set_ylabel("Mean Episode Score")
        axes[2].set_title("Sealed Confirm: Closed-Loop Rollout Score")
        axes[2].legend(fontsize=8, loc="center right")

        fig.suptitle("LUDO-OMNI-01 — Matched-Budget Basil-1B Modality Ablations (3 Seeds, Sealed Confirm)", fontweight="bold")
        fig.tight_layout()
        out1 = figures_dir / "fig1_modality_ablations.png"
        fig.savefig(out1, dpi=160)
        plt.close(fig)
        saved.append(out1.name)

        # Fig 2: Perturbation Robustness Breakdown
        p_bd = conf["perturbation_breakdown_by_arm"]
        pkinds = sorted(next(iter(p_bd.values())).keys())
        mat = np.array([[p_bd[a][pk]["legal_action_acc_mean"] for pk in pkinds] for a in arms])
        fig, ax = plt.subplots(figsize=(9.5, 4.4))
        im = ax.imshow(mat, cmap="YlGnBu", vmin=0.3, vmax=1.0, aspect="auto")
        ax.set_xticks(np.arange(len(pkinds)))
        ax.set_xticklabels(pkinds, rotation=20, ha="right")
        ax.set_yticks(np.arange(len(arms)))
        ax.set_yticklabels(labels)
        for i in range(len(arms)):
            for j in range(len(pkinds)):
                ax.text(j, i, f"{mat[i, j]:.3f}", ha="center", va="center", color="#0f172a" if mat[i, j] < 0.72 else "#ffffff", fontweight="bold")
        fig.colorbar(im, ax=ax, label="Acceptable Legal Action Accuracy")
        ax.set_title("LUDO-OMNI-01 — Sealed Confirm Perturbation Suite (160 Transitions)")
        fig.tight_layout()
        out2 = figures_dir / "fig2_perturbations.png"
        fig.savefig(out2, dpi=160)
        plt.close(fig)
        saved.append(out2.name)

    # Fig 3: Recurrent BPD Loop Dynamics + Interventions & Anchored Theta-200M
    if bpd_p.exists() and theta_p.exists():
        bpd = json.loads(bpd_p.read_text(encoding="utf-8"))
        theta = json.loads(theta_p.read_text(encoding="utf-8"))
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

        # Left: Per-loop accuracy & KL on dev/confirm
        loops = np.arange(bpd["n_loops"])
        dev_acc = [x["legal_action_acc"] for x in bpd["loop_dynamics"]["dev"]["per_loop_eval"]]
        conf_acc = [x["legal_action_acc"] for x in bpd["loop_dynamics"]["confirm"]["per_loop_eval"]]
        axes[0].plot(loops, dev_acc, "o-", color="#2563eb", linewidth=2, label="Dev Acc")
        axes[0].plot(loops, conf_acc, "s--", color="#16a34a", linewidth=2, label="Confirm Acc")
        axes[0].set_xticks(loops)
        axes[0].set_xticklabels([f"Loop {r}" for r in loops])
        axes[0].set_ylabel("Acceptable Legal Action Acc")
        axes[0].set_title("Basil-1B Recurrent Loop Dynamics")
        axes[0].legend(fontsize=8)

        # Middle: BPD vs Shuffled BPD vs PCA held-out confirm repair & protected retention
        m_keys = ["causal_bpd", "shuffled_bpd", "pca"]
        m_lbls = ["Causal BPD", "Shuffled BPD", "PCA (r=16)"]
        mx = np.arange(len(m_keys))
        rep = [bpd["interventions"][k]["confirm"]["repair_success_rate"] for k in m_keys]
        prot = [bpd["interventions"][k]["confirm"]["protected_retention_rate"] for k in m_keys]
        w = 0.35
        axes[1].bar(mx - w / 2, rep, width=w, label="Repair Success", color="#16a34a", edgecolor="#0f172a")
        axes[1].bar(mx + w / 2, prot, width=w, label="Protected Retention", color="#3b82f6", edgecolor="#0f172a")
        for i in range(len(m_keys)):
            axes[1].text(mx[i] - w / 2, rep[i] + 0.025, f"{rep[i]:.2f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
            axes[1].text(mx[i] + w / 2, prot[i] + 0.025, f"{prot[i]:.3f}", ha="center", va="bottom", fontsize=8)
        axes[1].set_xticks(mx)
        axes[1].set_xticklabels(m_lbls)
        axes[1].set_ylim(0.0, 1.28)
        axes[1].set_ylabel("Rate")
        axes[1].set_title("Loop-2 Intervention (Sealed Confirm)")
        axes[1].legend(fontsize=8, loc="upper left")

        # Right: Anchored Theta-200M vs PCA vs Dense LoRA matched 64-step adaptation
        mc = theta["matched_64step_comparison"]
        t_keys = ["zero_delta_start", "anchored_theta_200m", "rank8_pca_subspace", "rank8_dense_lora"]
        t_lbls = ["Zero Delta", "Theta-200M", "Rank-8 PCA", "Dense LoRA"]
        tx = np.arange(len(t_keys))
        t_acc = [mc[k]["confirm"]["legal_action_acc"] for k in t_keys]
        axes[2].bar(tx, t_acc, color=["#94a3b8", "#f59e0b", "#0ea5e9", "#16a34a"], edgecolor="#0f172a")
        axes[2].set_xticks(tx)
        axes[2].set_xticklabels(t_lbls, rotation=18, ha="right")
        axes[2].set_ylim(max(0.0, min(t_acc) - 0.1), min(1.05, max(t_acc) + 0.08))
        axes[2].set_ylabel("Sealed Confirm Acc")
        axes[2].set_title("Layer-4 Adaptation (64 Matched Steps)")

        fig.suptitle("LUDO-OMNI-01 — Phase 2: Recurrent BPD Interventions & Anchored Theta-200M", fontweight="bold")
        fig.tight_layout()
        out3 = figures_dir / "fig3_bpd_and_theta.png"
        fig.savefig(out3, dpi=160)
        plt.close(fig)
        saved.append(out3.name)

    # Fig 4: VRAM & 3050 Low-Memory Feasibility Profile
    if wemm_p.exists() and dev_p.exists() and smoke32_p.exists():
        wemm = json.loads(wemm_p.read_text(encoding="utf-8"))
        dev = json.loads(dev_p.read_text(encoding="utf-8"))
        sm32 = json.loads(smoke32_p.read_text(encoding="utf-8"))

        stages = ["WeMM-0.9B\nEncode", "Basil-1B BF16\nTrain (D)", "Basil-1B 4-bit\n3050 Smoke"]
        alloc = [
            wemm["peak_vram_allocated_gib"],
            dev["summary_by_arm"]["fused_wemm"]["peak_vram_allocated_gib_max"],
            sm32["peak_vram_allocated_gib"],
        ]
        res = [
            wemm["peak_vram_reserved_gib"],
            max(r["peak_vram_reserved_gib"] for r in dev["runs"]["fused_wemm"]),
            sm32["peak_vram_reserved_gib"],
        ]
        x = np.arange(len(stages))
        w = 0.34
        fig, ax = plt.subplots(figsize=(8.0, 4.4))
        ax.bar(x - w / 2, alloc, width=w, label="Peak Allocated VRAM (GiB)", color="#2563eb", edgecolor="#0f172a")
        ax.bar(x + w / 2, res, width=w, label="Peak Reserved VRAM (GiB)", color="#93c5fd", edgecolor="#0f172a")
        ax.axhline(3.2, color="#16a34a", linestyle="--", linewidth=1.4, label="RTX 3050 Target Ceiling (3.2 GiB)")
        for i in range(len(stages)):
            ax.text(x[i] - w / 2, alloc[i] + 0.08, f"{alloc[i]:.2f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
            ax.text(x[i] + w / 2, res[i] + 0.08, f"{res[i]:.2f}", ha="center", va="bottom", fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels(stages)
        ax.set_ylabel("VRAM (GiB)")
        ax.set_ylim(0, 4.4)
        ax.set_title("LUDO-OMNI-01 — Measured Peak VRAM (All Runs << 14 GiB 5080 Ceiling)")
        ax.legend(fontsize=8, loc="upper right")
        fig.tight_layout()
        out4 = figures_dir / "fig4_vram_profile.png"
        fig.savefig(out4, dpi=160)
        plt.close(fig)
        saved.append(out4.name)

    return saved


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--receipts-dir", type=Path, required=True)
    ap.add_argument("--figures-dir", type=Path, required=True)
    args = ap.parse_args()
    saved = make_all_plots(args.receipts_dir, args.figures_dir)
    print("PLOTS_GENERATED:", saved, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
