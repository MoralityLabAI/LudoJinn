"""Run Phase A (Residual Failure Analysis + Sprite/Math MicroSkill Pilot) & Phase B (MicroSkill Zoo 1K-64K + XDNA2 NPU Parity + DataGoblin Export)."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
GYM04 = Path(__file__).resolve().parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmarks.qandil_gym_03.cli import _load_split_tasks as _load_qg03_tasks
from benchmarks.qandil_gym_04.datagoblin_export.export_handoff import export_datagoblin_skill_handoff
from benchmarks.qandil_gym_04.microskills.npu_microskill import benchmark_microskill_on_xdna2_npu
from benchmarks.qandil_gym_04.microskills.zoo import (
    build_synthetic_skill_samples,
    run_phase_a_pilot,
    train_and_benchmark_microskill_zoo,
    _vectorize_samples,
)

SCRATCH = Path(os.environ.get("QANDIL_SCRATCH_DIR", "scratch"))


def main() -> int:
    (GYM04 / "receipts").mkdir(parents=True, exist_ok=True)
    (GYM04 / "results").mkdir(parents=True, exist_ok=True)

    # 1. Pre-campaign billing receipt
    bill_src = Path(os.environ.get("QANDIL_BILLING_AUDIT_JSON", "ledger/tinker_account_audit.json"))
    if bill_src.exists():
        b = json.loads(bill_src.read_text(encoding="utf-8"))
        b["audit_phase"] = "pre_campaign_qg04"
        b["captured_utc"] = datetime.now(timezone.utc).isoformat()
        (GYM04 / "receipts" / "billing_pre.json").write_text(json.dumps(b, indent=2) + "\n", encoding="utf-8")

    # 2. Load QG-03 diagnostic confirmation records & tasks (diagnostic ONLY!)
    qg03_arms = json.loads((REPO / "benchmarks/qandil_gym_03/results/arms_confirmation.json").read_text(encoding="utf-8"))
    qg03_conf_recs = json.loads((SCRATCH / "qg03_confirm_records.json").read_text(encoding="utf-8"))
    qg03_conf_tasks = {t["root_id"]: t for t in _load_qg03_tasks("confirmation", custody_file=SCRATCH / "qandil_gym_03_sealed_custody.json")}

    # Load fresh QG-04 train (64 roots) and dev (16 roots) tasks
    train_tasks = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((GYM04 / "tasks" / "train").glob("*.json"))]
    dev_tasks = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((GYM04 / "tasks" / "dev").glob("*.json"))]

    # 3. Phase A: Reproduce QG-03 Arms A/F/G/H + Sprite/Math Pilot on the 4 Residual Failures
    phase_a_pilot = run_phase_a_pilot(qg03_conf_recs, qg03_conf_tasks, train_tasks)
    phase_a_receipt = {
        "schema": "QANDIL-GYM-04/phase_a_residual_analysis/v1",
        "executed_utc": datetime.now(timezone.utc).isoformat(),
        "reproduced_qg03_arms": {
            k: {
                "capability_pass_rate": qg03_arms["arms"][k]["capability_pass_rate"],
                "passed_cases": qg03_arms["arms"][k]["passed_cases"],
                "total_cases": qg03_arms["arms"][k]["total_cases"],
                "retention_eta_vs_A": qg03_arms["arms"][k]["retention_eta_vs_A"],
                "ext_gen_token_reduction_rho": qg03_arms["arms"][k]["ext_gen_token_reduction_rho"],
                "external_gen_tokens": qg03_arms["arms"][k]["external_gen_tokens"],
            }
            for k in ("A_inky_alone", "F_hybrid_distilled_pocket_goblin", "G_hybrid_bpd_causal_repair", "H_fully_local_cloud_disabled")
        },
        "residual_failure_summary": {
            "count": phase_a_pilot["residual_failures_analyzed"],
            "root_causes": [
                "art_sprite: off-by-1 row widths (11 vs 12 chars), missing required palette keys (T/G/S), ink density < 0.25",
                "balance_math: exact integer exponentiation slips in 1-(1-p)^n (169/512 vs 387/512; 621/625 vs 369/625), missing denominator in EV, and insufficient weapon_dmg",
            ],
        },
        "pilot": phase_a_pilot,
    }
    (GYM04 / "receipts" / "phase_a_residual_analysis.json").write_text(json.dumps(phase_a_receipt, indent=2) + "\n", encoding="utf-8")
    (GYM04 / "results" / "phase_a_sprite_math_pilot.json").write_text(json.dumps(phase_a_pilot, indent=2) + "\n", encoding="utf-8")
    print(
        f"[Phase A Pilot] residual={phase_a_pilot['residual_failures_analyzed']} | "
        f"learned_recovered={phase_a_pilot['learned_microskill_recovered']}/4 | "
        f"deterministic_recovered={phase_a_pilot['deterministic_constructive_recovered']}/4 | "
        f"clean_corrupted={phase_a_pilot['clean_cases_corrupted']}/{phase_a_pilot['clean_diagnostic_cases_checked']}",
        flush=True,
    )
    for row in phase_a_pilot["cases"]:
        print("  ", row["case_id"], "ops=", row["learned_predicted_ops"], "learned_ok=", row["learned_microskill_passed"], "det_ok=", row["deterministic_constructive_passed"], flush=True)

    # 4. Phase B: Full MicroSkill Adapter Zoo (1K, 4K, 8K, 16K, 29K, 64K) on fresh 64 train -> 16 dev roots
    ckpt_dir = SCRATCH / "qandil_gym_04_checkpoints" / "microskills"
    artifacts, phase_b = train_and_benchmark_microskill_zoo(train_tasks, dev_tasks, save_dir=ckpt_dir)
    (GYM04 / "results" / "phase_b_microskill_zoo.json").write_text(json.dumps(phase_b, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Phase B Zoo] router_acc={phase_b['compositional_router_accuracy']} (params={phase_b['compositional_router_params']})", flush=True)
    for bn, row in phase_b["budget_sweep"].items():
        sh = row["shared_adapter"]
        cp = row["compositional_specialized"]
        print(
            f"  {bn:3s} ({row['params_per_module']:5d}p, {row['memory_kb_fp32']:5.1f}KB) | "
            f"shared: rep={sh['strict_repair_success']:.1%} corr={sh['clean_case_corruption_rate']:.1%} lat={sh['mean_latency_ms']:.3f}ms | "
            f"comp: rep={cp['strict_repair_success']:.1%} corr={cp['clean_case_corruption_rate']:.1%} lat={cp['mean_latency_ms']:.3f}ms",
            flush=True,
        )
    print("  Controls:", phase_b["controls"], flush=True)

    # 5. Phase G Preview: Live AMD XDNA2 NPU MicroSkill Parity Benchmark (16K & 29K!)
    dev_samples = build_synthetic_skill_samples(dev_tasks, seed=202604 + 100)
    X_dev, _, _ = _vectorize_samples(dev_samples)
    npu_16k = benchmark_microskill_on_xdna2_npu(artifacts["shared"]["16K"], X_dev, skill_name="shared_microskill_16K")
    npu_29k = benchmark_microskill_on_xdna2_npu(artifacts["shared"]["29K"], X_dev, skill_name="shared_microskill_29K")
    npu_rec = {"shared_16K": npu_16k, "shared_29K": npu_29k}
    (GYM04 / "receipts" / "xdna2_npu_microskill_parity.json").write_text(json.dumps(npu_rec, indent=2) + "\n", encoding="utf-8")
    print(
        f"\n[XDNA2 NPU MicroSkill Parity] "
        f"16K: hw={npu_16k.get('hardware_executed')} cos_fp32={npu_16k.get('cosine_logits_npu_vs_cpu_fp32')} agree={npu_16k.get('binary_op_agreement_vs_cpu_fp32')} ms/dec={npu_16k.get('npu_ms_per_decision')} | "
        f"29K: hw={npu_29k.get('hardware_executed')} cos_fp32={npu_29k.get('cosine_logits_npu_vs_cpu_fp32')} agree={npu_29k.get('binary_op_agreement_vs_cpu_fp32')} ms/dec={npu_29k.get('npu_ms_per_decision')}",
        flush=True,
    )

    # 6. Export reusable skill interfaces & DataCorpusHandoff v1 for DataGoblin (TRAIN ONLY!)
    seal = json.loads((GYM04 / "receipts" / "confirmation_seal_qg04.json").read_text(encoding="utf-8"))
    tr_samples = build_synthetic_skill_samples(train_tasks, seed=202604)
    handoff = export_datagoblin_skill_handoff(
        GYM04 / "datagoblin_export",
        train_samples=tr_samples,
        confirmation_seal=seal,
        phase_b_report=phase_b,
    )
    print(f"[DataGoblin Handoff] exported schema={handoff['schema_version']} records={handoff['released_lanes']['microskill_repair_train']['record_count']} confirm_exported={handoff['evaluation_items_exported_to_training']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
