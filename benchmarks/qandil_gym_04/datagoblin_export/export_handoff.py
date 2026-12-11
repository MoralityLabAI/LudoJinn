"""Phase B: Export Reusable MicroSkill Interfaces & DataCorpusHandoff v1 Manifest for DataGoblin.

Strictly excludes ALL confirmation roots (`evaluation_items_exported_to_training: false`,
`sorter_output_is_authority: false`, `raw_content_in_manifest: false`,
`larger_model_training_permitted: false`) matching DataGoblin/schemas/data_corpus_handoff.schema.json!
"""
from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from typing import Any

from benchmarks.qandil_gym_04.microskills.zoo import (
    ALL_OPS,
    BUDGET_SPECS,
    SKILL_FEAT_DIM,
    SKILL_NAMES,
    SKILL_OPERATORS,
)


def _sha256_file(p: Path) -> str:
    return sha256(p.read_bytes()).hexdigest()


def _sha256_obj(obj: Any) -> str:
    return sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def export_datagoblin_skill_handoff(
    export_dir: Path,
    *,
    train_samples: list[dict[str, Any]],
    confirmation_seal: dict[str, Any],
    phase_b_report: dict[str, Any],
) -> dict[str, Any]:
    """Export reusable MicroSkill interface specification, verified TRAIN-only JSONL training lane,
    and schema-compliant DataCorpusHandoff v1 manifest for DataGoblin."""
    export_dir.mkdir(parents=True, exist_ok=True)
    confirm_ids = {c["root_id"] for c in confirmation_seal.get("commitments", [])}

    # 1. Verified TRAIN-only training records (hard contamination check!)
    lane_path = export_dir / "qandil_gym_04_microskill_train_lane.jsonl"
    kept = 0
    with lane_path.open("w", encoding="utf-8") as fh:
        for s in train_samples:
            if s["root_id"] in confirm_ids or s.get("split") == "confirmation":
                raise RuntimeError(f"Contamination blocked in DataGoblin export: {s['root_id']}")
            row = {
                "schema": "datagoblin.microskill_repair_record.v1",
                "root_id": s["root_id"],
                "split": "train",
                "genre": s["genre"],
                "skill": s["skill"],
                "contract_kind": s["contract_kind"],
                "is_clean": bool(s["is_clean"]),
                "verifier_failures": list(s["verifier_failures"]),
                "target_operators": list(s["target_ops"]),
                "provenance": "qandil_gym_04_first_party_verified",
                "training_rights": "first_party_permissible_no_external_text_distillation",
            }
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            kept += 1

    # 2. Reusable MicroSkill Interface Spec (for DataGoblin / Pocket Goblin integration)
    interface_spec = {
        "schema": "datagoblin.reusable_microskill_interface.v1",
        "exported_utc": datetime.now(timezone.utc).isoformat(),
        "input_feature_dim": SKILL_FEAT_DIM,
        "output_vocabulary": list(ALL_OPS) + ["apply_gate", "corruption_risk"],
        "skills": {
            sk: {
                "operators": list(SKILL_OPERATORS[sk]),
                "recommended_budget": "16K",
                "params_16K": phase_b_report["budget_sweep"]["16K"]["params_per_module"],
                "memory_kb_fp32": phase_b_report["budget_sweep"]["16K"]["memory_kb_fp32"],
                "dev_strict_repair_success": phase_b_report["budget_sweep"]["16K"]["per_skill_compositional"][sk]["strict_repair_success"],
                "dev_clean_corruption_rate": phase_b_report["budget_sweep"]["16K"]["per_skill_compositional"][sk]["clean_case_corruption_rate"],
            }
            for sk in SKILL_NAMES
        },
        "budget_tiers": {
            k: {
                "hidden": v[0],
                "depth": v[1],
                "params_per_module": phase_b_report["budget_sweep"][k]["params_per_module"],
            }
            for k, v in BUDGET_SPECS.items()
        },
        "python_entry_point": "benchmarks.qandil_gym_04.microskills.zoo:apply_predicted_microskill",
        "constructive_ceiling_entry_point": "benchmarks.qandil_gym_04.solvers.constructive_solvers",
        "xdna2_npu_adapter_entry_point": "benchmarks.qandil_gym_04.microskills.npu_microskill:benchmark_microskill_on_xdna2_npu",
    }
    iface_path = export_dir / "microskill_interface.json"
    iface_path.write_text(json.dumps(interface_spec, indent=2) + "\n", encoding="utf-8")

    # 3. DataCorpusHandoff v1 manifest (exact compliance with DataGoblin/schemas/data_corpus_handoff.schema.json!)
    policy_doc = {
        "policy": "qandil-gym-04-first-party-microskill-handoff",
        "zero_confirmation_export": True,
        "zero_raw_text_in_manifest": True,
        "verifier_owned_authority": True,
    }
    handoff = {
        "schema_version": "1.0",
        "handoff_id": "qandil-gym-04-microskills-v1",
        "policy_version": "qandil-gym-04-policy-v1",
        "policy_hash": _sha256_obj(policy_doc),
        "source_dataset_manifest_sha256": _sha256_file(lane_path),
        "sorter_evaluation_hash": _sha256_obj(phase_b_report["budget_sweep"]["16K"]),
        "sorter_output_is_authority": False,
        "released_lanes": {
            "microskill_repair_train": {
                "path": lane_path.name,
                "sha256": _sha256_file(lane_path),
                "record_count": kept,
                "roots_count": phase_b_report["train_roots"],
                "training_rights": "first_party_permissible",
            },
            "microskill_interface_spec": {
                "path": iface_path.name,
                "sha256": _sha256_file(iface_path),
                "skills_count": len(SKILL_NAMES),
            },
        },
        "evaluation_item_count": int(confirmation_seal["confirmation_roots_count"]),
        "evaluation_commitment_hash": confirmation_seal["aggregate_seal_sha256"],
        "evaluation_items_exported_to_training": False,
        "raw_content_in_manifest": False,
        "dedup_audit": f"root_disjoint_verified:0_overlap_across_{phase_b_report['train_roots']}_train_and_{confirmation_seal['confirmation_roots_count']}_sealed_confirm_roots",
        "deletion_audit": "zero_confirmation_rows_present_verified_by_runtime_guard",
        "larger_model_training_permitted": False,
        "next_gate": "datagoblin_agonist_admission_review",
    }
    handoff_path = export_dir / "data_corpus_handoff.json"
    handoff_path.write_text(json.dumps(handoff, indent=2) + "\n", encoding="utf-8")
    return handoff
