"""Unified CLI for all eight QANDIL-GYM-03 modules (QG-01 through QG-08) and campaign execution."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
GYM_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.qandil_gym_03.agents.arms import (
    collect_paired_contract_trajectories,
    evaluate_all_arms_and_frontier,
    expand_root_contracts,
)
from benchmarks.qandil_gym_03.agents.backends import (
    FreeInkyBackend,
    LocalBonsaiBackend,
    PocketGoblinSkillMemory,
    gpu_is_busy_external,
)
from benchmarks.qandil_gym_03.agents.browser_e2e import run_e2e_v3_playable_game
from benchmarks.qandil_gym_03.bpd.qg05_bpd_causal import _build_orthonormal_subspace, _concept_labels, run_qg05_bpd_study
from benchmarks.qandil_gym_03.distillation.qg06_distill import run_qg06_distillation
from benchmarks.qandil_gym_03.evaluator.evaluator_v3 import evaluate_workspace_v3, evaluate_world_v3
from benchmarks.qandil_gym_03.evaluator.mutations import run_mutation_suite
from benchmarks.qandil_gym_03.generators import build_split_suite, generate_task
from benchmarks.qandil_gym_03.routing.agonist_instrumented import InstrumentedLoopedAgonist
from benchmarks.qandil_gym_03.routing.qg04_npu_router import build_routing_dataset, train_and_evaluate_qg04
from benchmarks.qandil_gym_03.solvers.reference_solvers import solve_task_world


def _load_split_tasks(split: str, custody_file: Path | None = None) -> list[dict[str, Any]]:
    if split == "confirmation":
        if custody_file is None or not custody_file.exists():
            raise RuntimeError("Confirmation split is SEALED: pass explicit --custody path only during frozen confirmation evaluation!")
        seal = json.loads((GYM_ROOT / "receipts" / "confirmation_seal.json").read_text(encoding="utf-8"))
        cust = json.loads(custody_file.read_text(encoding="utf-8"))["sealed_confirmation_seeds"]
        commit_map = {c["root_id"]: c["seed_commitment"] for c in seal["commitments"]}
        tasks = []
        for entry in cust:
            t = generate_task(entry["root_id"], "confirmation", entry["genre"], entry["seed_material"])
            assert t.seed_commitment == commit_map[entry["root_id"]], f"Seal mismatch on {entry['root_id']}!"
            tasks.append(t.to_dict())
        return tasks

    sdir = GYM_ROOT / "tasks" / split
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(sdir.glob("*.json"))]


def cmd_qg02(args) -> dict[str, Any]:
    """QG-02: World construction & independent solvability verification across train+dev."""
    results = []
    for sp in ("train", "dev"):
        for t in _load_split_tasks(sp):
            ev = evaluate_world_v3(t["world_spec"], genre=t["genre"])
            results.append({
                "root_id": t["root_id"],
                "split": sp,
                "genre": t["genre"],
                "solvable": ev["pass"],
                "score": ev["score"],
                "optimal_steps": ev["certificate"]["optimal_steps"],
                "states_explored": ev["certificate"]["states_explored"],
                "invariants": ev["certificate"]["invariants_verified"],
            })
    out = {
        "schema": "QANDIL-GYM-03/qg02_worlds/v1",
        "executed_utc": datetime.now(timezone.utc).isoformat(),
        "total_worlds": len(results),
        "solvable_worlds": sum(1 for r in results if r["solvable"]),
        "worlds": results,
    }
    (GYM_ROOT / "results" / "qg02_worlds.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def cmd_qg08(args) -> dict[str, Any]:
    inc_data = REPO_ROOT / "benchmarks" / "qandil_inductive" / "results" / "v2_hybrid_ludojinn_pocket_goblin" / "workspace" / "data"
    res = run_mutation_suite(incumbent_data_dir=inc_data, run_browser_mutations=not args.no_chrome)
    (GYM_ROOT / "results" / "qg08_adversarial_mutations.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description="QANDIL-GYM-03 Unified Research CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p2 = sub.add_parser("qg02", help="Verify QG-02 world solvability across train+dev")
    p2.set_defaults(func=cmd_qg02)

    p8 = sub.add_parser("qg08", help="Run QG-08 24 adversarial mutation suite")
    p8.add_argument("--no-chrome", action="store_true")
    p8.set_defaults(func=cmd_qg08)

    args = ap.parse_args()
    res = args.func(args)
    print(json.dumps({k: v for k, v in res.items() if k not in ("worlds", "mutations")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
