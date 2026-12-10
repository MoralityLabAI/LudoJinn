"""Run Evaluator v3 on the v2 incumbent + execute QG-08 (24 Adversarial Mutations) live."""
from __future__ import annotations

import json
from pathlib import Path
from .evaluator_v3 import evaluate_workspace_v3
from .mutations import run_mutation_suite


def main() -> int:
    gym = Path(__file__).resolve().parents[1]
    repo = gym.parents[1]
    inc_ws = repo / "benchmarks" / "qandil_inductive" / "results" / "v2_hybrid_ludojinn_pocket_goblin" / "workspace"

    # 1. Score the v2 incumbent under strict v3 (proving v3 catches the exact v2 playtest flaws!)
    inc_v3 = evaluate_workspace_v3(inc_ws, genre="qandil_dungeon", run_chrome=True, run_counterfactual=True)
    inc_v3["workspace"] = "benchmarks/qandil_inductive/results/v2_hybrid_ludojinn_pocket_goblin/workspace"
    (gym / "receipts" / "incumbent_eval_v3.json").write_text(json.dumps(inc_v3, indent=2) + "\n", encoding="utf-8")
    print(f"[Incumbent under v3] core_v3={inc_v3['core_v3_100']}/100 all_pass={inc_v3['all_v3_tracks_pass']}", flush=True)
    print("  Track A checks:", inc_v3["tracks"]["A_chrome_v3_35"]["checks"], flush=True)
    print("  Track A hud_metrics:", inc_v3["tracks"]["A_chrome_v3_35"].get("hud_metrics"), flush=True)
    print("  Track C solver invariants:", inc_v3["tracks"]["C_solver_world_25"]["certificate"]["invariants_verified"], flush=True)

    # 2. Run all 24 adversarial mutations (14 solver + 10 live Chrome CDP)
    mut_res = run_mutation_suite(incumbent_data_dir=inc_ws / "data", run_browser_mutations=True)
    (gym / "results" / "qg08_adversarial_mutations.json").write_text(json.dumps(mut_res, indent=2) + "\n", encoding="utf-8")
    print(
        f"[QG-08 Mutations] clean_pass={mut_res['clean_fixture_passes_v3']} ({mut_res['clean_fixture_core_v3']}/100) "
        f"| killed={mut_res['mutations_killed']}/{mut_res['total_mutations']} "
        f"| specific_caught={mut_res['specific_gates_caught']}/{mut_res['total_mutations']}",
        flush=True,
    )
    for r in mut_res["mutations"]:
        if not (r["killed"] and r["specific_gate_caught"]):
            print("  MISS:", r, flush=True)
    return 0 if (mut_res["clean_fixture_passes_v3"] and mut_res["all_mutations_rejected"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
