"""Unified CLI for QANDIL-GYM-04: Fully Local Skill Acquisition and Recurrent Repair."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
GYM04 = Path(__file__).resolve().parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="QANDIL-GYM-04 unified CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("phase-ab", help="Run Phase A residual pilot + Phase B MicroSkill Zoo + XDNA2 parity + DataGoblin export")
    sub.add_parser("campaign", help="Run Phases C, D, E, G heterogeneous campaign (dev + 64-root sealed confirmation)")
    sub.add_parser("eval-v4-mutations", help="Run Evaluator v4 clean fixture + 32 adversarial mutations")
    sub.add_parser("phase-f-local-games", help="Run Phase F fully local 6-genre game construction (cloud disabled)")
    sub.add_parser("plots", help="Generate all 4 QANDIL-GYM-04 matplotlib figures")
    sub.add_parser("summary", help="Print machine-readable JSON summary of all saved QANDIL-GYM-04 results")
    args = ap.parse_args(argv)

    if args.cmd == "phase-ab":
        from benchmarks.qandil_gym_04.run_phase_ab import main as run_ab
        return run_ab()
    if args.cmd == "campaign":
        from benchmarks.qandil_gym_04.run_campaign_qg04 import main as run_camp
        return run_camp()
    if args.cmd == "eval-v4-mutations":
        from benchmarks.qandil_gym_04.evaluator.mutations_v4 import run_v4_adversarial_mutation_suite
        res = run_v4_adversarial_mutation_suite(REPO / "benchmarks" / "qandil_inductive" / "results" / "v2_hybrid_ludojinn_pocket_goblin" / "workspace" / "data")
        out = GYM04 / "results" / "phase_f_evaluator_v4_mutations.json"
        out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({k: res[k] for k in ("clean_v4_fixture_pass", "clean_v4_fixture_core_100", "total_mutations_killed", "total_mutations", "overall_kill_rate")}, indent=2))
        return 0
    if args.cmd == "phase-f-local-games":
        from benchmarks.qandil_gym_04.run_phase_f_local_games import main as run_f
        return run_f()
    if args.cmd == "plots":
        from benchmarks.qandil_gym_04.plots.make_plots_qg04 import main as run_p
        return run_p()
    if args.cmd == "summary":
        out = {}
        for p in sorted((GYM04 / "results").glob("*.json")):
            out[p.stem] = json.loads(p.read_text(encoding="utf-8"))
        print(json.dumps(out, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
