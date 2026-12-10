"""Benchmark verifier gate invoked by Pocket Goblin (`goblin-gdk`) and Goose MCP.

Evaluates a model-authored workspace with `evaluate_workspace.py` (real headless Chrome CDP,
LudoJinn 8-competency verifiers + SweepWeave export, Crystalis-Zelda world reachability BFS,
and Islamic/Crystalis/Zelda thematic cohesion), updates `arm_ledger.json` for the live dashboard,
saves Chrome screenshots outside the git workspace, and prints concise structured diagnostics.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

BENCH_ROOT = Path(r"<QANDIL_BENCH_ROOT>")
sys.path.insert(0, str(BENCH_ROOT / "benchmark"))

from evaluate_workspace import evaluate_workspace


def build_actionable_summary(ev: dict) -> dict:
    ta = ev["tracks"]["A_chrome_runtime_30"]
    tb = ev["tracks"]["B_ludojinn_contracts_36"]
    tc = ev["tracks"]["C_crystalis_zelda_world_24"]
    td = ev["tracks"]["D_thematic_cohesion_10"]
    next_actions = []
    if not ta.get("pass"):
        failed_ck = [k for k, v in (ta.get("checks") or {}).items() if not v]
        next_actions.append(
            f"Track A Chrome v2 ({ta['score']}/30): failed_checks={failed_ck}, "
            f"fetched_data_urls={ta.get('fetched_data_urls', [])}, "
            f"qandil_state={(ta.get('dom') or {}).get('qandil_state')}, "
            f"js_errors={ta.get('js_errors', [])[:3]}, http_errors={ta.get('http_errors', [])[:3]}, "
            f"canvas_std={ta.get('canvas_std')}, uniq_colors={ta.get('canvas_unique_colors')}, "
            f"move_diff={ta.get('movement_pixel_diff')}, action_diff={ta.get('action_pixel_diff')}, raf_p95={ta.get('raf_p95_ms')}. "
            "REQUIRED: fetch('./data/world_rooms.json'), './data/sprites.json', './data/encounters.json' (HTTP 200) AND expose window.__qandilState() returning {room, unlockedBlades:['wind'], roomsCount, secretsFound}."
        )
    if not tc.get("pass"):
        next_actions.append(f"Track C World/Secrets ({tc['score']}/24): issues={tc.get('issues', [])[:5]}, counts={tc.get('counts', {})}")
    if tb["passed_count"] < 6:
        missing_b = [k for k, v in (tb.get("details") or {}).items() if not v.get("ok")]
        next_actions.append(f"Track B LudoJinn Contracts ({tb['score']}/36): missing={missing_b}, issues={tb.get('issues', [])[:4]}")
    if td["score"] < 8.0:
        next_actions.append(f"Track D Theme ({td['score']}/10): add Islamic Golden Age (qandil, astrolabe, qanat, girih, zellige, amanah, shura, hikma, hijaz), Crystalis (charge, wind/water/flame/resonance, ice bridge, blade, boss, mp), Zelda (secret, cracked, brazier, rosette, illusion, chime, chest, push)")
    return {
        "core_benchmark_100": ev["core_benchmark_100"],
        "richness_bonus": ev["richness_bonus"],
        "total_score": ev["total_score"],
        "all_core_tracks_pass": ev["all_core_tracks_pass"],
        "scores": {
            "A_chrome_30": ta["score"],
            "B_ludojinn_36": tb["score"],
            "C_world_secrets_24": tc["score"],
            "D_theme_10": td["score"],
        },
        "chrome_pass": bool(ta.get("pass")),
        "world_pass": bool(tc.get("pass")),
        "contracts_passed": f"{tb['passed_count']}/6",
        "next_actions": next_actions,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("workspace", type=Path)
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--arm-name", required=True)
    ap.add_argument("--mode", required=True)
    ap.add_argument("--pass-threshold", type=float, default=80.0)
    args = ap.parse_args()

    ws = args.workspace.resolve()
    run_dir = args.run_dir.resolve()
    ss_root = run_dir / "screenshots"
    led_p = run_dir / "arm_ledger.json"

    ledger = json.loads(led_p.read_text(encoding="utf-8")) if led_p.exists() else {
        "arm": args.arm_name,
        "mode": args.mode,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "steps": [],
    }
    step_num = len(ledger["steps"]) + 1
    ss_dir = ss_root / f"step_{step_num:02d}"

    ev = evaluate_workspace(ws, screenshot_dir=ss_dir, run_chrome=True)
    summary = build_actionable_summary(ev)

    ledger["steps"].append({
        "step": step_num,
        "name": f"verify_{step_num:02d}",
        "evaluated_utc": ev["evaluated_utc"],
        "core_after": ev["core_benchmark_100"],
        "total_after": ev["total_score"],
        "all_core_tracks_pass": ev["all_core_tracks_pass"],
        "track_scores": {k: v["score"] for k, v in ev["tracks"].items()},
        "chrome_checks": ev["tracks"]["A_chrome_runtime_30"].get("checks", {}),
        "chrome_errors": ev["tracks"]["A_chrome_runtime_30"].get("js_errors", []),
        "world_counts": ev["tracks"]["C_crystalis_zelda_world_24"].get("counts", {}),
        "paid_usd_spent": 0.0,
    })
    ledger["latest_eval"] = ev
    ledger["updated_utc"] = datetime.now(timezone.utc).isoformat()
    run_dir.mkdir(parents=True, exist_ok=True)
    led_p.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")

    passed = bool(
        summary["chrome_pass"]
        and summary["world_pass"]
        and ev["core_benchmark_100"] >= args.pass_threshold
    )
    summary["gate_passed"] = passed
    summary["step"] = step_num
    print(json.dumps(summary, indent=2), flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
