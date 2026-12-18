"""Federated GamesBench evaluation, parity check, DataGoblin export, and live NPU smoke runner."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import random
import time
from typing import Any

import numpy as np

from games_bench.llm import OpenAICompatibleProvider, run_tool_calling_episode

from .adapter import (
    build_multimodal_observation,
    instantiate_task,
    replay_verify_episode,
)
from .solvers import (
    scripted_hanoi_policy,
    scripted_sokoban_policy,
    solve_hanoi_optimal,
    solve_sokoban_bfs,
)
from .splits import HANOI_SPLITS, SOKOBAN_SPLITS, assert_splits_disjoint


def _run_hanoi_episode(spec: dict[str, Any], split: str, policy: str, seed: int) -> dict[str, Any]:
    bundle = instantiate_task("hanoi", spec, split=split)
    opt_steps = int(bundle.env.optimal_steps())
    max_turns = max(12, opt_steps * 4)
    rng = random.Random(seed)

    actions: list[list[int]] = []
    transitions: list[dict[str, Any]] = []
    if policy == "optimal_solver":
        planned = solve_hanoi_optimal(
            int(spec["n_disks"]),
            int(spec["n_pegs"]),
            start_peg=int(spec.get("start_peg", 0)),
            goal_peg=int(spec["goal_peg"]),
        )
        assert len(planned) == opt_steps, f"Optimal solver length mismatch: {len(planned)} != {opt_steps}"
        for step_i, (src, dst) in enumerate(planned):
            pub_before = bundle.adapter.format_state()
            res = bundle.adapter.execute_tool("hanoi_move", {"from_peg": src, "to_peg": dst})
            assert res.result.get("ok") is True
            actions.append([src, dst])
            transitions.append(
                {
                    "step": step_i,
                    "public_state_before": pub_before,
                    "action": {"tool": "hanoi_move", "arguments": {"from_peg": src, "to_peg": dst}},
                    "verified_outcome": {
                        "ok": bool(res.result.get("ok")),
                        "solved": bool(bundle.adapter.is_solved()),
                        "move_count": int(bundle.env.move_count),
                    },
                    "policy_diagnostics": {"policy": policy},
                }
            )
    else:
        prev_move: tuple[int, int] | None = None
        for step_i in range(max_turns):
            if bundle.adapter.is_solved():
                break
            pub_before = bundle.adapter.format_state()
            src, dst = scripted_hanoi_policy(bundle.env, mode=policy, rng=rng, prev_move=prev_move)
            res = bundle.adapter.execute_tool("hanoi_move", {"from_peg": src, "to_peg": dst})
            actions.append([src, dst])
            prev_move = (src, dst)
            transitions.append(
                {
                    "step": step_i,
                    "public_state_before": pub_before,
                    "action": {"tool": "hanoi_move", "arguments": {"from_peg": src, "to_peg": dst}},
                    "verified_outcome": {
                        "ok": bool(res.result.get("ok")),
                        "solved": bool(bundle.adapter.is_solved()),
                        "move_count": int(bundle.env.move_count),
                    },
                    "policy_diagnostics": {"policy": policy},
                }
            )

    solved = bool(bundle.adapter.is_solved())
    moves = int(bundle.env.move_count)
    ver = replay_verify_episode(
        "hanoi",
        spec,
        actions,
        claimed_solved=solved,
        claimed_move_count=moves,
    )
    assert ver["replay_verified"], f"Replay verification failed on {spec['task_id']}"

    return {
        "task_id": spec["task_id"],
        "game": "hanoi",
        "split": split,
        "policy": policy,
        "solved": solved,
        "move_count": moves,
        "optimal_steps": opt_steps,
        "move_ratio_to_optimal": round(moves / max(1, opt_steps), 4) if solved else None,
        "replay_verified": True,
        "actions": actions,
        "transitions": transitions,
    }


def _run_sokoban_episode(spec: dict[str, Any], split: str, policy: str, seed: int) -> dict[str, Any]:
    bundle = instantiate_task(
        "sokoban",
        spec,
        split=split,
        detect_deadlocks=True,
        terminal_on_deadlock=True,
    )
    rng = random.Random(seed)
    max_turns = 160
    actions: list[str] = []
    transitions: list[dict[str, Any]] = []

    if policy == "optimal_solver":
        planned = solve_sokoban_bfs(bundle.env.level, max_expansions=30000)
        if planned is None and bundle.reference_solution is not None:
            planned = list(bundle.reference_solution)
        assert planned is not None, f"No verified solution available for {spec['task_id']}"
        for step_i, direction in enumerate(planned):
            pub_before = bundle.adapter.format_state()
            res = bundle.adapter.execute_tool("sokoban_move", {"direction": direction})
            assert res.result.get("ok") is True
            actions.append(direction)
            transitions.append(
                {
                    "step": step_i,
                    "public_state_before": pub_before,
                    "action": {"tool": "sokoban_move", "arguments": {"direction": direction}},
                    "verified_outcome": {
                        "ok": bool(res.result.get("ok")),
                        "action_type": res.result.get("action_type"),
                        "boxes_on_goals": int(bundle.env.boxes_on_goals),
                        "deadlocked": bool(bundle.env.is_deadlocked()),
                        "solved": bool(bundle.adapter.is_solved()),
                        "move_count": int(bundle.env.move_count),
                    },
                    "policy_diagnostics": {
                        "policy": "bfs_optimal" if spec["source"] == "authored" else "verified_solver"
                    },
                }
            )
            if bundle.adapter.is_solved():
                break
    else:
        visited: dict[tuple[Any, Any], int] = {}
        for step_i in range(max_turns):
            if bundle.adapter.is_solved() or bundle.env.is_deadlocked():
                break
            st = bundle.env.get_state()
            visited[(st.player, st.boxes)] = visited.get((st.player, st.boxes), 0) + 1
            pub_before = bundle.adapter.format_state()
            direction = scripted_sokoban_policy(bundle.env, mode=policy, rng=rng, visited_states=visited)
            res = bundle.adapter.execute_tool("sokoban_move", {"direction": direction})
            actions.append(direction)
            transitions.append(
                {
                    "step": step_i,
                    "public_state_before": pub_before,
                    "action": {"tool": "sokoban_move", "arguments": {"direction": direction}},
                    "verified_outcome": {
                        "ok": bool(res.result.get("ok")),
                        "action_type": res.result.get("action_type"),
                        "boxes_on_goals": int(bundle.env.boxes_on_goals),
                        "deadlocked": bool(bundle.env.is_deadlocked()),
                        "solved": bool(bundle.adapter.is_solved()),
                        "move_count": int(bundle.env.move_count),
                    },
                    "policy_diagnostics": {"policy": policy},
                }
            )
            if res.meta.get("terminate_episode") or bundle.adapter.is_solved():
                break

    solved = bool(bundle.adapter.is_solved())
    deadlocked = bool(bundle.env.is_deadlocked())
    moves = int(bundle.env.move_count)
    ver = replay_verify_episode(
        "sokoban",
        spec,
        actions,
        claimed_solved=solved,
        claimed_move_count=moves,
        claimed_deadlocked=deadlocked,
    )
    assert ver["replay_verified"], f"Replay verification failed on {spec['task_id']}"

    return {
        "task_id": spec["task_id"],
        "game": "sokoban",
        "split": split,
        "source": spec["source"],
        "policy": policy,
        "solved": solved,
        "deadlocked": deadlocked,
        "move_count": moves,
        "push_count": int(bundle.env.push_count),
        "known_optimal_moves": bundle.env.level.optimal_moves,
        "replay_verified": True,
        "actions": actions,
        "transitions": transitions,
    }


def run_vision_and_replay_parity(receipts_dir: Path) -> dict[str, Any]:
    """Verify native GamesBench vision rendering sensitivity and replay tamper rejection."""
    receipts_dir.mkdir(parents=True, exist_ok=True)
    checks: list[dict[str, Any]] = []

    # 1. Hanoi vision + spatial diff + tamper rejection
    h_spec = HANOI_SPLITS["train"][1]  # 3 pegs, 3 disks
    hb = instantiate_task("hanoi", h_spec, split="train")
    obs0 = build_multimodal_observation(hb, include_image=True)
    h_png_path = receipts_dir / "showcase_hanoi.png"
    h_png_path.write_bytes(obs0["png_bytes"])
    m0 = hb.env.get_legal_moves()[0]
    hb.adapter.execute_tool("hanoi_move", {"from_peg": m0[0], "to_peg": m0[1]})
    obs1 = build_multimodal_observation(hb, include_image=True)
    h_feat_diff = float(np.abs(obs0["spatial_6x6x12_fp16"].astype(np.float32) - obs1["spatial_6x6x12_fp16"].astype(np.float32)).max())
    h_tamper = replay_verify_episode("hanoi", h_spec, [list(m0)], claimed_solved=True)
    assert obs0["image_meta"]["sha256"] != obs1["image_meta"]["sha256"]
    assert h_feat_diff > 0.01
    assert h_tamper["replay_verified"] is False
    checks.append(
        {
            "game": "hanoi",
            "task_id": h_spec["task_id"],
            "showcase_png": h_png_path.name,
            "initial_png_sha256": obs0["image_meta"]["sha256"],
            "after_move_png_sha256": obs1["image_meta"]["sha256"],
            "image_size": [obs0["image_meta"]["width"], obs0["image_meta"]["height"]],
            "spatial_6x6x12_max_abs_diff": round(h_feat_diff, 5),
            "tampered_solved_claim_rejected": not h_tamper["replay_verified"],
            "passed": True,
        }
    )

    # 2. Sokoban vision + spatial diff + deadlock & tamper rejection
    s_spec = SOKOBAN_SPLITS["dev"][0]  # starter-authored-v1:1
    sb = instantiate_task("sokoban", s_spec, split="dev")
    sobs0 = build_multimodal_observation(sb, include_image=True)
    s_png_path = receipts_dir / "showcase_sokoban.png"
    s_png_path.write_bytes(sobs0["png_bytes"])
    sm0 = sb.env.get_legal_moves()[0]
    sb.adapter.execute_tool("sokoban_move", {"direction": sm0})
    sobs1 = build_multimodal_observation(sb, include_image=True)
    s_feat_diff = float(np.abs(sobs0["spatial_6x6x12_fp16"].astype(np.float32) - sobs1["spatial_6x6x12_fp16"].astype(np.float32)).max())
    s_tamper = replay_verify_episode("sokoban", s_spec, [sm0], claimed_solved=not sb.adapter.is_solved())
    assert sobs0["image_meta"]["sha256"] != sobs1["image_meta"]["sha256"]
    assert s_feat_diff > 0.01
    assert s_tamper["replay_verified"] is False
    checks.append(
        {
            "game": "sokoban",
            "task_id": s_spec["task_id"],
            "showcase_png": s_png_path.name,
            "initial_png_sha256": sobs0["image_meta"]["sha256"],
            "after_move_png_sha256": sobs1["image_meta"]["sha256"],
            "image_size": [sobs0["image_meta"]["width"], sobs0["image_meta"]["height"]],
            "spatial_6x6x12_max_abs_diff": round(s_feat_diff, 5),
            "tampered_solved_claim_rejected": not s_tamper["replay_verified"],
            "passed": True,
        }
    )

    doc = {
        "schema": "LudoJinn/gamesbench_vision_replay_parity/v1",
        "executed_utc": datetime.now(timezone.utc).isoformat(),
        "all_checks_passed": all(c["passed"] for c in checks),
        "checks": checks,
    }
    (receipts_dir / "vision_replay_parity.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return doc


def run_upstream_solvability_audit(receipts_dir: Path) -> dict[str, Any]:
    """Exhaustively audit all 11 bundled GamesBench Sokoban levels with zero-pruning BFS."""
    from collections import deque
    from games_bench.games.sokoban.env import DIRECTION_DELTAS, SokobanEnv
    from games_bench.games.sokoban.level_loader import load_bundled_level_set

    rows: list[dict[str, Any]] = []
    for set_name in ("starter-authored-v1", "starter-authored-v2"):
        lset = load_bundled_level_set(set_name)
        for lv in lset.levels:
            start = (lv.player_start, lv.boxes_start)
            q = deque([(start, 0)])
            seen = {start}
            opt_moves: int | None = None
            while q and len(seen) < 200000:
                (p, b), d = q.popleft()
                if b == lv.goals:
                    opt_moves = d
                    break
                for _, (dr, dc) in DIRECTION_DELTAS.items():
                    np_ = (p[0] + dr, p[1] + dc)
                    if not (0 <= np_[0] < lv.height and 0 <= np_[1] < lv.width) or np_ in lv.walls:
                        continue
                    if np_ in b:
                        by = (np_[0] + dr, np_[1] + dc)
                        if not (0 <= by[0] < lv.height and 0 <= by[1] < lv.width) or by in lv.walls or by in b:
                            continue
                        nb = frozenset((b - {np_}) | {by})
                    else:
                        nb = b
                    ns = (np_, nb)
                    if ns not in seen:
                        seen.add(ns)
                        q.append((ns, d + 1))
            env = SokobanEnv(lv, detect_deadlocks=True)
            rows.append(
                {
                    "level_id": lv.level_id,
                    "exhaustive_bfs_completed": len(seen) < 200000,
                    "total_reachable_states": len(seen),
                    "solvable": opt_moves is not None,
                    "exact_optimal_moves": opt_moves,
                    "init_deadlocked_by_fixed_detector": bool(env.is_deadlocked()),
                }
            )
    doc = {
        "schema": "LudoJinn/gamesbench_upstream_solvability_audit/v1",
        "executed_utc": datetime.now(timezone.utc).isoformat(),
        "total_bundled_levels": len(rows),
        "solvable_count": sum(1 for r in rows if r["solvable"]),
        "unsolvable_count": sum(1 for r in rows if not r["solvable"]),
        "unsolvable_level_ids": [r["level_id"] for r in rows if not r["solvable"]],
        "fixed_detector_exact_match_on_all_11": all(
            (not r["solvable"]) == r["init_deadlocked_by_fixed_detector"] for r in rows
        ),
        "levels": rows,
    }
    (receipts_dir / "upstream_solvability_audit.json").write_text(
        json.dumps(doc, indent=2) + "\n", encoding="utf-8"
    )
    return doc


def run_baseline_and_export(receipts_dir: Path, export_dir: Path) -> dict[str, Any]:
    receipts_dir.mkdir(parents=True, exist_ok=True)
    export_dir.mkdir(parents=True, exist_ok=True)

    audit = run_upstream_solvability_audit(receipts_dir)
    assert audit["fixed_detector_exact_match_on_all_11"] is True

    seal = assert_splits_disjoint()
    seal_doc = {
        "schema": "LudoJinn/gamesbench_federation_seal/v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "confirm_solutions_in_repo": False,
        **seal,
    }
    (receipts_dir / "federation_seal.json").write_text(json.dumps(seal_doc, indent=2) + "\n", encoding="utf-8")

    parity = run_vision_and_replay_parity(receipts_dir)
    assert parity["all_checks_passed"]

    scorecard: dict[str, Any] = {
        "schema": "LudoJinn/gamesbench_baseline_scorecard/v1",
        "executed_utc": datetime.now(timezone.utc).isoformat(),
        "paid_api_calls": 0,
        "hanoi": {},
        "sokoban": {},
    }

    train_export_episodes: list[dict[str, Any]] = []
    forbidden_eval_ids = {
        item["task_id"]
        for sp in ("dev", "confirm")
        for item in (HANOI_SPLITS[sp] + SOKOBAN_SPLITS[sp])
    }

    for sp in ("train", "dev", "confirm"):
        scorecard["hanoi"][sp] = {}
        for pol in ("optimal_solver", "heuristic", "legal_random"):
            eps = [_run_hanoi_episode(spec, sp, pol, seed=2026 + i) for i, spec in enumerate(HANOI_SPLITS[sp])]
            solved_n = sum(1 for e in eps if e["solved"])
            scorecard["hanoi"][sp][pol] = {
                "n_tasks": len(eps),
                "solved": solved_n,
                "solve_rate": round(solved_n / max(1, len(eps)), 4),
                "mean_moves": round(sum(e["move_count"] for e in eps) / max(1, len(eps)), 2),
                "all_replay_verified": all(e["replay_verified"] for e in eps),
            }
            if sp == "train" and pol in ("optimal_solver", "heuristic"):
                for e in eps:
                    assert e["task_id"] not in forbidden_eval_ids
                    train_export_episodes.append(e)

        scorecard["sokoban"][sp] = {}
        for pol in ("optimal_solver", "heuristic", "legal_random"):
            eps = [_run_sokoban_episode(spec, sp, pol, seed=4026 + i) for i, spec in enumerate(SOKOBAN_SPLITS[sp])]
            solved_n = sum(1 for e in eps if e["solved"])
            dead_n = sum(1 for e in eps if e["deadlocked"])
            scorecard["sokoban"][sp][pol] = {
                "n_tasks": len(eps),
                "solved": solved_n,
                "solve_rate": round(solved_n / max(1, len(eps)), 4),
                "deadlocked": dead_n,
                "deadlock_rate": round(dead_n / max(1, len(eps)), 4),
                "mean_moves": round(sum(e["move_count"] for e in eps) / max(1, len(eps)), 2),
                "all_replay_verified": all(e["replay_verified"] for e in eps),
            }
            if sp == "train" and pol in ("optimal_solver", "heuristic"):
                for e in eps:
                    assert e["task_id"] not in forbidden_eval_ids
                    train_export_episodes.append(e)

    (receipts_dir / "baseline_scorecard.json").write_text(json.dumps(scorecard, indent=2) + "\n", encoding="utf-8")

    # Export strictly train-only DataCorpusHandoff/v1 JSONL
    jsonl_path = export_dir / "gamesbench_verified_train.jsonl"
    total_transitions = 0
    succ_count = 0
    fail_count = 0
    with jsonl_path.open("w", encoding="utf-8", newline="\n") as fh:
        for idx, ep in enumerate(train_export_episodes):
            assert ep["split"] == "train"
            assert ep["task_id"] not in forbidden_eval_ids
            total_transitions += len(ep["transitions"])
            if ep["solved"]:
                succ_count += 1
            else:
                fail_count += 1
            rec = {
                "schema": "LudoJinn/gamesbench_verified_episode/v1",
                "episode_id": f"gb_fed_tr_{idx:04d}",
                "split": "train_only",
                "game": ep["game"],
                "task_id": ep["task_id"],
                "policy": ep["policy"],
                "replay_verified": True,
                "verified_episode_outcome": {
                    "solved": bool(ep["solved"]),
                    "move_count": int(ep["move_count"]),
                    "deadlocked": bool(ep.get("deadlocked", False)),
                },
                "transitions": ep["transitions"],
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    raw_bytes = jsonl_path.read_bytes()
    handoff = {
        "schema": "DataCorpusHandoff/v1",
        "corpus_id": "ludojinn-gamesbench-federation-train-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "provenance": {
            "source_repo": "MoralityLabAI/LudoJinn",
            "upstream_benchmark": "lmmontoya-ai/GamesBench@f9289d3a560c0e5e69798267b2f2758ea13b98b6",
            "fork_benchmark": "patrickdugan/GamesBench@0f52f8d3184d21765ce396161fba1bfd69acff44",
            "license": "MIT",
            "paid_api_calls": 0,
            "external_player_data": False,
        },
        "split_isolation_audit": {
            "allowed_split": "train_only",
            "dev_overlap": 0,
            "confirm_overlap": 0,
            "audit_passed": True,
        },
        "quality_summary": {
            "episodes_exported": len(train_export_episodes),
            "episodes_solved": succ_count,
            "episodes_failed_tagged_honestly": fail_count,
            "transitions_verified": total_transitions,
            "transitions_rejected": 0,
            "outcomes_separated_from_diagnostics": True,
        },
        "shards": [
            {
                "filename": jsonl_path.name,
                "format": "jsonl",
                "split": "train_only",
                "records": len(train_export_episodes),
                "transitions": total_transitions,
                "bytes": len(raw_bytes),
                "sha256": sha256(raw_bytes).hexdigest(),
            }
        ],
    }
    (export_dir / "data_corpus_handoff.json").write_text(json.dumps(handoff, indent=2) + "\n", encoding="utf-8")
    print(
        f"[GamesBench Federation Baseline + Export PASS] "
        f"episodes={len(train_export_episodes)} transitions={total_transitions} "
        f"hanoi_dev_opt={scorecard['hanoi']['dev']['optimal_solver']['solve_rate']} "
        f"soko_dev_opt={scorecard['sokoban']['dev']['optimal_solver']['solve_rate']} "
        f"soko_conf_opt={scorecard['sokoban']['confirm']['optimal_solver']['solve_rate']}",
        flush=True,
    )
    return {"seal": seal_doc, "parity": parity, "scorecard": scorecard, "handoff": handoff}


def run_npu_smoke(
    receipts_dir: Path,
    *,
    base_url: str,
    model: str,
    max_turns: int = 12,
    timeout_s: int = 90,
) -> dict[str, Any]:
    """Run live local AMD XDNA2 NPU smoke via GamesBench's OpenAICompatibleProvider."""
    provider = OpenAICompatibleProvider(
        model=model,
        base_url=base_url,
        temperature=0.0,
        max_tokens=128,
        max_retries=1,
        retry_backoff_s=0.5,
        timeout_s=timeout_s,
    )

    smoke_tasks = [
        ("hanoi", HANOI_SPLITS["train"][0]),    # 3 pegs, 2 disks (optimal 3 moves)
        ("hanoi", HANOI_SPLITS["train"][1]),    # 3 pegs, 3 disks (optimal 7 moves)
        ("sokoban", SOKOBAN_SPLITS["dev"][0]),  # starter-authored-v1:1 (optimal 1 move)
        ("sokoban", SOKOBAN_SPLITS["dev"][1]),  # starter-authored-v1:2 (optimal 2 moves)
    ]

    results: list[dict[str, Any]] = []
    t_all = time.perf_counter()
    for game, spec in smoke_tasks:
        bundle = instantiate_task(game, spec, split="npu_smoke", detect_deadlocks=True, terminal_on_deadlock=True)
        allowed = ["hanoi_move"] if game == "hanoi" else ["sokoban_move"]
        t0 = time.perf_counter()
        ep = run_tool_calling_episode(
            bundle.adapter,
            provider,
            max_turns=max_turns,
            allowed_tools=allowed,
            stagnation_patience=4,
            loop_patience=4,
            max_tool_calls_per_turn=1,
        )
        wall_s = round(time.perf_counter() - t0, 2)

        # Independently replay-verify the exact executed move sequence!
        recorded_actions = []
        for ev in ep.events:
            if ev.get("type") == "tool_call" and ev.get("name") in ("hanoi_move", "sokoban_move"):
                args_dict = ev.get("arguments") or {}
                if game == "hanoi" and "from_peg" in args_dict and "to_peg" in args_dict:
                    recorded_actions.append([int(args_dict["from_peg"]), int(args_dict["to_peg"])])
                elif game == "sokoban" and "direction" in args_dict:
                    recorded_actions.append(str(args_dict["direction"]))

        ver = replay_verify_episode(
            game,
            spec,
            recorded_actions,
            claimed_solved=bool(ep.solved),
            claimed_move_count=int(ep.move_count),
            claimed_deadlocked=bool(bundle.env.is_deadlocked()) if game == "sokoban" else None,
        )
        results.append(
            {
                "task_id": spec["task_id"],
                "game": game,
                "solved": bool(ep.solved),
                "move_count": int(ep.move_count),
                "illegal_moves": int(ep.illegal_moves),
                "tool_calls": int(ep.tool_calls),
                "terminated_early": bool(ep.terminated_early),
                "termination_reason": ep.termination_reason,
                "usage": ep.usage,
                "wall_s": wall_s,
                "replay_verified": bool(ver["replay_verified"]),
            }
        )
        print(
            f"  [NPU Smoke {spec['task_id']}] solved={ep.solved} moves={ep.move_count} "
            f"illegal={ep.illegal_moves} calls={ep.tool_calls} wall={wall_s}s replay_ok={ver['replay_verified']}",
            flush=True,
        )

    doc = {
        "schema": "LudoJinn/gamesbench_npu_smoke_receipt/v1",
        "executed_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": "AMD Ryzen AI XDNA2 NPU (npu_deli.openai_server, 0 MiB discrete GPU VRAM)",
        "provider": "OpenAICompatibleProvider (patrickdugan/GamesBench@0f52f8d)",
        "model": model,
        "paid_api_calls": 0,
        "total_wall_s": round(time.perf_counter() - t_all, 2),
        "n_tasks": len(results),
        "n_solved": sum(1 for r in results if r["solved"]),
        "n_valid_tool_calls": sum(int(r["tool_calls"]) for r in results),
        "all_replay_verified": all(r["replay_verified"] for r in results),
        "tasks": results,
    }
    receipts_dir.mkdir(parents=True, exist_ok=True)
    (receipts_dir / "npu_dory_smoke.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return doc


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("baseline_and_export", "npu_smoke"), required=True)
    ap.add_argument("--receipts-dir", type=Path, required=True)
    ap.add_argument("--export-dir", type=Path)
    ap.add_argument("--base-url", default="http://127.0.0.1:18123/v1")
    ap.add_argument("--model", default="dory-1.0-4b")
    ap.add_argument("--max-turns", type=int, default=12)
    args = ap.parse_args()

    if args.mode == "baseline_and_export":
        run_baseline_and_export(args.receipts_dir, args.export_dir)
    elif args.mode == "npu_smoke":
        run_npu_smoke(args.receipts_dir, base_url=args.base_url, model=args.model, max_turns=args.max_turns)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
