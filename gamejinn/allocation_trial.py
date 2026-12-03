"""Fit and replay an expert allocator using recorded first-attempt outcomes."""

import argparse
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
from statistics import mean

import numpy as np

from .allocation import (
    DEPTH, EPOCHS, HIDDEN, MIN_GAIN, RATE, SEED, WEIGHT_DECAY, AllocationTRM, PairedRollout, file_sha256,
)
from .control import LABELS, MIN_SKILL_CONFIDENCE, RecursiveRouter
from .data import TRACKS, make_cases
from .experiment import digest, manifest, store
from .routing_trial import select_tracks
from .verify import assess


def read_json(path):
    return json.loads(path.read_text(encoding="ascii"))


def checked_attempt(path, case, arm, checkpoints, limit, scores, expert):
    row = read_json(path)
    expected = digest([case.visible(), checkpoints, limit, arm])
    logged_scores = row["passes"][-1]
    if (row["input_sha256"] != expected or row["id"] != case.id or row["root"] != case.root
            or row["competency"] != case.competency or row["route"] != max(scores, key=scores.get)
            or row["track"] != expert or any(not np.isclose(logged_scores[k], scores[k], atol=1e-12, rtol=0)
                                             for k in LABELS)):
        raise ValueError(f"Rollout identity or router mismatch at {path}")
    first = assess(case, row["attempts"][0]["text"])
    if first != row["first"]:
        raise ValueError(f"First-attempt verifier disagrees with {path}")
    return first["pass"], file_sha256(path)


def load_pairs(run, split, arm, checkpoints, limit, skill_router):
    pairs = []
    hashes = {}
    for case in make_cases(split):
        scores = skill_router.route(case.visible())[-1]
        route = max(scores, key=scores.get)
        if scores[route] < MIN_SKILL_CONFIDENCE:
            raise ValueError(f"Cannot join matched-expert outcomes for the low-confidence case {case.id}")
        expert = TRACKS[route]
        folder = run / "attempts" / split
        base, base_hash = checked_attempt(folder / "base" / f"{case.id}.json", case, "base", {}, limit, scores, expert)
        challenger, challenger_hash = checked_attempt(
            folder / arm / f"{case.id}.json", case, arm, checkpoints, limit, scores, expert,
        )
        pairs.append(PairedRollout(case.id, split, case.root, case.competency, scores, expert, base,
                                   challenger if expert in checkpoints else None))
        hashes[case.id] = {"base": base_hash, "challenger": challenger_hash}
    return pairs, digest(hashes)


def choose(model, row):
    availability = () if row.expert_pass is None else (row.expert,)
    return model.select(row.skills, row.expert, availability)["selected"]


def score(rows, select):
    scores = {competency: [] for competency in TRACKS}
    by_world, selected = {}, Counter()
    outcomes = []
    for row in rows:
        target = select(row)
        if target == "base":
            passed = row.base_pass
        elif target == row.expert and row.expert_pass is not None:
            passed = row.expert_pass
        else:
            raise ValueError(f"Policy chose an unobserved action on {row.case_id}")
        outcomes.append(passed)
        scores[row.competency].append(passed)
        tally = by_world.setdefault(row.root, {"cases": 0, "wins": 0, "losses": 0})
        tally["cases"] += 1
        tally["wins"] += passed and not row.base_pass
        tally["losses"] += row.base_pass and not passed
        selected[target] += 1
    domains = {competency: mean(values) for competency, values in scores.items() if values}
    return {"passes": sum(outcomes), "cases": len(rows), "macro_pass": mean(domains.values()),
            "by_competency": domains, "paired_worlds": by_world, "selected": dict(selected)}


def replay(rows, trm, single, static_tracks):
    selections = {"base": lambda row: "base",
                  "all_logged_specialists": lambda row: row.expert if row.expert_pass is not None else "base",
                  "previous_track_gate": lambda row: row.expert if row.expert_pass is not None
                  and row.expert in static_tracks else "base",
                  "single_pass": lambda row: choose(single, row),
                  "recursive": lambda row: choose(trm, row)}
    return {
        "worlds": sorted({row.root for row in rows}),
        "paired_expert_cases": sum(row.expert_pass is not None for row in rows),
        "different_actions_from_single_pass": sum(choose(trm, row) != choose(single, row) for row in rows),
        "policies": {name: score(rows, policy) for name, policy in selections.items()},
    }


def leave_one_world_out(rows):
    roots = sorted({row.root for row in rows})
    decisions = {depth: {} for depth in (1, DEPTH)}
    for root in roots:
        fit_rows = [row for row in rows if row.root != root]
        withheld = [row for row in rows if row.root == root]
        for depth, selected in decisions.items():
            model = AllocationTRM.fit(fit_rows, depth)
            selected.update({row.case_id: choose(model, row) for row in withheld})
    return {name: score(rows, lambda row: decisions[depth][row.case_id])
            for depth, name in ((1, "single_pass"), (DEPTH, "recursive"))}


def load_policy(directory, plan, selection, router):
    frozen = read_json(directory / "protocol.json")
    weights = directory / "trm-allocator.npz"
    if (frozen["parent_plan_sha256"] != digest(plan) or frozen["expert_arm"] != selection["selected_trained"]
            or frozen["expert_checkpoints_sha256"] != digest(selection["sampling"])
            or frozen["skill_router_sha256"] != file_sha256(router)
            or frozen["weights_sha256"] != file_sha256(weights) or frozen["min_gain"] != MIN_GAIN):
        raise ValueError("Allocator receipt does not match the pilot, router, or learned weights")
    return AllocationTRM.load(weights)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True, help="Parent pilot with development and test rollouts")
    parser.add_argument("--routing-run", type=Path, help="Optional partial-support replay from the earlier routing trial")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    plan = read_json(args.run / "plan.json")
    pilot = read_json(args.run / "report.json")
    selection = read_json(args.run / "selection.json")
    if (plan != pilot["protocol"] or plan["manifest"] != manifest() or selection != pilot["frozen"]
            or digest(plan) != selection["plan_sha256"]):
        raise ValueError("Parent run, selection, and current fixture manifest disagree")
    arm, full = selection["selected_trained"], selection["sampling"]
    router_path = args.run / "router.npz"
    router = RecursiveRouter.load(router_path)
    limit = plan["config"]["max_tokens"]
    train, train_digest = load_pairs(args.run, "dev", arm, full, limit, router)
    trm, single = AllocationTRM.fit(train), AllocationTRM.fit(train, 1)
    args.out.mkdir(parents=True, exist_ok=True)
    weights = args.out / "trm-allocator.npz"
    trm.save(weights)
    frozen = {
        "parent_plan_sha256": digest(plan), "expert_arm": arm, "expert_checkpoints_sha256": digest(full),
        "training_rollout_sha256": train_digest, "training_split": "dev",
        "skill_router_sha256": file_sha256(router_path), "weights_sha256": file_sha256(weights),
        "depth": DEPTH, "hidden_size": HIDDEN, "epochs": EPOCHS, "learning_rate": RATE,
        "weight_decay": WEIGHT_DECAY, "seed": SEED, "min_gain": MIN_GAIN,
    }
    store(args.out / "protocol.json", frozen)
    _, static = select_tracks(pilot)
    if any(full.get(expert) != checkpoint for expert, checkpoint in static.items()):
        raise ValueError("Earlier track gate selects outside the matched expert panel")
    test, test_digest = load_pairs(args.run, "test", arm, full, limit, router)
    report = {
        "evidence_class": "retrospective replay of existing rollouts",
        "protocol": frozen,
        "training": {"paired_cases": len(train), "worlds": sorted({row.root for row in train}),
                     "leave_one_world_out": leave_one_world_out(train)},
        "test": {"rollout_sha256": test_digest, **replay(test, trm, single, static)},
    }
    if args.routing_run:
        routing = read_json(args.routing_run / "selection.json")
        subset = routing["sampling"]
        if (routing["parent_plan_sha256"] != digest(plan)
                or routing["routing_test_sha256"] != digest([asdict(case) for case in make_cases("routing_test")])
                or any(full[expert] != checkpoint for expert, checkpoint in subset.items())):
            raise ValueError("Earlier routing trial uses different fixtures or expert checkpoints")
        rows, rollout_digest = load_pairs(args.routing_run, "routing_test", "routed", subset, limit, router)
        report["routing_test"] = {"rollout_sha256": rollout_digest, **replay(rows, trm, single, static)}
    store(args.out / "report.json", report)
    heldout = report["test"]["policies"]
    print(f"Fitted on {len(train)} development pairs. Held-out replay: "
          f"{heldout['recursive']['passes']}/{len(test)} with TRM, {heldout['base']['passes']}/{len(test)} with base.")


if __name__ == "__main__":
    main()
