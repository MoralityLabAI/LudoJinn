"""Strictly disjoint train / dev / sealed-confirm splits for federated GamesBench evaluation."""
from __future__ import annotations

from hashlib import sha256
import json
from typing import Any


def sha256_json(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return sha256(raw).hexdigest()


# Strictly disjoint Hanoi configurations (by pegs, disks, and goal_peg)
HANOI_SPLITS: dict[str, list[dict[str, Any]]] = {
    "train": [
        {"task_id": "gb_hanoi_tr_p3_d2", "n_pegs": 3, "n_disks": 2, "start_peg": 0, "goal_peg": 2},
        {"task_id": "gb_hanoi_tr_p3_d3", "n_pegs": 3, "n_disks": 3, "start_peg": 0, "goal_peg": 2},
        {"task_id": "gb_hanoi_tr_p3_d4", "n_pegs": 3, "n_disks": 4, "start_peg": 0, "goal_peg": 2},
        {"task_id": "gb_hanoi_tr_p3_d5", "n_pegs": 3, "n_disks": 5, "start_peg": 0, "goal_peg": 2},
        {"task_id": "gb_hanoi_tr_p4_d3", "n_pegs": 4, "n_disks": 3, "start_peg": 0, "goal_peg": 3},
        {"task_id": "gb_hanoi_tr_p4_d4", "n_pegs": 4, "n_disks": 4, "start_peg": 0, "goal_peg": 3},
        {"task_id": "gb_hanoi_tr_p4_d5", "n_pegs": 4, "n_disks": 5, "start_peg": 0, "goal_peg": 3},
        {"task_id": "gb_hanoi_tr_p4_d6", "n_pegs": 4, "n_disks": 6, "start_peg": 0, "goal_peg": 3},
    ],
    "dev": [
        {"task_id": "gb_hanoi_dev_p3_d6", "n_pegs": 3, "n_disks": 6, "start_peg": 0, "goal_peg": 2},
        {"task_id": "gb_hanoi_dev_p4_d7", "n_pegs": 4, "n_disks": 7, "start_peg": 0, "goal_peg": 3},
        {"task_id": "gb_hanoi_dev_p3_d3_g1", "n_pegs": 3, "n_disks": 3, "start_peg": 0, "goal_peg": 1},
        {"task_id": "gb_hanoi_dev_p4_d5_g1", "n_pegs": 4, "n_disks": 5, "start_peg": 0, "goal_peg": 1},
    ],
    "confirm": [
        {"task_id": "gb_hanoi_conf_p3_d7", "n_pegs": 3, "n_disks": 7, "start_peg": 0, "goal_peg": 2},
        {"task_id": "gb_hanoi_conf_p4_d8", "n_pegs": 4, "n_disks": 8, "start_peg": 0, "goal_peg": 3},
        {"task_id": "gb_hanoi_conf_p3_d4_g1", "n_pegs": 3, "n_disks": 4, "start_peg": 0, "goal_peg": 1},
        {"task_id": "gb_hanoi_conf_p4_d6_g1", "n_pegs": 4, "n_disks": 6, "start_peg": 0, "goal_peg": 1},
    ],
}


def _build_sokoban_splits() -> dict[str, list[dict[str, Any]]]:
    train: list[dict[str, Any]] = []
    for i in range(24):
        n_boxes = 1 + (i % 3)
        grid = 6 if n_boxes == 1 else (7 if n_boxes == 2 else 8)
        scramble = 14 + (i % 4) * 6
        train.append(
            {
                "task_id": f"gb_soko_tr_pg_{i:02d}",
                "source": "procgen",
                "width": grid,
                "height": grid,
                "n_boxes": n_boxes,
                "seed": 10000 + i,
                "scramble_steps": scramble,
                "wall_density": 0.08,
            }
        )

    dev: list[dict[str, Any]] = [
        {"task_id": f"gb_soko_dev_auth_v1_{k}", "source": "authored", "level_id": f"starter-authored-v1:{k}"}
        for k in range(1, 4)
    ]
    for i in range(7):
        n_boxes = 2 + (i % 2)
        dev.append(
            {
                "task_id": f"gb_soko_dev_pg_{i:02d}",
                "source": "procgen",
                "width": 8,
                "height": 8,
                "n_boxes": n_boxes,
                "seed": 20000 + i,
                "scramble_steps": 20 + (i % 3) * 8,
                "wall_density": 0.08,
            }
        )

    # Only provably solvable starter-authored-v2 levels enter confirm; v2:4, v2:6, v2:7, v2:8 are
    # exhaustively proven unsolvable from initial state and quarantined in upstream_solvability_audit.json.
    confirm: list[dict[str, Any]] = [
        {"task_id": f"gb_soko_conf_auth_v2_{k}", "source": "authored", "level_id": f"starter-authored-v2:{k}"}
        for k in (1, 2, 3, 5)
    ]
    for i in range(6):
        n_boxes = 2 + (i % 2)
        confirm.append(
            {
                "task_id": f"gb_soko_conf_pg_{i:02d}",
                "source": "procgen",
                "width": 8 if n_boxes == 2 else 9,
                "height": 8 if n_boxes == 2 else 9,
                "n_boxes": n_boxes,
                "seed": 30000 + i,
                "scramble_steps": 24 + (i % 3) * 8,
                "wall_density": 0.08,
            }
        )

    return {"train": train, "dev": dev, "confirm": confirm}


SOKOBAN_SPLITS: dict[str, list[dict[str, Any]]] = _build_sokoban_splits()


def assert_splits_disjoint() -> dict[str, Any]:
    """Verify strict disjointness of task IDs, Hanoi tuples, authored IDs, and procgen seeds."""
    all_ids: set[str] = set()
    hanoi_keys: dict[str, set[tuple[int, int, int, int]]] = {}
    soko_auth: dict[str, set[str]] = {}
    soko_seeds: dict[str, set[int]] = {}

    for sp in ("train", "dev", "confirm"):
        hanoi_keys[sp] = set()
        for item in HANOI_SPLITS[sp]:
            tid = item["task_id"]
            assert tid not in all_ids, f"Duplicate task_id: {tid}"
            all_ids.add(tid)
            hanoi_keys[sp].add((item["n_pegs"], item["n_disks"], item["start_peg"], item["goal_peg"]))

        soko_auth[sp] = set()
        soko_seeds[sp] = set()
        for item in SOKOBAN_SPLITS[sp]:
            tid = item["task_id"]
            assert tid not in all_ids, f"Duplicate task_id: {tid}"
            all_ids.add(tid)
            if item["source"] == "authored":
                soko_auth[sp].add(item["level_id"])
            else:
                soko_seeds[sp].add(int(item["seed"]))

    for a, b in (("train", "dev"), ("train", "confirm"), ("dev", "confirm")):
        assert hanoi_keys[a].isdisjoint(hanoi_keys[b]), f"Hanoi overlap {a}/{b}"
        assert soko_auth[a].isdisjoint(soko_auth[b]), f"Sokoban authored overlap {a}/{b}"
        assert soko_seeds[a].isdisjoint(soko_seeds[b]), f"Sokoban procgen seed overlap {a}/{b}"

    return {
        "disjoint_verified": True,
        "counts": {
            "hanoi": {sp: len(HANOI_SPLITS[sp]) for sp in ("train", "dev", "confirm")},
            "sokoban": {sp: len(SOKOBAN_SPLITS[sp]) for sp in ("train", "dev", "confirm")},
        },
        "confirm_seal_sha256": sha256_json(
            {"hanoi": HANOI_SPLITS["confirm"], "sokoban": SOKOBAN_SPLITS["confirm"]}
        ),
    }
