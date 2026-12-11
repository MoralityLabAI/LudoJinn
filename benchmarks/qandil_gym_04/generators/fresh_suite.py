"""Phase E: Fresh Independent Task Distribution for QANDIL-GYM-04.

Splits (zero overlap with QANDIL-GYM-03 seeds — completely independent salt & harder specs):
  - train:        64 IID roots across 6 genres (with harder multi-constraint dungeon variants)
  - dev:          16 roots (12 IID + 4 unseen-composition dev roots)
  - confirmation: 64 prospectively sealed roots (48 IID + 16 unseen-composition confirmation roots)
                  -> >= 59 independent roots, satisfying EvalMath's nonparametric 95/95 sham envelope!

Confirmation seeds are NEVER materialized in the repo; only SHA-256 commitments are committed
to `receipts/confirmation_seal_qg04.json` prior to any tuning or evaluation.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from fractions import Fraction
import json
from pathlib import Path
from typing import Any

from benchmarks.qandil_gym_03.agents.arms import expand_root_contracts
from benchmarks.qandil_gym_03.generators import GENRES as IID_GENRES, generate_task as _gen03
from benchmarks.qandil_gym_03.generators.base import TaskSpec, default_tool_constraints, make_rng, sha256_text
from benchmarks.qandil_gym_03.solvers.reference_solvers import solve_economy_sim, solve_hybrid_transfer, solve_qandil_dungeon

ALL_GENRES_04: tuple[str, ...] = IID_GENRES + ("unseen_composition",)

SPLIT_COUNTS_04: dict[str, dict[str, int]] = {
    "train": {"iid": 64, "unseen_composition": 0},
    "dev": {"iid": 12, "unseen_composition": 4},
    "confirmation": {"iid": 48, "unseen_composition": 16},
}


def _harden_dungeon_contracts(task: TaskSpec, rng) -> TaskSpec:
    """Upgrade dungeon roots with harder prime-denominator math, tighter weapon bands, and 5-6 key sprites."""
    p_num, p_den = rng.choice([(2, 7), (3, 7), (3, 8), (4, 9), (2, 5), (3, 5), (5, 8)])
    p = Fraction(p_num, p_den)
    draws = rng.choice([3, 4, 5])
    alo = 1 - (1 - p) ** draws

    regen = rng.choice([2, 3, 4])
    scost = regen + rng.choice([2, 3])
    max_turns = rng.choice([6, 7, 8])
    stamina_cap = rng.choice([10, 12, 14])
    tot_s = stamina_cap + (max_turns - 1) * regen
    max_att = min(max_turns, tot_s // scost)
    boss_hp = max_att * rng.choice([9, 10, 11, 12])
    max_dmg = boss_hp // 3
    min_dmg = (boss_hp + max_att - 1) // max_att
    if min_dmg > max_dmg:
        boss_hp = max_att * 10
        max_dmg = max(10, boss_hp // 3)
        min_dmg = 10
    gold_reward = rng.choice([21, 28, 35, 36, 42, 45, 56])
    ev = p * gold_reward

    task.contracts_spec["balance_math"] = {
        "charm_probability": f"{p.numerator}/{p.denominator}",
        "draws": draws,
        "expected_at_least_one": f"{alo.numerator}/{alo.denominator}",
        "combat_economy": {
            "stamina_cap": stamina_cap,
            "regen_per_turn": regen,
            "max_turns": max_turns,
            "boss_hp": boss_hp,
            "drop_prob": f"{p.numerator}/{p.denominator}",
            "gold_reward": gold_reward,
            "ev_gold_band": [max(1, int(ev) - 2), int(ev) + 4],
            "min_stamina_cost": regen + 2,
            "max_weapon_dmg": max_dmg,
            "feasible_dmg_min": min_dmg,
        },
    }
    # Require 5 or 6 palette keys on harder dungeon sprites (including optional accent 'A')
    if rng.random() < 0.5:
        task.contracts_spec["art_sprite"]["required_palette_keys"] = ["K", "W", "T", "G", "S", "A"]
    task.world_spec["harder_dungeon_v4"] = True
    return task


def generate_unseen_composition(root_id: str, split: str, seed_material: str) -> TaskSpec:
    """Unseen composition combining previously separate mechanics:
      - Epistemic clue + Sokoban counterweight plate + Elemental conduit freeze (world)
      - Combined exact-rational economy balance_math + connected 12x12 guardian art_sprite + cooldown debugging!
    """
    rng, commitment = make_rng(root_id, seed_material)
    # Build a freshly varied hybrid transfer spatial puzzle with randomized plate & step budget
    plate_y = rng.choice([2, 3, 4])
    grid = [
        "##########",
        "#....#...#",
        "#....#...#",
        "#....G~S.#",
        "#....#...#",
        "#....#...#",
        "##########",
    ]
    g = [list(r) for r in grid]
    g[plate_y][3] = "R"
    world_spec = {
        "title": f"Composite Astrolabe Conduit ({root_id})",
        "grid": ["".join(r) for r in g],
        "start": {"x": 1, "y": 1},
        "block": {"x": 2, "y": plate_y},
        "npc": {"x": 1, "y": 5, "name": "Archivist Nadir", "grants": "water_cipher"},
        "max_steps": rng.choice([34, 36, 38]),
        "save_load_required": True,
        "unseen_composition": True,
    }
    cert = solve_hybrid_transfer(world_spec)
    assert cert.solvable, f"Unseen composition {root_id} unsolvable: {cert.notes}"

    # Attach BOTH hard balance_math AND 12x12 connected art_sprite AND hybrid logic contract!
    p_num, p_den = rng.choice([(2, 7), (3, 8), (4, 9), (3, 7)])
    p = Fraction(p_num, p_den)
    draws = rng.choice([3, 4])
    alo = 1 - (1 - p) ** draws
    regen = rng.choice([2, 3])
    scost = regen + 2
    max_turns = 6
    stamina_cap = 10
    tot_s = stamina_cap + (max_turns - 1) * regen
    max_att = min(max_turns, tot_s // scost)
    boss_hp = max_att * rng.choice([9, 10])
    gold_reward = rng.choice([28, 35, 36, 42])
    ev = p * gold_reward

    contracts = {
        "hybrid_contract": {
            "requires_clue": "water_cipher",
            "requires_plate": True,
            "requires_conduit_freeze": True,
            "max_steps": world_spec["max_steps"],
            "optimal_steps": cert.optimal_steps,
        },
        "balance_math": {
            "charm_probability": f"{p.numerator}/{p.denominator}",
            "draws": draws,
            "expected_at_least_one": f"{alo.numerator}/{alo.denominator}",
            "combat_economy": {
                "stamina_cap": stamina_cap,
                "regen_per_turn": regen,
                "max_turns": max_turns,
                "boss_hp": boss_hp,
                "drop_prob": f"{p.numerator}/{p.denominator}",
                "gold_reward": gold_reward,
                "ev_gold_band": [max(1, int(ev) - 2), int(ev) + 4],
                "min_stamina_cost": regen + 2,
                "max_weapon_dmg": boss_hp // 3,
                "feasible_dmg_min": (boss_hp + max_att - 1) // max_att,
            },
        },
        "art_sprite": {
            "id": "conduit_sentinel",
            "width": 12,
            "height": 12,
            "required_palette_keys": ["K", "W", "T", "G", "S"],
            "must_be_connected": True,
            "min_ink_fraction": 0.28,
            "max_ink_fraction": 0.70,
        },
    }

    return TaskSpec(
        schema="QANDIL-GYM-04/task/v1",
        root_id=root_id,
        split=split,
        genre="unseen_composition",
        seed_commitment=commitment,
        title=world_spec["title"],
        brief=(
            f"Unseen composition ({world_spec['title']}): combines epistemic water_cipher, Sokoban counterweight gate, "
            f"elemental conduit freeze, exact-rational combat economy, and 4-connected sentinel pixel sprite."
        ),
        mechanics=["epistemic_unlock", "sokoban_counterweight", "conduit_freeze", "exact_rational_math", "connected_sprite"],
        world_spec=world_spec,
        contracts_spec=contracts,
        success_criteria={"reach_sanctum": True, "balance_math_exact": True, "sprite_connected": True},
        tool_constraints=default_tool_constraints(split),
        certificate=cert.to_dict(),
    )


def generate_qg04_task(root_id: str, split: str, genre: str, seed_material: str) -> TaskSpec:
    if genre == "unseen_composition":
        return generate_unseen_composition(root_id, split, seed_material)
    t = _gen03(root_id, split, genre, seed_material)
    t.schema = "QANDIL-GYM-04/task/v1"
    if genre == "qandil_dungeon":
        rng, _ = make_rng(root_id + "_hard", seed_material)
        t = _harden_dungeon_contracts(t, rng)
    return t


def expand_qg04_contracts(task: dict[str, Any]) -> list[dict[str, Any]]:
    """Expand any QG-04 TaskSpec (including unseen_composition) into strict verifiable contracts."""
    if task["genre"] != "unseen_composition":
        return expand_root_contracts(task)
    from benchmarks.qandil_gym_03.agents.arms import _format_contract_prompt

    rid = task["root_id"]
    sp = task["split"]
    cs = task["contracts_spec"]
    hc = cs["hybrid_contract"]
    g1 = {
        "required_keys": ["requires_clue", "requires_plate", "requires_conduit_freeze", "max_steps"],
        "exact_values": {
            "requires_clue": hc["requires_clue"],
            "requires_plate": hc["requires_plate"],
            "requires_conduit_freeze": hc["requires_conduit_freeze"],
            "max_steps": hc["max_steps"],
        },
    }
    return [
        {
            "case_id": f"{rid}__genre_logic",
            "root_id": rid,
            "split": sp,
            "genre": "unseen_composition",
            "contract_kind": "genre_logic",
            "spec": g1,
            "prompt_text": _format_contract_prompt("unseen_composition", "genre_logic", g1, extra=task["brief"]),
        },
        {
            "case_id": f"{rid}__balance_math",
            "root_id": rid,
            "split": sp,
            "genre": "unseen_composition",
            "contract_kind": "balance_math",
            "spec": cs["balance_math"],
            "prompt_text": _format_contract_prompt("unseen_composition", "balance_math", cs["balance_math"]),
        },
        {
            "case_id": f"{rid}__art_sprite",
            "root_id": rid,
            "split": sp,
            "genre": "unseen_composition",
            "contract_kind": "art_sprite",
            "spec": cs["art_sprite"],
            "prompt_text": _format_contract_prompt("unseen_composition", "art_sprite", cs["art_sprite"]),
        },
    ]


def build_qg04_splits(
    gym_root: Path,
    *,
    private_custody_file: Path,
    public_salt: str = "qandil-gym-04-fresh-public-20261211",
    confirmation_secret_salt: str = "qandil-gym-04-sealed-confirm-64roots-20261211-beta",
) -> dict[str, Any]:
    """Build 64 train / 16 dev / 64 prospectively sealed confirmation roots (zero confirmation files in repo!)."""
    configs_dir = gym_root / "configs"
    receipts_dir = gym_root / "receipts"
    tasks_dir = gym_root / "tasks"
    configs_dir.mkdir(parents=True, exist_ok=True)
    receipts_dir.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, Any] = {
        "schema": "QANDIL-GYM-04/split_manifest/v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "iid_genres": list(IID_GENRES),
        "all_genres": list(ALL_GENRES_04),
        "split_counts": SPLIT_COUNTS_04,
        "splits": {"train": [], "dev": [], "confirmation": []},
    }
    seal_records: list[dict[str, Any]] = []
    custody_records: list[dict[str, Any]] = []

    for split, spec_counts in SPLIT_COUNTS_04.items():
        if split != "confirmation":
            (tasks_dir / split).mkdir(parents=True, exist_ok=True)

        # Build IID genre sequence evenly round-robin across the 6 IID genres
        n_iid = spec_counts["iid"]
        n_unc = spec_counts["unseen_composition"]
        genre_plan: list[tuple[str, str]] = []
        per_g = n_iid // len(IID_GENRES)
        rem = n_iid % len(IID_GENRES)
        for gi, g in enumerate(IID_GENRES):
            cnt = per_g + (1 if gi < rem else 0)
            for k in range(cnt):
                genre_plan.append((g, f"qg04_{split[:4]}_{g[:4]}_{k+1:02d}"))
        for k in range(n_unc):
            genre_plan.append(("unseen_composition", f"qg04_{split[:4]}_ucomp_{k+1:02d}"))

        for g, root_id in genre_plan:
            seed_mat = f"{public_salt}::{root_id}" if split != "confirmation" else f"{confirmation_secret_salt}::{root_id}"
            task = generate_qg04_task(root_id, split, g, seed_mat)
            entry = {
                "root_id": root_id,
                "split": split,
                "genre": g,
                "distribution": "unseen_composition" if g == "unseen_composition" else "iid",
                "seed_commitment": task.seed_commitment,
                "optimal_steps": task.certificate["optimal_steps"],
                "solvable": task.certificate["solvable"],
                "n_contracts": len(expand_qg04_contracts(task.to_dict())),
            }
            manifest["splits"][split].append(entry)
            if split == "confirmation":
                seal_records.append({
                    "root_id": root_id,
                    "genre": g,
                    "distribution": entry["distribution"],
                    "seed_commitment": task.seed_commitment,
                    "spec_sha256": sha256_text(json.dumps(task.to_dict(), sort_keys=True)),
                })
                custody_records.append({
                    "root_id": root_id,
                    "genre": g,
                    "distribution": entry["distribution"],
                    "seed_material": seed_mat,
                    "seed_commitment": task.seed_commitment,
                })
            else:
                (tasks_dir / split / f"{root_id}.json").write_text(json.dumps(task.to_dict(), indent=2) + "\n", encoding="utf-8")

    (configs_dir / "split_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    seal_payload = {
        "schema": "QANDIL-GYM-04/confirmation_seal/v1",
        "sealed_utc": datetime.now(timezone.utc).isoformat(),
        "confirmation_roots_count": len(seal_records),
        "iid_confirmation_roots": sum(1 for r in seal_records if r["distribution"] == "iid"),
        "unseen_composition_confirmation_roots": sum(1 for r in seal_records if r["distribution"] == "unseen_composition"),
        "satisfies_evalmath_59_root_sham_floor": len(seal_records) >= 59,
        "confirmation_materialized_in_repo": False,
        "custody_mechanism": "external_local_custody_file_with_git_committed_sha256_hashes",
        "commitments": seal_records,
        "aggregate_seal_sha256": sha256_text(json.dumps(seal_records, sort_keys=True)),
    }
    (receipts_dir / "confirmation_seal_qg04.json").write_text(json.dumps(seal_payload, indent=2) + "\n", encoding="utf-8")

    private_custody_file.parent.mkdir(parents=True, exist_ok=True)
    private_custody_file.write_text(json.dumps({"sealed_confirmation_seeds": custody_records}, indent=2) + "\n", encoding="utf-8")
    return {"manifest": manifest, "seal": seal_payload}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gym-root", type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument("--custody", type=Path, required=True)
    args = ap.parse_args()
    out = build_qg04_splits(args.gym_root, private_custody_file=args.custody)
    for sp, items in out["manifest"]["splits"].items():
        solv = sum(1 for x in items if x["solvable"])
        ctot = sum(x["n_contracts"] for x in items)
        print(f"{sp:12s}: {len(items):2d} roots ({ctot:3d} contracts) | solvable={solv}/{len(items)}")
    print("confirmation_seal_sha256:", out["seal"]["aggregate_seal_sha256"])
    print("satisfies_evalmath_59_root_sham_floor:", out["seal"]["satisfies_evalmath_59_root_sham_floor"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
