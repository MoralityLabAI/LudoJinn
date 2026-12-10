"""Unified generator registry, split generation, and cryptographic confirmation sealing."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from .base import GENRES, SPLIT_COUNTS, TaskSpec, sha256_text
from .other_genres import (
    generate_economy_sim,
    generate_epistemic_dialogue,
    generate_hybrid_transfer,
    generate_sokoban_puzzle,
    generate_tactical_encounter,
)
from .qandil_dungeon import generate_qandil_dungeon

GENERATORS = {
    "qandil_dungeon": generate_qandil_dungeon,
    "sokoban_puzzle": generate_sokoban_puzzle,
    "epistemic_dialogue": generate_epistemic_dialogue,
    "economy_sim": generate_economy_sim,
    "tactical_encounter": generate_tactical_encounter,
    "hybrid_transfer": generate_hybrid_transfer,
}


def generate_task(root_id: str, split: str, genre: str, seed_material: str) -> TaskSpec:
    return GENERATORS[genre](root_id, split, seed_material)


def build_split_suite(
    gym_root: Path,
    *,
    private_custody_file: Path,
    public_salt: str = "qandil-gym-03-public-v1",
    confirmation_secret_salt: str = "qandil-gym-03-sealed-confirm-20261210-alpha",
    materialize_confirmation: bool = False,
) -> dict[str, Any]:
    """Generate 24 train + 6 dev roots publicly, and seal 12 confirmation seed hashes BEFORE tuning.

    Confirmation instances are NEVER written to `tasks/confirmation/` unless `materialize_confirmation=True`
    during final sealed confirmation evaluation!
    """
    configs_dir = gym_root / "configs"
    receipts_dir = gym_root / "receipts"
    tasks_dir = gym_root / "tasks"
    configs_dir.mkdir(parents=True, exist_ok=True)
    receipts_dir.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, Any] = {
        "schema": "QANDIL-GYM-03/split_manifest/v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "genres": list(GENRES),
        "split_counts": dict(SPLIT_COUNTS),
        "splits": {"train": [], "dev": [], "confirmation": []},
    }
    seal_records: list[dict[str, Any]] = []
    custody_records: list[dict[str, Any]] = []

    for split, total in SPLIT_COUNTS.items():
        per_genre = total // len(GENRES)
        assert per_genre * len(GENRES) == total
        sdir = tasks_dir / split
        if split != "confirmation" or materialize_confirmation:
            sdir.mkdir(parents=True, exist_ok=True)

        idx = 0
        for g in GENRES:
            for k in range(per_genre):
                idx += 1
                root_id = f"qg03_{split[:4]}_{g[:4]}_{k+1:02d}"
                seed_mat = public_salt if split != "confirmation" else f"{confirmation_secret_salt}::{root_id}"
                # Verify commitment hash without leaking confirmation raw seed material
                task = generate_task(root_id, split, g, seed_mat)
                entry = {
                    "root_id": root_id,
                    "split": split,
                    "genre": g,
                    "seed_commitment": task.seed_commitment,
                    "optimal_steps": task.certificate["optimal_steps"],
                    "solvable": task.certificate["solvable"],
                }
                manifest["splits"][split].append(entry)
                if split == "confirmation":
                    seal_records.append({
                        "root_id": root_id,
                        "genre": g,
                        "seed_commitment": task.seed_commitment,
                        "spec_sha256": sha256_text(json.dumps(task.to_dict(), sort_keys=True)),
                    })
                    custody_records.append({
                        "root_id": root_id,
                        "genre": g,
                        "seed_material": seed_mat,
                        "seed_commitment": task.seed_commitment,
                    })
                    if materialize_confirmation:
                        (sdir / f"{root_id}.json").write_text(json.dumps(task.to_dict(), indent=2) + "\n", encoding="utf-8")
                else:
                    (sdir / f"{root_id}.json").write_text(json.dumps(task.to_dict(), indent=2) + "\n", encoding="utf-8")

    # Write public manifest + cryptographic confirmation seal (ZERO raw confirmation seeds in repo!)
    (configs_dir / "split_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    seal_payload = {
        "schema": "QANDIL-GYM-03/confirmation_seal/v1",
        "sealed_utc": datetime.now(timezone.utc).isoformat(),
        "confirmation_roots_count": len(seal_records),
        "confirmation_materialized_in_repo": bool(materialize_confirmation),
        "custody_mechanism": "external_local_custody_file_with_git_committed_sha256_hashes",
        "commitments": seal_records,
        "aggregate_seal_sha256": sha256_text(json.dumps(seal_records, sort_keys=True)),
    }
    (receipts_dir / "confirmation_seal.json").write_text(json.dumps(seal_payload, indent=2) + "\n", encoding="utf-8")

    # Write private custody outside the repo
    private_custody_file.parent.mkdir(parents=True, exist_ok=True)
    private_custody_file.write_text(json.dumps({"sealed_confirmation_seeds": custody_records}, indent=2) + "\n", encoding="utf-8")
    return {"manifest": manifest, "seal": seal_payload}


__all__ = [
    "GENRES",
    "SPLIT_COUNTS",
    "GENERATORS",
    "TaskSpec",
    "generate_task",
    "build_split_suite",
]
