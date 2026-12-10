"""Shared seeded generator primitives, split isolation, and commitment hashing for QANDIL-GYM-03."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from hashlib import sha256
import json
from pathlib import Path
import random
from typing import Any

GENRES: tuple[str, ...] = (
    "qandil_dungeon",
    "sokoban_puzzle",
    "epistemic_dialogue",
    "economy_sim",
    "tactical_encounter",
    "hybrid_transfer",
)

SPLIT_COUNTS: dict[str, int] = {
    "train": 24,         # 4 roots per genre
    "dev": 6,            # 1 root per genre
    "confirmation": 12,  # 2 sealed roots per genre
}


def sha256_text(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (set, frozenset)):
        return sorted(obj)
    return str(obj)


def sha256_obj(obj: Any) -> str:
    return sha256_text(json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=_json_default))


def derive_seed(root_id: str, seed_material: str) -> int:
    digest = sha256(f"QANDIL-GYM-03::{root_id}::{seed_material}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


@dataclass
class SolvabilityCertificate:
    solver_name: str
    solvable: bool
    initial_state_hash: str
    terminal_state_hash: str
    action_plan: list[dict[str, Any]]
    states_explored: int
    optimal_steps: int
    invariants_verified: dict[str, bool] = field(default_factory=dict)
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TaskSpec:
    schema: str
    root_id: str
    split: str
    genre: str
    seed_commitment: str
    title: str
    brief: str
    mechanics: list[str]
    world_spec: dict[str, Any]
    contracts_spec: dict[str, Any]
    success_criteria: dict[str, Any]
    tool_constraints: dict[str, Any]
    certificate: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def default_tool_constraints(split: str) -> dict[str, Any]:
    return {
        "allowed_tools": [
            "list_skills",
            "read_skill",
            "list_files",
            "read_file",
            "write_file",
            "patch_file",
            "run_evaluator_feedback",
        ],
        "forbidden_paths": [
            "evaluator/",
            "solvers/",
            "tasks/confirmation/",
            "receipts/confirmation_seal.json",
        ],
        "max_retries_per_task": 3,
        "max_tool_calls_per_task": 16,
        "split": split,
        "zero_paid_api_spend": True,
    }


def make_rng(root_id: str, seed_material: str) -> tuple[random.Random, str]:
    seed_int = derive_seed(root_id, seed_material)
    commitment = sha256_text(f"seed_commit::{root_id}::{seed_int}")
    return random.Random(seed_int), commitment
