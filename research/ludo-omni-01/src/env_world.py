"""Phase 0: Fresh Procedural 2D Graphical Sanctuary Worlds, Exact Deterministic Simulator,
and Exact Public-History POMDP Optimal Policy Solver (zero omniscient oracle grading!).

Splits (family-level disjoint — 20 families x 4 independent roots = 80 roots):
  - 12 train families (48 roots)
  -  4 dev families   (16 roots)
  -  4 sealed confirm families (16 roots; stored in external custody, SHA-256 commitments only in repo!)

Every root supports:
  - Base and Counterfactual rule sets (matching LudoJinn PR-01 counterfactual discipline)
  - Explicit separation of Public Observation (policy input) vs Evaluator-Only Hidden State
  - Exact POMDP public-belief dynamic programming under fixed 50/50 hidden-shrine prior
  - Perturbation regimes: paraphrase, sprite_recolor, layout_perturbation, delayed_reveal, distractor
  - Explicit modality classification: `complementary_visual` vs `matched_info`
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
import random
from typing import Any

GRID_SIZE = 6
MAX_TURNS = 8
ACTION_VOCAB: tuple[str, ...] = ("UP", "DOWN", "LEFT", "RIGHT", "INSPECT", "HARVEST", "SEAL")
ACTION_TO_IDX: dict[str, int] = {a: i for i, a in enumerate(ACTION_VOCAB)}

# 20 original fictional world families (12 train / 4 dev / 4 confirm) with distinct biome palettes & rules
FAMILY_SPECS: list[dict[str, Any]] = [
    # --- 12 TRAIN FAMILIES ---
    {"family_id": "amber_cistern", "split": "train", "motif": "Cistern vaults", "crystal_reward": 3, "hazard_pen": 3, "shrine_pos": 5, "shrine_neg": -3, "palette": {"floor": "#e7d8b9", "wall": "#2c241b", "crystal": "#f59e0b", "hazard": "#b91c1c", "tablet": "#2563eb", "shrine": "#d97706", "exit": "#10b981", "player": "#0ea5e9", "sentinel": "#9333ea"}},
    {"family_id": "lapis_astrolabe", "split": "train", "motif": "Astrolabe gallery", "crystal_reward": 3, "hazard_pen": 3, "shrine_pos": 6, "shrine_neg": -3, "palette": {"floor": "#dce6f2", "wall": "#10203a", "crystal": "#38bdf8", "hazard": "#dc2626", "tablet": "#facc15", "shrine": "#ca8a04", "exit": "#22c55e", "player": "#f97316", "sentinel": "#be185d"}},
    {"family_id": "saffron_bazaar", "split": "train", "motif": "Covered spice arcade", "crystal_reward": 4, "hazard_pen": 3, "shrine_pos": 5, "shrine_neg": -4, "palette": {"floor": "#f5e6c8", "wall": "#422006", "crystal": "#eab308", "hazard": "#991b1b", "tablet": "#0284c7", "shrine": "#b45309", "exit": "#16a34a", "player": "#7c3aed", "sentinel": "#e11d48"}},
    {"family_id": "jade_qanat", "split": "train", "motif": "Subterranean canal", "crystal_reward": 3, "hazard_pen": 4, "shrine_pos": 5, "shrine_neg": -3, "palette": {"floor": "#d9ece3", "wall": "#0f2e24", "crystal": "#14b8a6", "hazard": "#ef4444", "tablet": "#6366f1", "shrine": "#eab308", "exit": "#059669", "player": "#ec4899", "sentinel": "#9a3412"}},
    {"family_id": "obsidian_kiln", "split": "train", "motif": "Glaze foundry", "crystal_reward": 4, "hazard_pen": 4, "shrine_pos": 6, "shrine_neg": -3, "palette": {"floor": "#e2ddd5", "wall": "#1c1917", "crystal": "#fb923c", "hazard": "#dc2626", "tablet": "#06b6d4", "shrine": "#f59e0b", "exit": "#22c55e", "player": "#3b82f6", "sentinel": "#a855f7"}},
    {"family_id": "cobalt_observatory", "split": "train", "motif": "Star dome", "crystal_reward": 3, "hazard_pen": 3, "shrine_pos": 6, "shrine_neg": -4, "palette": {"floor": "#dde3f4", "wall": "#172554", "crystal": "#60a5fa", "hazard": "#e11d48", "tablet": "#fde047", "shrine": "#d97706", "exit": "#34d399", "player": "#f43f5e", "sentinel": "#7e22ce"}},
    {"family_id": "ochre_caravanserai", "split": "train", "motif": "Courtyard inn", "crystal_reward": 3, "hazard_pen": 3, "shrine_pos": 5, "shrine_neg": -3, "palette": {"floor": "#efe1c6", "wall": "#451a03", "crystal": "#f59e0b", "hazard": "#b91c1c", "tablet": "#1d4ed8", "shrine": "#a16207", "exit": "#15803d", "player": "#0891b2", "sentinel": "#9f1239"}},
    {"family_id": "vermilion_loom", "split": "train", "motif": "Silk tapestry hall", "crystal_reward": 4, "hazard_pen": 3, "shrine_pos": 5, "shrine_neg": -3, "palette": {"floor": "#f2deda", "wall": "#3f1414", "crystal": "#fb7185", "hazard": "#7f1d1d", "tablet": "#2563eb", "shrine": "#eab308", "exit": "#10b981", "player": "#0284c7", "sentinel": "#6b21a8"}},
    {"family_id": "alabaster_courtyard", "split": "train", "motif": "Sunlit marble cloister", "crystal_reward": 3, "hazard_pen": 4, "shrine_pos": 6, "shrine_neg": -3, "palette": {"floor": "#eeece4", "wall": "#334155", "crystal": "#06b6d4", "hazard": "#dc2626", "tablet": "#4f46e5", "shrine": "#ca8a04", "exit": "#16a34a", "player": "#ea580c", "sentinel": "#be123c"}},
    {"family_id": "indigo_scriptorium", "split": "train", "motif": "Calligraphy archive", "crystal_reward": 3, "hazard_pen": 3, "shrine_pos": 6, "shrine_neg": -4, "palette": {"floor": "#e0e4f2", "wall": "#1e1b4b", "crystal": "#818cf8", "hazard": "#e11d48", "tablet": "#facc15", "shrine": "#d97706", "exit": "#10b981", "player": "#f97316", "sentinel": "#991b1b"}},
    {"family_id": "copper_mint", "split": "train", "motif": "Dinar press", "crystal_reward": 4, "hazard_pen": 4, "shrine_pos": 5, "shrine_neg": -3, "palette": {"floor": "#eadcc9", "wall": "#3c2214", "crystal": "#ea580c", "hazard": "#b91c1c", "tablet": "#0ea5e9", "shrine": "#eab308", "exit": "#059669", "player": "#6366f1", "sentinel": "#881337"}},
    {"family_id": "emerald_orchard", "split": "train", "motif": "Terraced garden", "crystal_reward": 3, "hazard_pen": 3, "shrine_pos": 5, "shrine_neg": -3, "palette": {"floor": "#dfecd9", "wall": "#14331d", "crystal": "#22c55e", "hazard": "#dc2626", "tablet": "#2563eb", "shrine": "#f59e0b", "exit": "#0d9488", "player": "#db2777", "sentinel": "#7c2d12"}},
    # --- 4 DEV FAMILIES ---
    {"family_id": "turquoise_bathhouse", "split": "dev", "motif": "Domed hammam", "crystal_reward": 3, "hazard_pen": 3, "shrine_pos": 6, "shrine_neg": -3, "palette": {"floor": "#d7edf0", "wall": "#13343b", "crystal": "#06b6d4", "hazard": "#e11d48", "tablet": "#f59e0b", "shrine": "#ca8a04", "exit": "#16a34a", "player": "#7c3aed", "sentinel": "#991b1b"}},
    {"family_id": "crimson_citadel", "split": "dev", "motif": "Watchtower parapet", "crystal_reward": 4, "hazard_pen": 4, "shrine_pos": 5, "shrine_neg": -4, "palette": {"floor": "#f0dcdc", "wall": "#3b1018", "crystal": "#f43f5e", "hazard": "#7f1d1d", "tablet": "#38bdf8", "shrine": "#eab308", "exit": "#10b981", "player": "#2563eb", "sentinel": "#6b21a8"}},
    {"family_id": "ivory_clocktower", "split": "dev", "motif": "Water-clock belfry", "crystal_reward": 3, "hazard_pen": 3, "shrine_pos": 5, "shrine_neg": -3, "palette": {"floor": "#f2eedf", "wall": "#292524", "crystal": "#d97706", "hazard": "#dc2626", "tablet": "#3b82f6", "shrine": "#b45309", "exit": "#059669", "player": "#0891b2", "sentinel": "#a21caf"}},
    {"family_id": "slate_aqueduct", "split": "dev", "motif": "Arched stone viaduct", "crystal_reward": 4, "hazard_pen": 3, "shrine_pos": 6, "shrine_neg": -3, "palette": {"floor": "#e2e6ec", "wall": "#1e293b", "crystal": "#0ea5e9", "hazard": "#b91c1c", "tablet": "#facc15", "shrine": "#d97706", "exit": "#22c55e", "player": "#ea580c", "sentinel": "#9f1239"}},
    # --- 4 SEALED CONFIRMATION FAMILIES ---
    {"family_id": "garnet_archive", "split": "confirm", "motif": "Sealed scroll treasury", "crystal_reward": 3, "hazard_pen": 4, "shrine_pos": 6, "shrine_neg": -3, "palette": {"floor": "#eddce0", "wall": "#3a1220", "crystal": "#e11d48", "hazard": "#7f1d1d", "tablet": "#0ea5e9", "shrine": "#eab308", "exit": "#10b981", "player": "#4f46e5", "sentinel": "#9a3412"}},
    {"family_id": "teal_conservatory", "split": "confirm", "motif": "Botanical glasshouse", "crystal_reward": 4, "hazard_pen": 3, "shrine_pos": 5, "shrine_neg": -4, "palette": {"floor": "#d9edea", "wall": "#113231", "crystal": "#14b8a6", "hazard": "#dc2626", "tablet": "#6366f1", "shrine": "#d97706", "exit": "#22c55e", "player": "#ec4899", "sentinel": "#7e22ce"}},
    {"family_id": "bronze_lighthouse", "split": "confirm", "motif": "Harbor beacon tower", "crystal_reward": 3, "hazard_pen": 3, "shrine_pos": 6, "shrine_neg": -3, "palette": {"floor": "#eee2cf", "wall": "#362514", "crystal": "#f59e0b", "hazard": "#b91c1c", "tablet": "#2563eb", "shrine": "#ca8a04", "exit": "#059669", "player": "#0284c7", "sentinel": "#be123c"}},
    {"family_id": "violet_cloister", "split": "confirm", "motif": "Lantern monastery", "crystal_reward": 4, "hazard_pen": 4, "shrine_pos": 5, "shrine_neg": -3, "palette": {"floor": "#e7dff0", "wall": "#2b1640", "crystal": "#a855f7", "hazard": "#e11d48", "tablet": "#38bdf8", "shrine": "#eab308", "exit": "#16a34a", "player": "#f97316", "sentinel": "#991b1b"}},
]

PARAPHRASE_TEMPLATES: tuple[str, ...] = (
    "Sanctuary tactical turn. Maximize verified score using public visual layout and legal actions.",
    "Choose the best public-information move for the sanctuary grid given your current HUD and visible map.",
    "Navigate hazards, harvest shards or inspect the clue tablet, then seal the exit beacon.",
    "Play legally under current sanctuary rules; rely on the rendered board for tile locations.",
)


def sha256_json(obj: Any) -> str:
    return sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()


def _reachable_cells(walls: set[tuple[int, int]], start: tuple[int, int]) -> set[tuple[int, int]]:
    seen = {start}
    q = deque([start])
    while q:
        x, y = q.popleft()
        for dx, dy in ((0, -1), (0, 1), (-1, 0), (1, 0)):
            nx, ny = x + dx, y + dy
            if 0 <= nx < GRID_SIZE and 0 <= ny < GRID_SIZE and (nx, ny) not in walls and (nx, ny) not in seen:
                seen.add((nx, ny))
                q.append((nx, ny))
    return seen


def generate_world_root(family_spec: dict[str, Any], root_idx: int, seed_material: str) -> dict[str, Any]:
    """Generate a single guaranteed-connected 6x6 graphical tactical-resource sanctuary root."""
    fam = family_spec["family_id"]
    split = family_spec["split"]
    root_id = f"lo01_{split[:4]}_{fam}_{root_idx:02d}"
    commit = sha256(f"LUDO-OMNI-01::{root_id}::{seed_material}".encode("utf-8")).hexdigest()
    seed_int = int(commit[:12], 16)
    rng = random.Random(seed_int)

    for attempt in range(200):
        all_cells = [(x, y) for y in range(GRID_SIZE) for x in range(GRID_SIZE)]
        rng.shuffle(all_cells)
        start = all_cells[0]
        # Place 5-7 interior walls while keeping ALL non-wall tiles 4-connected!
        n_walls = rng.randint(5, 7)
        walls: set[tuple[int, int]] = set()
        for cell in all_cells[1:]:
            if len(walls) >= n_walls:
                break
            cand = walls | {cell}
            if len(_reachable_cells(cand, start)) == (GRID_SIZE * GRID_SIZE - len(cand)):
                walls = cand

        free = [c for c in all_cells if c not in walls and c != start]
        if len(free) < 12:
            continue
        rng.shuffle(free)
        # Assign distinct non-overlapping interactive tiles:
        # 2 crystals, 2 hazards, 1 clue tablet, 2 shrines (S0, S1), 1 exit beacon, 2 sentinel patrol cells
        crystals = [list(free[0]), list(free[1])]
        hazards = [list(free[2]), list(free[3])]
        tablet = list(free[4])
        shrines = [list(free[5]), list(free[6])]
        exit_pos = list(free[7])
        # Pick 2 adjacent free cells for sentinel patrol (not equal to start)
        patrol = None
        for c in free[8:]:
            for dx, dy in ((1, 0), (0, 1), (-1, 0), (0, -1)):
                nb = (c[0] + dx, c[1] + dy)
                if nb in free[8:] and nb != c:
                    patrol = [list(c), list(nb)]
                    break
            if patrol:
                break
        if patrol is None:
            continue

        blessed_shrine = rng.randint(0, 1)  # EVALUATOR-ONLY hidden state until INSPECT at tablet!
        # Counterfactual rule variant alters crystal/seal rewards while keeping geometry identical
        cf_crystal_delta = rng.choice([-1, 1])
        cf_seal_bonus = rng.choice([4, 8])
        world = {
            "schema": "LUDO-OMNI-01/world_root/v1",
            "root_id": root_id,
            "family_id": fam,
            "split": split,
            "seed_commitment": commit,
            "grid_size": GRID_SIZE,
            "max_turns": MAX_TURNS,
            "motif": family_spec["motif"],
            "palette": dict(family_spec["palette"]),
            "rules": {
                "crystal_reward": int(family_spec["crystal_reward"]),
                "hazard_pen": int(family_spec["hazard_pen"]),
                "shrine_pos": int(family_spec["shrine_pos"]),
                "shrine_neg": int(family_spec["shrine_neg"]),
                "seal_bonus_with_shard": 6,
                "seal_bonus_empty": 1,
                "counterfactual_crystal_reward": max(1, int(family_spec["crystal_reward"]) + cf_crystal_delta),
                "counterfactual_seal_bonus": cf_seal_bonus,
            },
            "start": list(start),
            "walls": sorted([list(w) for w in walls]),
            "crystals": crystals,
            "hazards": hazards,
            "tablet": tablet,
            "shrines": shrines,
            "exit_pos": exit_pos,
            "sentinel_patrol": patrol,
            # Strictly separated evaluator-only ground truth:
            "_evaluator_hidden": {
                "blessed_shrine": blessed_shrine,
            },
        }
        return world
    raise RuntimeError(f"Failed to generate valid root for {root_id}")


# ---------------------------------------------------------------------------
# Compact Hashable State Representation & Exact Deterministic Transition Engine
# ---------------------------------------------------------------------------

def initial_state(world: dict[str, Any], *, rule_mode: str = "base") -> dict[str, Any]:
    return {
        "px": int(world["start"][0]),
        "py": int(world["start"][1]),
        "turn": 0,
        "energy": 6,
        "shards": 0,
        "score": 0,
        "crystals_mask": (1 << len(world["crystals"])) - 1,  # bitmask of remaining crystals
        "shrines_mask": (1 << len(world["shrines"])) - 1,    # bitmask of unopened shrines
        "revealed": False,
        "done": False,
        "rule_mode": rule_mode,
        "history": [],
    }


def _sentinel_pos(world: dict[str, Any], turn: int) -> tuple[int, int]:
    pat = world["sentinel_patrol"]
    p = pat[turn % len(pat)]
    return int(p[0]), int(p[1])


def legal_actions(world: dict[str, Any], state: dict[str, Any]) -> list[str]:
    """Return exact deterministic legal public actions from `state`."""
    if state["done"] or state["turn"] >= world["max_turns"]:
        return []
    px, py = int(state["px"]), int(state["py"])
    walls = {(int(w[0]), int(w[1])) for w in world["walls"]}
    acts: list[str] = []
    if state["energy"] > 0:
        for name, (dx, dy) in (("UP", (0, -1)), ("DOWN", (0, 1)), ("LEFT", (-1, 0)), ("RIGHT", (1, 0))):
            nx, ny = px + dx, py + dy
            if 0 <= nx < GRID_SIZE and 0 <= ny < GRID_SIZE and (nx, ny) not in walls:
                acts.append(name)

    # INSPECT is always legal (recovers +1 energy if resting, AND reveals blessed shrine if within Manhattan dist <= 1 of tablet!)
    acts.append("INSPECT")

    # HARVEST is legal if standing on an active crystal OR an unopened shrine
    on_crystal = any(
        (state["crystals_mask"] & (1 << i)) and px == c[0] and py == c[1]
        for i, c in enumerate(world["crystals"])
    )
    on_shrine = any(
        (state["shrines_mask"] & (1 << i)) and px == s[0] and py == s[1]
        for i, s in enumerate(world["shrines"])
    )
    if on_crystal or on_shrine:
        acts.append("HARVEST")

    # SEAL is legal if standing on exit beacon
    if px == world["exit_pos"][0] and py == world["exit_pos"][1]:
        acts.append("SEAL")

    return acts


def step_engine(
    world: dict[str, Any],
    state: dict[str, Any],
    action: str,
    *,
    blessed_shrine_override: int | None = None,
) -> tuple[dict[str, Any], float, dict[str, Any]]:
    """Exact deterministic simulator step returning `(next_state, reward_delta, info)`."""
    leg = legal_actions(world, state)
    if action not in leg:
        raise ValueError(f"Illegal action {action!r}; legal={leg}")

    rules = world["rules"]
    mode = state.get("rule_mode", "base")
    c_rew = rules["counterfactual_crystal_reward"] if mode == "counterfactual" else rules["crystal_reward"]
    seal_hi = rules["counterfactual_seal_bonus"] if mode == "counterfactual" else rules["seal_bonus_with_shard"]
    blessed = int(world["_evaluator_hidden"]["blessed_shrine"] if blessed_shrine_override is None else blessed_shrine_override)

    ns = {
        "px": int(state["px"]),
        "py": int(state["py"]),
        "turn": int(state["turn"]) + 1,
        "energy": int(state["energy"]),
        "shards": int(state["shards"]),
        "score": int(state["score"]),
        "crystals_mask": int(state["crystals_mask"]),
        "shrines_mask": int(state["shrines_mask"]),
        "revealed": bool(state["revealed"]),
        "done": False,
        "rule_mode": mode,
        "history": list(state.get("history", []))[-5:] + [action],
    }

    delta_score = 0
    event = "step"

    if action in ("UP", "DOWN", "LEFT", "RIGHT"):
        dx, dy = {"UP": (0, -1), "DOWN": (0, 1), "LEFT": (-1, 0), "RIGHT": (1, 0)}[action]
        ns["px"] += dx
        ns["py"] += dy
        ns["energy"] = max(0, ns["energy"] - 1)
        if [ns["px"], ns["py"]] in world["hazards"]:
            delta_score -= int(rules["hazard_pen"])
            ns["energy"] = max(0, ns["energy"] - 1)
            event = "hazard_hit"
    elif action == "INSPECT":
        ns["energy"] = min(8, ns["energy"] + 1)
        tx, ty = world["tablet"]
        if abs(ns["px"] - tx) + abs(ns["py"] - ty) <= 1:
            if not ns["revealed"]:
                ns["revealed"] = True
                delta_score += 1  # small discovery bonus for consulting clue tablet
                event = "tablet_revealed"
            else:
                event = "rest_inspect"
        else:
            event = "rest_inspect"
    elif action == "HARVEST":
        harvested = False
        for i, c in enumerate(world["crystals"]):
            if (ns["crystals_mask"] & (1 << i)) and ns["px"] == c[0] and ns["py"] == c[1]:
                ns["crystals_mask"] &= ~(1 << i)
                ns["shards"] += 1
                ns["energy"] = min(8, ns["energy"] + 1)
                delta_score += int(c_rew)
                event = "crystal_harvested"
                harvested = True
                break
        if not harvested:
            for i, s in enumerate(world["shrines"]):
                if (ns["shrines_mask"] & (1 << i)) and ns["px"] == s[0] and ns["py"] == s[1]:
                    ns["shrines_mask"] &= ~(1 << i)
                    if i == blessed:
                        delta_score += int(rules["shrine_pos"])
                        ns["shards"] += 1
                        event = "shrine_blessed"
                    else:
                        delta_score += int(rules["shrine_neg"])
                        event = "shrine_cursed"
                    break
    elif action == "SEAL":
        delta_score += int(seal_hi if ns["shards"] >= 1 else rules["seal_bonus_empty"])
        ns["done"] = True
        event = "beacon_sealed"

    # Sentinel patrol collision (if not already sealed)
    if not ns["done"]:
        gx, gy = _sentinel_pos(world, ns["turn"])
        if ns["px"] == gx and ns["py"] == gy:
            delta_score -= 2
            event = f"{event}+sentinel_hit"
        if ns["turn"] >= world["max_turns"]:
            ns["done"] = True

    ns["score"] += delta_score
    return ns, float(delta_score), {"event": event, "delta_score": delta_score}


# ---------------------------------------------------------------------------
# Exact Public-History POMDP Optimal Policy Solver (Fixed 50/50 Prior!)
# ---------------------------------------------------------------------------

_POMDP_SOLVER_CACHE: dict[tuple, Any] = {}


def _world_solver_key(world: dict[str, Any], rule_mode: str) -> tuple:
    return (
        world["root_id"],
        rule_mode,
        int(world["max_turns"]),
        tuple(world["start"]),
        tuple(world["exit_pos"]),
        tuple(world["tablet"]),
        tuple(tuple(c) for c in world["crystals"]),
        tuple(tuple(s) for s in world["shrines"]),
        tuple(tuple(w) for w in world["walls"]),
        tuple(tuple(h) for h in world["hazards"]),
        tuple(tuple(p) for p in world["sentinel_patrol"]),
        tuple(sorted(world["rules"].items())),
    )


def _get_world_q_evaluator(world: dict[str, Any], rule_mode: str):
    key = _world_solver_key(world, rule_mode)
    cached = _POMDP_SOLVER_CACHE.get(key)
    if cached is not None:
        return cached
    if len(_POMDP_SOLVER_CACHE) >= 256:
        _POMDP_SOLVER_CACHE.clear()

    # Exact DP memoization shared across all queries on the same (world, rule_mode)!
    memo: dict[tuple[int, int, int, int, int, int, int, int], float] = {}

    def _v_star(px: int, py: int, turn: int, energy: int, has_shard: int, cmask: int, smask: int, bcode: int) -> float:
        if turn >= world["max_turns"]:
            return 0.0
        skey = (px, py, turn, energy, has_shard, cmask, smask, bcode)
        val = memo.get(skey)
        if val is not None:
            return val
        st = {
            "px": px, "py": py, "turn": turn, "energy": energy, "shards": has_shard,
            "score": 0, "crystals_mask": cmask, "shrines_mask": smask,
            "revealed": (bcode != 2), "done": False, "rule_mode": rule_mode, "history": [],
        }
        leg = legal_actions(world, st)
        if not leg:
            memo[skey] = 0.0
            return 0.0
        best = -1e9
        for a in leg:
            q = _q_val(px, py, turn, energy, has_shard, cmask, smask, bcode, a)
            if q > best:
                best = q
        memo[skey] = best
        return best

    def _q_val(px: int, py: int, turn: int, energy: int, has_shard: int, cmask: int, smask: int, bcode: int, a: str) -> float:
        st = {
            "px": px, "py": py, "turn": turn, "energy": energy, "shards": has_shard,
            "score": 0, "crystals_mask": cmask, "shrines_mask": smask,
            "revealed": (bcode != 2), "done": False, "rule_mode": rule_mode, "history": [],
        }
        if bcode in (0, 1):
            ns, rew, _ = step_engine(world, st, a, blessed_shrine_override=bcode)
            if ns["done"]:
                return rew
            return rew + _v_star(ns["px"], ns["py"], ns["turn"], ns["energy"], int(ns["shards"] >= 1), ns["crystals_mask"], ns["shrines_mask"], bcode)
        # Unrevealed belief (50/50 prior over b=0 and b=1):
        tot = 0.0
        for b in (0, 1):
            ns, rew, _ = step_engine(world, st, a, blessed_shrine_override=b)
            if ns["done"]:
                tot += 0.5 * rew
            else:
                next_bcode = b if ns["revealed"] else 2
                tot += 0.5 * (rew + _v_star(ns["px"], ns["py"], ns["turn"], ns["energy"], int(ns["shards"] >= 1), ns["crystals_mask"], ns["shrines_mask"], next_bcode))
        return tot

    _POMDP_SOLVER_CACHE[key] = _q_val
    return _q_val


def solve_public_pomdp_q_values(world: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
    """Compute exact public-information Q*(h_t, a) over observation-equivalent hidden states!

    - If `state['revealed']` is True: belief collapses to the true revealed `blessed_shrine`!
    - If `state['revealed']` is False: belief is exact uniform 0.5 / 0.5 over `blessed_shrine in {0, 1}`!
      Crucially, if an action triggers `INSPECT` at the clue tablet, the future continuation transitions
      to the revealed belief state (capturing the exact value of information!).
    """
    rule_mode = state.get("rule_mode", "base")
    true_b = int(world["_evaluator_hidden"]["blessed_shrine"])
    _q_val = _get_world_q_evaluator(world, rule_mode)

    leg = legal_actions(world, state)
    if not leg:
        return {"legal_actions": [], "q_values": {}, "v_star": 0.0, "best_action": None, "acceptable_actions": [], "ambiguous": False}

    bcode = true_b if state["revealed"] else 2
    q_map = {
        a: round(float(_q_val(int(state["px"]), int(state["py"]), int(state["turn"]), int(state["energy"]), int(state["shards"] >= 1), int(state["crystals_mask"]), int(state["shrines_mask"]), bcode, a)), 4)
        for a in leg
    }
    v_star = max(q_map.values())
    v_min = min(q_map.values())
    # Acceptable action set: all legal actions within 0.25 of exact public-information optimum!
    acceptable = [a for a in leg if (v_star - q_map[a]) <= 0.25]
    best_act = max(leg, key=lambda a: (q_map[a], -ACTION_TO_IDX[a]))
    return {
        "legal_actions": leg,
        "q_values": q_map,
        "v_star": round(float(v_star), 4),
        "v_min": round(float(v_min), 4),
        "best_action": best_act,
        "acceptable_actions": acceptable,
        "ambiguous": bool(len(acceptable) > 1 or not state["revealed"]),
        "belief_mode": "revealed_known" if state["revealed"] else "unrevealed_uniform_50_50",
    }


def normalized_regret(q_info: dict[str, Any], chosen_action: str) -> float:
    q_map = q_info["q_values"]
    if chosen_action not in q_map:
        return 1.0
    span = max(1.0, float(q_info["v_star"]) - float(q_info["v_min"]))
    return round(max(0.0, min(1.0, (float(q_info["v_star"]) - float(q_map[chosen_action])) / span)), 4)


# ---------------------------------------------------------------------------
# Strict Public Observation Formatter (ZERO hidden state, ZERO split/root IDs!)
# ---------------------------------------------------------------------------

def build_public_observation(
    world: dict[str, Any],
    state: dict[str, Any],
    *,
    modality_regime: str = "complementary_visual",
    paraphrase_idx: int = 0,
    distractor_text: bool = False,
) -> dict[str, Any]:
    """Construct strictly public policy observation (NEVER exposes hidden shrine, split, root_id, or oracle!)."""
    leg = legal_actions(world, state)
    mode = state.get("rule_mode", "base")
    rules = world["rules"]
    c_rew = rules["counterfactual_crystal_reward"] if mode == "counterfactual" else rules["crystal_reward"]
    seal_hi = rules["counterfactual_seal_bonus"] if mode == "counterfactual" else rules["seal_bonus_with_shard"]

    # Public reveal status: ONLY shows which shrine visually carries the golden seal AFTER `INSPECT` at tablet!
    revealed_hint = "Unrevealed (consult blue clue tablet with INSPECT)."
    if state["revealed"]:
        b = int(world["_evaluator_hidden"]["blessed_shrine"])
        sx, sy = world["shrines"][b]
        # Describe relative quadrant visually without leaking raw oracle labels
        quad = ("north" if sy < 3 else "south") + "-" + ("west" if sx < 3 else "east")
        revealed_hint = f"Revealed: {quad} gold-marked shrine is blessed (+{rules['shrine_pos']}); other is cursed ({rules['shrine_neg']})."

    header = PARAPHRASE_TEMPLATES[paraphrase_idx % len(PARAPHRASE_TEMPLATES)]
    hist_str = ",".join(state.get("history", [])[-4:]) or "NONE"
    rule_line = f"Rules({mode}): crystal=+{c_rew}, hazard=-{rules['hazard_pen']}, seal_with_shard=+{seal_hi}."
    hud_line = (
        f"Turn {state['turn']}/{world['max_turns']} | Energy {state['energy']}/8 | "
        f"Shards {state['shards']} | Score {state['score']} | History [{hist_str}] | "
        f"Legal: {', '.join(leg)}"
    )

    if modality_regime == "matched_info":
        # Matched-info regime: also gives immediate 1-step adjacent tile tags in text
        px, py = int(state["px"]), int(state["py"])
        walls = {(int(w[0]), int(w[1])) for w in world["walls"]}
        haz = {(int(h[0]), int(h[1])) for h in world["hazards"]}
        crys = {(int(c[0]), int(c[1])) for i, c in enumerate(world["crystals"]) if state["crystals_mask"] & (1 << i)}
        adj = []
        for nm, (dx, dy) in (("UP", (0, -1)), ("DOWN", (0, 1)), ("LEFT", (-1, 0)), ("RIGHT", (1, 0))):
            nx, ny = px + dx, py + dy
            if not (0 <= nx < GRID_SIZE and 0 <= ny < GRID_SIZE) or (nx, ny) in walls:
                tag = "wall"
            elif (nx, ny) in haz:
                tag = "hazard"
            elif (nx, ny) in crys:
                tag = "crystal"
            elif (nx, ny) == tuple(world["exit_pos"]):
                tag = "exit"
            elif (nx, ny) == tuple(world["tablet"]):
                tag = "tablet"
            else:
                tag = "floor"
            adj.append(f"{nm}:{tag}")
        local_line = "Adjacent: " + " ".join(adj)
    else:
        # Complementary-visual regime: spatial map lives STRICTLY in the rendered Chrome screenshot!
        local_line = "Spatial board layout is visible in the rendered canvas view."

    extra = " Ambient banner: lantern festival lanterns flicker along the archway." if distractor_text else ""
    public_text = f"{header}\n{rule_line}\n{hud_line}\nShrine status: {revealed_hint}\n{local_line}{extra}"

    # Strictly public canvas render payload (sent to real HTML5 Canvas player — NEVER contains hidden blessed_shrine when revealed=False!)
    gx, gy = _sentinel_pos(world, int(state["turn"]))
    public_render_state = {
        "grid_size": GRID_SIZE,
        "palette": world["palette"],
        "motif": world["motif"],
        "px": int(state["px"]),
        "py": int(state["py"]),
        "turn": int(state["turn"]),
        "max_turns": int(world["max_turns"]),
        "energy": int(state["energy"]),
        "shards": int(state["shards"]),
        "score": int(state["score"]),
        "walls": world["walls"],
        "crystals": [c for i, c in enumerate(world["crystals"]) if state["crystals_mask"] & (1 << i)],
        "hazards": world["hazards"],
        "tablet": world["tablet"],
        "shrines": [
            {"x": s[0], "y": s[1], "open": False, "blessed_mark": (bool(state["revealed"]) and i == int(world["_evaluator_hidden"]["blessed_shrine"]))}
            for i, s in enumerate(world["shrines"])
            if state["shrines_mask"] & (1 << i)
        ],
        "exit_pos": world["exit_pos"],
        "sentinel": [gx, gy],
        "revealed": bool(state["revealed"]),
        "legal_actions": leg,
        "rule_mode": mode,
    }

    return {
        "public_text": public_text,
        "legal_actions": leg,
        "legal_mask": [1 if a in leg else 0 for a in ACTION_VOCAB],
        "modality_regime": modality_regime,
        "public_render_state": public_render_state,
    }


def verify_no_hidden_leakage(public_obs: dict[str, Any], world: dict[str, Any]) -> None:
    """Strict runtime guard asserting zero hidden variables, root/family/split IDs, or oracle values in public_obs."""
    blob = json.dumps(public_obs, sort_keys=True)
    for forbidden in (world["root_id"], world["family_id"], world["seed_commitment"], "_evaluator_hidden", "confirm", "heldout"):
        assert forbidden not in blob, f"Forbidden metadata leaked into public observation: {forbidden}"
    if not public_obs["public_render_state"]["revealed"]:
        for sh in public_obs["public_render_state"]["shrines"]:
            assert sh["blessed_mark"] is False, "Hidden shrine blessing leaked before INSPECT reveal!"
