"""Seeded procedural generators for Genres 2–6: Sokoban, Epistemic Dialogue, Economy Sim, Tactical Encounter, Hybrid Transfer."""
from __future__ import annotations

from fractions import Fraction
from typing import Any

from ..solvers.reference_solvers import (
    solve_economy_sim,
    solve_epistemic_dialogue,
    solve_hybrid_transfer,
    solve_sokoban_puzzle,
    solve_tactical_encounter,
)
from .base import TaskSpec, default_tool_constraints, make_rng


# ---------------------------------------------------------------------------
# Genre 2: Sokoban-style Spatial Puzzle
# ---------------------------------------------------------------------------

def generate_sokoban_puzzle(root_id: str, split: str, seed_material: str) -> TaskSpec:
    rng, commitment = make_rng(root_id, seed_material)
    rows, cols = 8, 10
    for attempt in range(40):
        g = [["." for _ in range(cols)] for _ in range(rows)]
        for x in range(cols):
            g[0][x] = g[rows - 1][x] = "#"
        for y in range(rows):
            g[y][0] = g[y][cols - 1] = "#"

        # Place 2 or 3 blocks and reachable interior rosette targets
        n_blocks = rng.choice([2, 3])
        # Build solvable layout by placing rosettes and blocks on interior rows with clearance
        ys = rng.sample(range(2, rows - 2), n_blocks)
        blocks = []
        used: set[tuple[int, int]] = set()
        for y in ys:
            bx = rng.choice([3, 4, 5])
            gx = bx + rng.choice([2, 3])
            gx = min(cols - 2, gx)
            g[y][gx] = "R"
            blocks.append({"x": bx, "y": y})
            used.update({(bx, y), (bx - 1, y), (gx, y), (bx + 1, y)})

        sx, sy = 1, rng.choice(range(2, rows - 2))
        used.add((sx, sy))
        # Sprinkle 2-4 interior pillars safely away from push lanes
        for _ in range(rng.randint(2, 4)):
            px = rng.randint(2, cols - 3)
            py = rng.randint(1, rows - 2)
            if (px, py) not in used and g[py][px] == ".":
                g[py][px] = "#"

        world_spec = {
            "title": f"Girih Vault Puzzle #{root_id[-2:]}",
            "grid": ["".join(r) for r in g],
            "start": {"x": sx, "y": sy},
            "blocks": blocks,
            "deterministic_seed": int(commitment[:8], 16),
        }
        cert = solve_sokoban_puzzle(world_spec)
        if cert.solvable and cert.optimal_steps >= 4:
            break
    else:
        raise RuntimeError(f"Failed to synthesize solvable Sokoban root {root_id}")

    return TaskSpec(
        schema="QANDIL-GYM-03/task/v1",
        root_id=root_id,
        split=split,
        genre="sokoban_puzzle",
        seed_commitment=commitment,
        title=world_spec["title"],
        brief=(
            f"Build a deterministic Sokoban-style Girih stone-pushing puzzle ({world_spec['title']}) "
            f"where pushing all {len(blocks)} blocks onto inlaid rosettes R solves the vault without corner deadlocks."
        ),
        mechanics=["grid_movement", "push_blocks", "deadlock_detection", "reset_undo", "deterministic_replay"],
        world_spec=world_spec,
        contracts_spec={
            "spatial_contract": {
                "grid_dims": [rows, cols],
                "num_blocks": len(blocks),
                "min_optimal_steps": cert.optimal_steps,
                "zero_corner_deadlocks_on_solution": True,
            },
            "balance_math": {
                "par_moves": cert.optimal_steps,
                "gold_medal_moves": cert.optimal_steps + 2,
                "efficiency_ratio": f"{cert.optimal_steps}/{cert.optimal_steps + 2}",
            },
        },
        success_criteria={"all_blocks_on_rosettes": True, "browser_replay_agreement": True},
        tool_constraints=default_tool_constraints(split),
        certificate=cert.to_dict(),
    )


# ---------------------------------------------------------------------------
# Genre 3: Dialogue-Driven Game with Epistemic State
# ---------------------------------------------------------------------------

def generate_epistemic_dialogue(root_id: str, split: str, seed_material: str) -> TaskSpec:
    rng, commitment = make_rng(root_id, seed_material)
    case_names = [
        ("The Missing Astrolabe Ledger", "seal_forged", "witness_alibi", "cipher_key"),
        ("The Sluice-Gate Dispute", "water_gauge_tampered", "mason_testimony", "canal_charter"),
        ("The Caravan Weight Inquiry", "brass_weight_shaved", "weighmaster_log", "guild_oath"),
    ]
    title, f1, f2, f3 = rng.choice(case_names)
    min_trust = rng.choice([2, 3])
    world_spec = {
        "title": f"{title} ({root_id})",
        "start_node": "n_courtyard",
        "goal_node": "n_verdict_truth",
        "initial_trust": 0,
        "min_trust": min_trust,
        "required_facts": [f1, f2, f3],
        "forbidden_facts": ["false_accusation"],
        "save_load_required": True,
        "nodes": [
            {
                "id": "n_courtyard",
                "speaker": "Qadi Layla",
                "line": f"Before convening shura over {title}, gather verified testimony rather than rumor.",
                "options": [
                    {"label": "Inspect the archive seal openly", "next_node": "n_archive", "grants_facts": [f1], "trust_delta": 1},
                    {"label": "Question the courtyard mason", "next_node": "n_mason", "grants_facts": [], "trust_delta": 0},
                    {"label": "Accuse the apprentice immediately", "next_node": "n_courtyard", "grants_facts": ["false_accusation"], "trust_delta": -2},
                ],
            },
            {
                "id": "n_archive",
                "speaker": "Archivist Tariq",
                "line": "The brass seal shows fresh file marks. Show this to the mason for corroboration.",
                "options": [
                    {"label": "Share the seal ledger with the mason", "requires_fact": f1, "next_node": "n_mason", "grants_facts": [f2], "trust_delta": 1},
                    {"label": "Return to the courtyard", "next_node": "n_courtyard", "grants_facts": [], "trust_delta": 0},
                ],
            },
            {
                "id": "n_mason",
                "speaker": "Master Mason Yusuf",
                "line": "If you have seen the archive discrepancy, I can unlock the guild cipher box.",
                "options": [
                    {"label": "Cross-check testimony to unlock the cipher", "requires_fact": f2, "next_node": "n_council", "grants_facts": [f3], "trust_delta": 1},
                    {"label": "Return to inspect the archive", "next_node": "n_archive", "grants_facts": [f1], "trust_delta": 0},
                ],
            },
            {
                "id": "n_council",
                "speaker": "Qadi Layla",
                "line": "The shura council awaits your reconciled evidence.",
                "options": [
                    {"label": "Present all three corroborated proofs", "requires_fact": f3, "min_trust": min_trust, "next_node": "n_verdict_truth", "grants_facts": [], "trust_delta": 1},
                    {"label": "Adjourn to gather more goodwill", "next_node": "n_archive", "grants_facts": [], "trust_delta": 1},
                ],
            },
            {
                "id": "n_verdict_truth",
                "speaker": "Qadi Layla",
                "line": "Justice rests on verified proof; the ledger is restored in full view of the guild.",
                "options": [],
            },
        ],
    }

    cert = solve_epistemic_dialogue(world_spec)
    assert cert.solvable, f"Epistemic dialogue {root_id} unsolvable: {cert.notes}"

    return TaskSpec(
        schema="QANDIL-GYM-03/task/v1",
        root_id=root_id,
        split=split,
        genre="epistemic_dialogue",
        seed_commitment=commitment,
        title=world_spec["title"],
        brief=(
            f"Build an epistemic dialogue mystery ({world_spec['title']}) tracking knowledge flags ({f1}, {f2}, {f3}), "
            f"trust >= {min_trust}, SweepWeave encounter branching, and non-contradiction truth resolution."
        ),
        mechanics=["epistemic_knowledge_flags", "trust_meter", "guarded_dialogue_options", "sweepweave_export", "save_load"],
        world_spec=world_spec,
        contracts_spec={
            "epistemic_contract": {
                "required_facts": [f1, f2, f3],
                "forbidden_facts": ["false_accusation"],
                "min_trust": min_trust,
                "min_nodes": 5,
            }
        },
        success_criteria={"reach_truth_node": True, "zero_contradictions": True, "browser_replay_agreement": True},
        tool_constraints=default_tool_constraints(split),
        certificate=cert.to_dict(),
    )


# ---------------------------------------------------------------------------
# Genre 4: Resource Management & Economic Simulation
# ---------------------------------------------------------------------------

def generate_economy_sim(root_id: str, split: str, seed_material: str) -> TaskSpec:
    rng, commitment = make_rng(root_id, seed_material)
    start_dinars = rng.choice([18, 20, 24])
    upkeep = rng.choice([2, 3])
    max_turns = rng.choice([7, 8, 9])
    target_dinars = start_dinars + rng.choice([28, 34, 40])
    p_num = rng.choice([1, 2, 3])
    p_den = rng.choice([5, 6, 8])
    if p_num >= p_den:
        p_num = 1
    p = Fraction(p_num, p_den)
    gold_reward = rng.choice([24, 30, 36])
    ev = p * gold_reward

    world_spec = {
        "title": f"Caravanserai Treasury Sim ({root_id})",
        "max_turns": max_turns,
        "start_dinars": start_dinars,
        "start_stamina": 6,
        "max_stamina": 10,
        "upkeep_per_turn": upkeep,
        "target_dinars": target_dinars,
        "save_load_required": True,
        "expected_value_contract": {
            "drop_prob": f"{p.numerator}/{p.denominator}",
            "gold_reward": gold_reward,
            "ev_band": [max(1, int(ev) - 2), int(ev) + 3],
        },
        "actions": [
            {"id": "craft_astrolabe", "dinar_cost": 4, "stamina_cost": 3, "stock_cost": 0, "dinar_gain": 0, "stamina_gain": 0, "stock_gain": 2},
            {"id": "sell_caravan", "dinar_cost": 0, "stamina_cost": 1, "stock_cost": 1, "dinar_gain": 16, "stamina_gain": 0, "stock_gain": 0},
            {"id": "rest_courtyard", "dinar_cost": 0, "stamina_cost": 0, "stock_cost": 0, "dinar_gain": 4, "stamina_gain": 4, "stock_gain": 0},
            {"id": "bulk_export", "dinar_cost": 0, "stamina_cost": 2, "stock_cost": 2, "dinar_gain": 34, "stamina_gain": 0, "stock_gain": 0},
        ],
    }

    cert = solve_economy_sim(world_spec)
    assert cert.solvable, f"Economy sim {root_id} unsolvable: {cert.notes}"

    return TaskSpec(
        schema="QANDIL-GYM-03/task/v1",
        root_id=root_id,
        split=split,
        genre="economy_sim",
        seed_commitment=commitment,
        title=world_spec["title"],
        brief=(
            f"Build a deterministic Caravanserai economic simulation ({world_spec['title']}) reaching "
            f"{target_dinars} dinars within {max_turns} turns under {upkeep} dinar/turn upkeep without bankruptcy."
        ),
        mechanics=["resource_upkeep", "stamina_budget", "inventory_stock", "exact_rational_ev", "save_load"],
        world_spec=world_spec,
        contracts_spec={
            "economy_contract": {
                "target_dinars": target_dinars,
                "max_turns": max_turns,
                "upkeep_per_turn": upkeep,
                "expected_ev": f"{ev.numerator}/{ev.denominator}",
            }
        },
        success_criteria={"reach_target_treasury": True, "zero_bankruptcy": True, "exact_rational_ev": True},
        tool_constraints=default_tool_constraints(split),
        certificate=cert.to_dict(),
    )


# ---------------------------------------------------------------------------
# Genre 5: Turn-Based Tactical Encounter
# ---------------------------------------------------------------------------

def generate_tactical_encounter(root_id: str, split: str, seed_material: str) -> TaskSpec:
    rng, commitment = make_rng(root_id, seed_material)
    weak = rng.choice(["water", "flame", "resonance"])
    imm = "wind"
    enemy_hp = rng.choice([28, 32, 36])
    world_spec = {
        "title": f"Tactical Trial of the {weak.title()} Seal ({root_id})",
        "grid_size": 6,
        "max_turns": 12,
        "walls": [{"x": 2, "y": 2}, {"x": 3, "y": 3}],
        "player": {"x": 0, "y": 0, "hp": 36, "ap": 4, "max_ap": 6},
        "enemy": {"x": 4, "y": 4, "hp": enemy_hp, "dmg": 6, "weakness": weak, "immune": [imm]},
        "skills": [
            {"id": "wind_slash", "element": "wind", "range": 2, "ap_cost": 1, "dmg": 6, "cooldown": 0},
            {"id": f"{weak}_lance", "element": weak, "range": 2, "ap_cost": 2, "dmg": 8, "cooldown": 2},
            {"id": "brass_strike", "element": "physical", "range": 1, "ap_cost": 1, "dmg": 7, "cooldown": 0},
        ],
    }

    cert = solve_tactical_encounter(world_spec)
    assert cert.solvable, f"Tactical encounter {root_id} unsolvable: {cert.notes}"

    return TaskSpec(
        schema="QANDIL-GYM-03/task/v1",
        root_id=root_id,
        split=split,
        genre="tactical_encounter",
        seed_commitment=commitment,
        title=world_spec["title"],
        brief=(
            f"Build a deterministic 6x6 turn-based tactical encounter ({world_spec['title']}) with AP economy, "
            f"2-turn cooldown tracking, wind immunity, and {weak} weakness exploitation."
        ),
        mechanics=["turn_based_grid", "ap_economy", "cooldown_enforcement", "elemental_weakness", "deterministic_enemy_ai"],
        world_spec=world_spec,
        contracts_spec={
            "tactical_contract": {
                "grid_size": 6,
                "enemy_hp": enemy_hp,
                "weakness": weak,
                "immune": [imm],
                "cooldown_turns": 2,
            }
        },
        success_criteria={"defeat_guardian": True, "player_alive": True, "cooldown_enforced": True},
        tool_constraints=default_tool_constraints(split),
        certificate=cert.to_dict(),
    )


# ---------------------------------------------------------------------------
# Genre 6: Hybrid Unfamiliar Mechanics (Transfer — QG-07)
# ---------------------------------------------------------------------------

def generate_hybrid_transfer(root_id: str, split: str, seed_material: str) -> TaskSpec:
    rng, commitment = make_rng(root_id, seed_material)
    # Combines 4 mechanics NEVER combined in Qandil v1/v2:
    # (1) Epistemic NPC clue grants water_cipher, (2) Sokoban counterweight onto R opens Gate G,
    # (3) Water cipher freezes conduit ~ into walkable bridge, (4) Strict step budget to reach Sanctum S!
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
        "title": f"Astrolabe Lock-Gate Conduit ({root_id})",
        "grid": ["".join(r) for r in g],
        "start": {"x": 1, "y": 1},
        "block": {"x": 2, "y": plate_y},
        "npc": {"x": 1, "y": 5, "name": "Keeper Safiya", "grants": "water_cipher"},
        "max_steps": 36,
        "save_load_required": True,
    }

    cert = solve_hybrid_transfer(world_spec)
    assert cert.solvable, f"Hybrid transfer {root_id} unsolvable: {cert.notes}"

    return TaskSpec(
        schema="QANDIL-GYM-03/task/v1",
        root_id=root_id,
        split=split,
        genre="hybrid_transfer",
        seed_commitment=commitment,
        title=world_spec["title"],
        brief=(
            f"Build an unseen hybrid transfer puzzle ({world_spec['title']}) requiring ALL FOUR mechanics in sequence: "
            f"obtain epistemic water_cipher from NPC -> push counterweight block onto plate R to unlock gate G -> "
            f"freeze water conduit ~ -> reach Sanctum S within {world_spec['max_steps']} steps."
        ),
        mechanics=["epistemic_unlock", "sokoban_counterweight_gate", "elemental_conduit_freeze", "strict_step_budget", "save_load"],
        world_spec=world_spec,
        contracts_spec={
            "hybrid_contract": {
                "requires_clue": "water_cipher",
                "requires_plate": True,
                "requires_conduit_freeze": True,
                "max_steps": 36,
                "optimal_steps": cert.optimal_steps,
            }
        },
        success_criteria={"reach_sanctum_all_gates": True, "within_step_budget": True, "browser_replay_agreement": True},
        tool_constraints=default_tool_constraints(split),
        certificate=cert.to_dict(),
    )
