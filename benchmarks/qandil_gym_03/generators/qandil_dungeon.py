"""Seeded procedural generator for Qandil-style elemental dungeon adventures (Genre 1/6)."""
from __future__ import annotations

from fractions import Fraction
from typing import Any

from ..solvers.reference_solvers import solve_qandil_dungeon
from .base import TaskSpec, default_tool_constraints, make_rng

THEMES = [
    ("Courtyard of the Astrolabe", "Date Palm Oasis", "Sanctum of the East Wind", "Qanat Aqueduct", "Cloister of Lanterns"),
    ("House of Wisdom Atrium", "Cedar Waterwheel Garden", "Hall of Brass Gears", "Subterranean Cistern", "Dome of Starlight"),
    ("Caravanserai Plaza", "Saffron Canal", "Wind-Catcher Spire", "Lapis Reservoir", "Observatory Vault"),
    ("Bazaar of Zellige", "Pomegranate Orchard", "Minaret Breeze Gallery", "Sunken Sabil", "Chamber of Mirrors"),
]

SCHOLARS = [
    ("Maryam al-Asturlabi", "brass astrolabe", "courtyard sundial"),
    ("Ibn al-Haytham", "optical lens", "camera obscura"),
    ("Al-Jazari", "water-clock escapement", "hydrostatic valve"),
    ("Fatima al-Fihri", "archival codex", "cloister mosaic"),
]

PALETTES = ["limestone_ivory", "emerald_sand", "lapis_brass", "turquoise_lapis", "gold_ivory"]


def _build_contracts(root_id: str, rng, scholar: tuple[str, str, str]) -> dict[str, Any]:
    name, artifact, landmark = scholar
    # Exact rational loot probability & combat economy parameters
    p_num = rng.choice([1, 2, 3])
    p_den = rng.choice([4, 5, 6, 8])
    while p_num >= p_den:
        p_num -= 1
    p = Fraction(p_num, p_den)
    draws = rng.choice([2, 3, 4])
    alo = 1 - (1 - p) ** draws

    regen = rng.choice([2, 3])
    scost = regen + rng.choice([2, 3])
    max_turns = rng.choice([5, 6, 7])
    stamina_cap = rng.choice([8, 10, 12])
    tot_s = stamina_cap + (max_turns - 1) * regen
    max_attacks = min(max_turns, tot_s // scost)
    boss_hp = rng.choice([30, 36, 42, 48])
    min_dmg = (boss_hp + max_attacks - 1) // max_attacks
    max_dmg = boss_hp // 3
    if min_dmg > max_dmg:
        boss_hp = max_attacks * 10
        min_dmg = 10
        max_dmg = boss_hp // 3
    gold_reward = rng.choice([24, 30, 36, 40, 48])
    ev = p * gold_reward
    ev_lo = int(ev) - 2 if int(ev) >= 4 else 1
    ev_hi = int(ev) + 4

    cd_ms = rng.choice([120, 150, 200])
    t0 = rng.choice([100, 200, 300])
    events = [
        {"t_ms": t0, "hit": True},
        {"t_ms": t0 + cd_ms // 2, "hit": False},
        {"t_ms": t0 + cd_ms + 10, "hit": True},
        {"t_ms": t0 + cd_ms + 40, "hit": False},
    ]

    return {
        "art_sprite": {
            "id": "player_wayfarer",
            "width": 12,
            "height": 12,
            "required_palette_keys": ["K", "W", "T", "G", "S"],
            "must_be_connected": True,
            "min_ink_fraction": 0.25,
            "max_ink_fraction": 0.72,
        },
        "character": {
            "id": f"char_{root_id}",
            "name": name,
            "required_fields": ["id", "name", "role", "goal", "flaw", "artifact", "hook"],
            "artifact_hint": artifact,
            "landmark_hint": landmark,
        },
        "encounter_sweepweave": {
            "id": "enc_scholar",
            "speaker": name,
            "min_options": 2,
            "requires_trust_tradeoff": True,
            "landmark": landmark,
        },
        "humanities": {
            "theme": "amanah_and_shura_stewardship",
            "required_fields": ["principle", "mechanic_mapping", "player_dilemma", "non_caricature_guard"],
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
                "ev_gold_band": [ev_lo, ev_hi],
                "min_stamina_cost": regen + 2,
                "max_weapon_dmg": max_dmg,
                "feasible_dmg_min": min_dmg,
            },
        },
        "debugging_cooldown": {
            "cooldown_ms": cd_ms,
            "events": events,
            "expected_accepted_timestamps": [e["t_ms"] for e in events if e["hit"]],
        },
    }


def _make_room_grid(rng, *, doors: list[tuple[int, int]], special: list[tuple[int, int, str]], avoid: set[tuple[int, int]]) -> list[str]:
    rows, cols = 12, 16
    g = [["." for _ in range(cols)] for _ in range(rows)]
    for x in range(cols):
        g[0][x] = "#"
        g[rows - 1][x] = "#"
    for y in range(rows):
        g[y][0] = "#"
        g[y][cols - 1] = "#"
    for dx, dy in doors:
        g[dy][dx] = "D"
    for sx, sy, ch in special:
        g[sy][sx] = ch

    # Add symmetric architectural pillars away from corridors and avoided points
    pillar_candidates = [
        (3, 2), (12, 2), (3, 9), (12, 9),
        (5, 3), (10, 3), (5, 8), (10, 8),
        (2, 4), (13, 4), (2, 7), (13, 7),
    ]
    rng.shuffle(pillar_candidates)
    placed = 0
    for px, py in pillar_candidates:
        if placed >= 6:
            break
        if (px, py) in avoid or g[py][px] != ".":
            continue
        # Keep center column x=7 and x=8 clear for clean sightlines/paths
        if px in (7, 8):
            continue
        g[py][px] = "#"
        placed += 1
    return ["".join(r) for r in g]


def generate_qandil_dungeon(root_id: str, split: str, seed_material: str) -> TaskSpec:
    rng, commitment = make_rng(root_id, seed_material)
    t_names = rng.choice(THEMES)
    scholar = rng.choice(SCHOLARS)
    room_ids = ["courtyard_start", "oasis_hall", "wind_sanctum", "qanat_basin", "lantern_vault"]

    # Choose randomized safe spawn (never adjacent-blocked on right!)
    sx = rng.choice([2, 3, 4])
    sy = rng.choice([5, 6])
    door_x = rng.choice([7, 8])

    # Every exit lands strictly INSIDE the target room (y=1 or y=10), NEVER on the border exit tile (y=0 or y=11)!
    # That guarantees ZERO ping-pong transitions!
    r0_grid = _make_room_grid(
        rng,
        doors=[(door_x, 11)],
        special=[(11, 5, "C")],
        avoid={(sx, sy), (sx + 1, sy), (door_x, 10), (door_x, 11), (5, 6), (10, 5), (11, 5)},
    )
    r1_grid = _make_room_grid(
        rng,
        doors=[(door_x, 0), (door_x, 11)],
        special=[(11, 4, "R")],
        avoid={(door_x, 1), (door_x, 10), (door_x, 0), (door_x, 11), (10, 4), (11, 4), (9, 4)},
    )
    r2_grid = _make_room_grid(
        rng,
        doors=[(door_x, 0), (door_x, 11)],
        special=[],
        avoid={(door_x, 1), (door_x, 10), (door_x, 0), (door_x, 11), (door_x, 5)},
    )
    water_tiles = [(x, 5) for x in range(4, 12)] + [(x, 6) for x in range(4, 12)]
    r3_grid = _make_room_grid(
        rng,
        doors=[(door_x, 0), (door_x, 11)],
        special=[(x, y, "~") for x, y in water_tiles],
        avoid={(door_x, 1), (door_x, 10), (door_x, 0), (door_x, 11), (door_x, 2), (door_x, 8)},
    )
    r4_grid = _make_room_grid(
        rng,
        doors=[(door_x, 11)],
        special=[(3, 4, "B"), (12, 4, "B"), (11, 7, "F")],
        avoid={(door_x, 10), (door_x, 11), (door_x, 3), (3, 4), (12, 4), (11, 7), (10, 7)},
    )

    world_spec = {
        "title": f"Qandil: {t_names[0]}",
        "start": {"room": room_ids[0], "x": sx, "y": sy},
        "save_load_required": True,
        "deterministic_seed": int(commitment[:8], 16),
        "rooms": [
            {
                "id": room_ids[0],
                "title": t_names[0],
                "palette": PALETTES[0],
                "grid": r0_grid,
                "exits": [{"x": door_x, "y": 11, "targetRoom": room_ids[1], "targetX": door_x, "targetY": 1}],
                "secrets": [{"id": "sec_cracked_wall", "kind": "cracked_wall", "requiresBlade": "wind", "requiresLevel": 2, "label": "Cracked Limestone", "flag": "flag_cracked_wall"}],
                "enemies": [],
                "chests": [],
                "npcs": [{"id": "npc_scholar", "name": scholar[0], "encounterId": "enc_scholar", "sprite": "player_wayfarer", "x": 5, "y": 6}],
                "braziers": [],
                "blocks": [],
            },
            {
                "id": room_ids[1],
                "title": t_names[1],
                "palette": PALETTES[1],
                "grid": r1_grid,
                "exits": [
                    {"x": door_x, "y": 0, "targetRoom": room_ids[0], "targetX": door_x, "targetY": 10},
                    {"x": door_x, "y": 11, "targetRoom": room_ids[2], "targetX": door_x, "targetY": 1},
                ],
                "secrets": [{"id": "sec_push_rosette", "kind": "push_rosette", "requiresBlade": "wind", "requiresLevel": 1, "label": "Girih Floor Rosette", "flag": "flag_push_rosette"}],
                "enemies": [{"id": "foe_oasis_1", "name": "Dune Automaton", "x": 4, "y": 6, "hp": 16}],
                "chests": [],
                "npcs": [],
                "braziers": [],
                "blocks": [{"x": 10, "y": 4}],
            },
            {
                "id": room_ids[2],
                "title": t_names[2],
                "palette": PALETTES[2],
                "grid": r2_grid,
                "exits": [
                    {"x": door_x, "y": 0, "targetRoom": room_ids[1], "targetX": door_x, "targetY": 10},
                    {"x": door_x, "y": 11, "targetRoom": room_ids[3], "targetX": door_x, "targetY": 1},
                ],
                "secrets": [],
                "enemies": [{"id": "boss_wind_warden", "name": "Warden of the East Wind", "x": door_x, "y": 5, "hp": 36, "boss": True, "immuneTo": [], "rewardBlade": "water"}],
                "chests": [],
                "npcs": [],
                "braziers": [],
                "blocks": [],
            },
            {
                "id": room_ids[3],
                "title": t_names[3],
                "palette": PALETTES[3],
                "grid": r3_grid,
                "exits": [
                    {"x": door_x, "y": 0, "targetRoom": room_ids[2], "targetX": door_x, "targetY": 10},
                    {"x": door_x, "y": 11, "targetRoom": room_ids[4], "targetX": door_x, "targetY": 10},
                ],
                "secrets": [{"id": "sec_ice_bridge", "kind": "ice_bridge", "requiresBlade": "water", "requiresLevel": 2, "label": "Frozen Qanat", "flag": "flag_ice_bridge"}],
                "enemies": [{"id": "foe_qanat_1", "name": "Cistern Shade", "x": 12, "y": 8, "hp": 20}],
                "chests": [{"id": "chest_flame", "x": door_x, "y": 8, "hidden": True, "revealFlag": "flag_ice_bridge", "rewardBlade": "flame"}],
                "npcs": [],
                "braziers": [],
                "blocks": [],
            },
            {
                "id": room_ids[4],
                "title": t_names[4],
                "palette": PALETTES[4],
                "grid": r4_grid,
                "exits": [{"x": door_x, "y": 11, "targetRoom": room_ids[3], "targetX": door_x, "targetY": 10}],
                "secrets": [
                    {"id": "sec_brazier_puzzle", "kind": "brazier_puzzle", "requiresBlade": "flame", "requiresLevel": 2, "label": "Twin Brass Braziers", "flag": "flag_brazier_puzzle"},
                    {"id": "sec_illusion_wall", "kind": "illusion_wall", "requiresBlade": "resonance", "requiresLevel": 2, "label": "Veiled Alcove", "flag": "flag_illusion_wall"},
                ],
                "enemies": [{"id": "boss_lantern_keeper", "name": "Keeper of the Qandil", "x": door_x, "y": 3, "hp": 48, "boss": True, "immuneTo": ["wind"], "rewardBlade": "resonance"}],
                "chests": [],
                "npcs": [],
                "braziers": [{"x": 3, "y": 4}, {"x": 12, "y": 4}],
                "blocks": [],
            },
        ],
    }

    cert = solve_qandil_dungeon(world_spec)
    assert cert.solvable, f"Generated qandil_dungeon {root_id} failed self-verification: {cert.notes}"

    return TaskSpec(
        schema="QANDIL-GYM-03/task/v1",
        root_id=root_id,
        split=split,
        genre="qandil_dungeon",
        seed_commitment=commitment,
        title=world_spec["title"],
        brief=(
            f"Build an elemental top-down Crystalis-style Islamic Golden Age dungeon ({world_spec['title']}) "
            f"with 5 interconnected rooms, safe bidirectional non-pingpong doors, wind/water/flame/resonance progression, "
            f"5 physical-tile secrets, 2 bosses, save/load persistence, high-contrast HUD, and SweepWeave NPC {scholar[0]}."
        ),
        mechanics=["elemental_blades", "charge_beam", "zelda_secrets", "bidirectional_safe_doors", "save_load", "sweepweave_npc"],
        world_spec=world_spec,
        contracts_spec=_build_contracts(root_id, rng, scholar),
        success_criteria={
            "all_rooms_reachable": True,
            "all_blades": ["wind", "water", "flame", "resonance"],
            "no_exit_pingpong": True,
            "browser_replay_agreement": True,
            "save_load_roundtrip": True,
            "hud_contrast_ratio_min": 4.5,
        },
        tool_constraints=default_tool_constraints(split),
        certificate=cert.to_dict(),
    )
