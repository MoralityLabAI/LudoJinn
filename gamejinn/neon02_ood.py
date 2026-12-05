"""PROSPECTIVE-02 Out-of-Distribution (OOD) Structurally Novel Game-Engineering Benchmark.

Extends NEON-LUDO-02 beyond the inherited LudoJinn grammar with 5 compositional task families
requiring unseen combinations of game mechanics, multi-variable math constraints, frame-time DAG
bottlenecks, conflicting design requirements, and cross-file engine debugging — each verified
by an independent deterministic executable oracle.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from fractions import Fraction
import json
import random
from typing import Any

from .neon02 import confirm_gate, digest
from .verify import parse

OOD_FAMILIES = (
    "ood_multi_constraint_economy",
    "ood_frame_budget_dag",
    "ood_cross_file_debug_contract",
    "ood_conflicting_design_tradeoff",
    "ood_compositional_mechanics",
)


@dataclass(frozen=True)
class OodCase:
    id: str
    root: str
    split: str
    family: str
    prompt_spec: dict[str, Any]
    oracle_params: dict[str, Any]
    reference: dict[str, Any]

    def visible(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "root": self.root,
            "split": self.split,
            "family": self.family,
            **self.prompt_spec,
        }


def _make_economy_case(root: str, split: str, rng: random.Random) -> OodCase:
    """Simultaneous combat DPS + loot EV + stamina + inflation solver."""
    boss_hp = rng.randint(420, 780)
    max_turns = rng.randint(6, 10)
    stamina_cap = rng.randint(40, 65)
    regen_per_turn = rng.randint(5, 9)
    drop_p_num = rng.choice([2, 3, 4])
    drop_p_den = 10
    target_ev_gold = rng.randint(45, 90)
    # Solve exact feasible integer parameters:
    # Choose weapon_dmg, stamina_cost, gold_reward such that:
    # 1. Total attacks across `max_turns` with initial `stamina_cap` + `(max_turns-1)*regen_per_turn`:
    #    attacks = min(max_turns, (stamina_cap + (max_turns - 1)*regen_per_turn) // stamina_cost)
    #    Must kill boss: attacks * weapon_dmg >= boss_hp AND NOT one-shot trivial: weapon_dmg <= boss_hp // 3
    # 2. Cannot spam infinite: stamina_cost >= regen_per_turn + 2
    # 3. Expected gold drop = (drop_p_num / drop_p_den) * gold_reward must satisfy target_ev_gold <= EV <= target_ev_gold + 15
    stamina_cost = regen_per_turn + 3
    total_stam = stamina_cap + (max_turns - 1) * regen_per_turn
    attacks = min(max_turns, total_stam // stamina_cost)
    weapon_dmg = (boss_hp + attacks - 1) // attacks
    if weapon_dmg > boss_hp // 3:
        stamina_cost = regen_per_turn + 2
        attacks = min(max_turns, total_stam // stamina_cost)
        weapon_dmg = (boss_hp + attacks - 1) // attacks
    gold_reward = (target_ev_gold * drop_p_den + drop_p_num - 1) // drop_p_num
    spec = {
        "task": "Tune integer combat & economy parameters satisfying ALL simultaneous constraints.",
        "boss_hp": boss_hp,
        "max_turns": max_turns,
        "stamina_cap": stamina_cap,
        "regen_per_turn": regen_per_turn,
        "drop_prob": f"{drop_p_num}/{drop_p_den}",
        "ev_gold_band": [target_ev_gold, target_ev_gold + 15],
        "constraints": [
            "Output JSON with integer keys: weapon_dmg, stamina_cost, gold_reward.",
            "stamina_cost >= regen_per_turn + 2 (prevents stamina-neutral infinite spam).",
            "With total_stamina = stamina_cap + (max_turns - 1) * regen_per_turn and attacks = min(max_turns, total_stamina // stamina_cost), require attacks * weapon_dmg >= boss_hp.",
            "Prevent trivial burst: weapon_dmg <= boss_hp // 3.",
            "Expected gold EV = (drop_prob) * gold_reward must satisfy ev_gold_band[0] <= EV <= ev_gold_band[1].",
        ],
        "required_fields": ["weapon_dmg", "stamina_cost", "gold_reward"],
    }
    oracle = {
        "boss_hp": boss_hp,
        "max_turns": max_turns,
        "stamina_cap": stamina_cap,
        "regen_per_turn": regen_per_turn,
        "drop_p_num": drop_p_num,
        "drop_p_den": drop_p_den,
        "ev_lo": target_ev_gold,
        "ev_hi": target_ev_gold + 15,
    }
    ref = {"weapon_dmg": weapon_dmg, "stamina_cost": stamina_cost, "gold_reward": gold_reward}
    return OodCase(f"{root}-ood-economy", root, split, "ood_multi_constraint_economy", spec, oracle, ref)


def _make_frame_dag_case(root: str, split: str, rng: random.Random) -> OodCase:
    """Critical-path frame-time DAG optimization under strict 16.66ms (16660 us) and RAM budget."""
    budget_us = 16660
    # 5 stages in a diamond DAG: input -> (physics || ai) -> lighting -> present
    # Each stage has 2-3 candidate profiles: (name, us, mem_mb)
    stages = {
        "input": [("base", rng.randint(900, 1300), 8)],
        "physics": [
            ("naive_broadphase", rng.randint(8500, 10200), 24),
            ("spatial_hash", rng.randint(4200, 5600), 48),
            ("bvh_compact", rng.randint(5100, 6200), 30),
        ],
        "ai": [
            ("full_astar", rng.randint(8200, 9900), 28),
            ("flow_field", rng.randint(4100, 5500), 54),
            ("hierarchical_nav", rng.randint(4900, 6000), 32),
        ],
        "lighting": [
            ("ray_shadows", rng.randint(8000, 9400), 36),
            ("clustered_tiled", rng.randint(5200, 6500), 44),
            ("baked_probes", rng.randint(3600, 4800), 68),
        ],
        "present": [("swap_vsync", rng.randint(1100, 1600), 12)],
    }
    # Compute exact optimal feasible selection under mem_cap_mb!
    # Pick mem_cap so naive max-speed (spatial_hash + flow_field + baked_probes = 190 MB) EXCEEDS mem_cap,
    # forcing a true critical-path + memory tradeoff!
    mem_cap = 158
    edges = [("input", "physics"), ("input", "ai"), ("physics", "lighting"), ("ai", "lighting"), ("lighting", "present")]
    best_cfg = None
    best_us = 10**9
    for p_name, p_us, p_m in stages["physics"]:
        for a_name, a_us, a_m in stages["ai"]:
            for l_name, l_us, l_m in stages["lighting"]:
                tot_m = stages["input"][0][2] + p_m + a_m + l_m + stages["present"][0][2]
                cp_us = stages["input"][0][1] + max(p_us, a_us) + l_us + stages["present"][0][1]
                if tot_m <= mem_cap and cp_us <= budget_us and cp_us < best_us:
                    best_us = cp_us
                    best_cfg = {"physics": p_name, "ai": a_name, "lighting": l_name, "critical_path_us": cp_us, "total_mem_mb": tot_m}
    if best_cfg is None:
        mem_cap = 180
        for p_name, p_us, p_m in stages["physics"]:
            for a_name, a_us, a_m in stages["ai"]:
                for l_name, l_us, l_m in stages["lighting"]:
                    tot_m = stages["input"][0][2] + p_m + a_m + l_m + stages["present"][0][2]
                    cp_us = stages["input"][0][1] + max(p_us, a_us) + l_us + stages["present"][0][1]
                    if tot_m <= mem_cap and cp_us < best_us:
                        best_us = cp_us
                        best_cfg = {"physics": p_name, "ai": a_name, "lighting": l_name, "critical_path_us": cp_us, "total_mem_mb": tot_m}
        budget_us = max(budget_us, best_us + 200)

    spec = {
        "task": "Select profiles for `physics`, `ai`, and `lighting` in a parallel frame DAG to stay within BOTH frame budget and memory cap.",
        "dag_edges": edges,
        "note": "`physics` and `ai` execute in parallel; critical_path_us = input + max(physics, ai) + lighting + present.",
        "frame_budget_us": budget_us,
        "memory_cap_mb": mem_cap,
        "profiles": {k: [{"name": n, "us": u, "mem_mb": m} for n, u, m in v] for k, v in stages.items()},
        "required_fields": ["physics", "ai", "lighting", "critical_path_us", "total_mem_mb"],
    }
    oracle = {"stages": stages, "budget_us": budget_us, "mem_cap": mem_cap}
    return OodCase(f"{root}-ood-frame-dag", root, split, "ood_frame_budget_dag", spec, oracle, best_cfg)


def _make_cross_file_debug_case(root: str, split: str, rng: random.Random) -> OodCase:
    """3-file interacting bug: inventory.py + save_codec.py + quest_triggers.py."""
    item_id = rng.choice(["relic_key", "flood_valve", "cipher_lens", "iron_seal"])
    quest_id = rng.choice(["open_lock", "restore_beacon", "decode_vault", "seal_breach"])
    slot_limit = rng.randint(4, 8)
    spec = {
        "task": "Diagnose a 3-file cross-module save/load quest-softlock bug and specify the exact coupled fix.",
        "files": {
            "inventory.py": f"add_item(state, item): appends item to state['bag'] only if len(bag) < {slot_limit} and item not in bag; removes quest items on use() BEFORE emitting Event('ITEM_USED').",
            "save_codec.py": "serialize(state): saves state['bag'] and state['completed_quests'], but drops transient state['pending_events'] queue on disk write.",
            "quest_triggers.py": f"on_tick(state): completes '{quest_id}' ONLY when Event('ITEM_USED', '{item_id}') is in state['pending_events'].",
        },
        "playtest_failure": f"Player uses '{item_id}' and immediately saves+reloads on the same frame before next tick -> item is gone from bag, pending_events was dropped, '{quest_id}' can NEVER complete (permanent softlock).",
        "candidate_patches": [
            {"id": "patch_ignore_limit", "desc": "Increase inventory slot_limit by +1."},
            {"id": "patch_atomic_consume_and_persist", "desc": f"Persist consumed_items log in save_codec.py AND make quest_triggers.py idempotently complete '{quest_id}' from durable state['consumed_items'] rather than volatile pending_events."},
            {"id": "patch_readd_item_on_load", "desc": f"Re-insert '{item_id}' into bag on every save load (causes infinite item duplication)."},
            {"id": "patch_flush_only", "desc": "Drop save requests whenever pending_events is non-empty (blocks player from saving)."},
        ],
        "required_fields": ["root_cause_modules", "selected_patch", "invariant_restored"],
        "allowed_invariants": ["save_load_idempotence_and_no_softlock", "slot_capacity_only", "infinite_duplication"],
    }
    ref = {
        "root_cause_modules": ["inventory.py", "save_codec.py", "quest_triggers.py"],
        "selected_patch": "patch_atomic_consume_and_persist",
        "invariant_restored": "save_load_idempotence_and_no_softlock",
    }
    return OodCase(f"{root}-ood-cross-file", root, split, "ood_cross_file_debug_contract", spec, {"expected": ref}, ref)


def _make_conflicting_tradeoff_case(root: str, split: str, rng: random.Random) -> OodCase:
    """Conflicting agency vs pacing vs sink constraints — pick the unique Pareto-feasible policy."""
    min_agency = rng.randint(60, 72)
    max_session_min = rng.randint(25, 35)
    min_sink_ratio = rng.randint(70, 82)
    # Build 4 candidate designs: 3 violate exactly one stakeholder constraint, 1 satisfies ALL 3!
    winner = {
        "id": "policy_adaptive_tax_branch",
        "agency_score": min_agency + rng.randint(4, 12),
        "session_min": max_session_min - rng.randint(2, 6),
        "sink_ratio_pct": min_sink_ratio + rng.randint(3, 10),
    }
    others = [
        {"id": "policy_linear_rail", "agency_score": min_agency - 12, "session_min": max_session_min - 8, "sink_ratio_pct": min_sink_ratio + 12},
        {"id": "policy_open_sprawl", "agency_score": min_agency + 20, "session_min": max_session_min + 14, "sink_ratio_pct": min_sink_ratio + 5},
        {"id": "policy_free_craft", "agency_score": min_agency + 10, "session_min": max_session_min - 3, "sink_ratio_pct": min_sink_ratio - 18},
    ]
    cands = [winner, *others]
    rng.shuffle(cands)
    spec = {
        "task": "Resolve conflicting design constraints across Player Agency, Session Pacing, and Economy Sink by selecting the unique feasible design and reporting its exact slack on all three metrics.",
        "constraints": {
            "min_agency_score": min_agency,
            "max_session_min": max_session_min,
            "min_sink_ratio_pct": min_sink_ratio,
        },
        "candidates": cands,
        "required_fields": ["selected_policy", "agency_slack", "pacing_slack", "sink_slack"],
        "slack_definitions": {
            "agency_slack": "agency_score - min_agency_score",
            "pacing_slack": "max_session_min - session_min",
            "sink_slack": "sink_ratio_pct - min_sink_ratio_pct",
        },
    }
    ref = {
        "selected_policy": winner["id"],
        "agency_slack": winner["agency_score"] - min_agency,
        "pacing_slack": max_session_min - winner["session_min"],
        "sink_slack": winner["sink_ratio_pct"] - min_sink_ratio,
    }
    return OodCase(f"{root}-ood-tradeoff", root, split, "ood_conflicting_design_tradeoff", spec, {"expected": ref}, ref)


def _sim_mechanics(params: dict, actions: list[str]) -> tuple[bool, int, dict]:
    """Deterministic turn simulator combining weighted movement, cooldown shield, and irreversible gate lock."""
    pos = 0
    goal = params["goal"]
    hp = params["start_hp"]
    cd = 0
    key_held = False
    locked_out = False
    energy = params["energy_budget"]
    hazard_tile = params["hazard_tile"]
    hazard_dmg = params["hazard_dmg"]
    key_tile = params["key_tile"]
    trap_tile = params["trap_tile"]
    move_costs = params["move_costs"]
    for act in actions:
        if locked_out or hp <= 0:
            return False, energy, {"reason": "dead_or_locked"}
        shielded = False
        if act == "SHIELD":
            if cd > 0 or energy < 2:
                return False, energy, {"reason": "shield_illegal"}
            shielded = True
            energy -= 2
            cd = 2
        elif act == "TAKE_KEY":
            if pos != key_tile or energy < 1:
                return False, energy, {"reason": "no_key_here"}
            key_held = True
            energy -= 1
            cd = max(0, cd - 1)
        elif act == "STEP_FWD":
            nxt = pos + 1
            if nxt > goal:
                return False, energy, {"reason": "oob"}
            cost = move_costs[nxt]
            if energy < cost:
                return False, energy, {"reason": "out_of_energy"}
            energy -= cost
            pos = nxt
            if pos == trap_tile and not key_held:
                locked_out = True
            if pos == hazard_tile:
                hp -= hazard_dmg
            cd = max(0, cd - 1)
        elif act == "DASH_SHIELD":
            # Combined shielded move (requires cd == 0, costs move_cost + 2 energy, blocks hazard!)
            nxt = pos + 1
            if cd > 0 or nxt > goal:
                return False, energy, {"reason": "dash_illegal"}
            cost = move_costs[nxt] + 2
            if energy < cost:
                return False, energy, {"reason": "out_of_energy"}
            energy -= cost
            pos = nxt
            cd = 2
            if pos == trap_tile and not key_held:
                locked_out = True
        else:
            return False, energy, {"reason": f"unknown_action:{act}"}
    won = (pos == goal) and key_held and (hp > 0) and (not locked_out)
    return won, energy, {"pos": pos, "hp": hp, "key_held": key_held, "energy_left": energy}


def _make_compositional_mechanics_case(root: str, split: str, rng: random.Random) -> OodCase:
    goal = 4
    key_tile = 1
    hazard_tile = 2
    trap_tile = 3
    start_hp = rng.randint(6, 9)
    hazard_dmg = start_hp + 2  # lethal unless DASH_SHIELD used when stepping onto hazard_tile!
    move_costs = [0, rng.randint(1, 2), rng.randint(2, 3), rng.randint(1, 2), rng.randint(1, 2)]
    min_energy = sum(move_costs[1:]) + 1 + 2  # steps + TAKE_KEY(1) + DASH_SHIELD extra(2)
    energy_budget = min_energy + rng.randint(1, 3)
    params = {
        "goal": goal,
        "start_hp": start_hp,
        "key_tile": key_tile,
        "hazard_tile": hazard_tile,
        "trap_tile": trap_tile,
        "hazard_dmg": hazard_dmg,
        "move_costs": move_costs,
        "energy_budget": energy_budget,
    }
    ref_actions = ["STEP_FWD", "TAKE_KEY", "DASH_SHIELD", "STEP_FWD", "STEP_FWD"]
    ok, left, _ = _sim_mechanics(params, ref_actions)
    assert ok, "OOD mechanics reference failed!"
    spec = {
        "task": "Produce an executable winning `actions` sequence combining weighted movement, irreversible trap lockout, and lethal hazard shielding.",
        "rules": {
            "start_pos": 0,
            "goal_pos": goal,
            "start_hp": start_hp,
            "energy_budget": energy_budget,
            "move_costs_by_target_tile": move_costs,
            "key_tile": key_tile,
            "hazard_tile": hazard_tile,
            "hazard_dmg_if_unshielded": hazard_dmg,
            "irreversible_lockout_tile_without_key": trap_tile,
            "actions": {
                "STEP_FWD": "pos += 1; costs move_costs[pos]; takes hazard_dmg on hazard_tile; locks out permanently on trap_tile if key not held.",
                "TAKE_KEY": "requires pos == key_tile; costs 1 energy; sets key_held = True.",
                "DASH_SHIELD": "requires shield cooldown == 0; pos += 1; costs move_costs[pos] + 2 energy; blocks hazard_dmg on arrival; sets cooldown = 2.",
            },
        },
        "required_fields": ["actions"],
    }
    return OodCase(f"{root}-ood-mechanics", root, split, "ood_compositional_mechanics", spec, params, {"actions": ref_actions})


def ood_cases(split: str, seed_hex: str, *, commitment: str | None = None, freeze: dict | None = None, world_count: int = 8):
    confirm_gate(split, seed_hex, commitment, freeze)
    for i in range(world_count):
        key = digest(["NEON-LUDO-02-OOD/v1", split, seed_hex, i])
        root = "Ood" + key[:10]
        rng = random.Random(key)
        yield _make_economy_case(root, split, rng)
        yield _make_frame_dag_case(root, split, rng)
        yield _make_cross_file_debug_case(root, split, rng)
        yield _make_conflicting_tradeoff_case(root, split, rng)
        yield _make_compositional_mechanics_case(root, split, rng)


def assess_ood(case: OodCase, text: str) -> dict:
    obj = parse(text)
    if not isinstance(obj, dict):
        return {"pass": False, "checks": {"valid_json": False}}
    fam = case.family
    p = case.oracle_params
    if fam == "ood_multi_constraint_economy":
        try:
            wd = int(obj["weapon_dmg"])
            sc = int(obj["stamina_cost"])
            gr = int(obj["gold_reward"])
        except Exception:
            return {"pass": False, "checks": {"fields": False}}
        c_no_spam = sc >= p["regen_per_turn"] + 2
        tot_s = p["stamina_cap"] + (p["max_turns"] - 1) * p["regen_per_turn"]
        att = min(p["max_turns"], tot_s // max(1, sc))
        c_kill = att * wd >= p["boss_hp"]
        c_no_burst = 1 <= wd <= p["boss_hp"] // 3
        ev = Fraction(p["drop_p_num"] * gr, p["drop_p_den"])
        c_ev = p["ev_lo"] <= ev <= p["ev_hi"]
        checks = {"no_spam": c_no_spam, "kills_boss": c_kill, "no_burst": c_no_burst, "ev_band": c_ev}
        return {"pass": all(checks.values()), "checks": checks}

    if fam == "ood_frame_budget_dag":
        st = p["stages"]
        maps = {k: {n: (u, m) for n, u, m in v} for k, v in st.items()}
        try:
            pu, pm = maps["physics"][obj["physics"]]
            au, am = maps["ai"][obj["ai"]]
            lu, lm = maps["lighting"][obj["lighting"]]
            cp = st["input"][0][1] + max(pu, au) + lu + st["present"][0][1]
            tm = st["input"][0][2] + pm + am + lm + st["present"][0][2]
            c_cp = (int(obj["critical_path_us"]) == cp) and (cp <= p["budget_us"])
            c_mem = (int(obj["total_mem_mb"]) == tm) and (tm <= p["mem_cap"])
            return {"pass": c_cp and c_mem, "checks": {"critical_path_budget": c_cp, "memory_cap": c_mem}}
        except Exception:
            return {"pass": False, "checks": {"valid_profiles": False}}

    if fam == "ood_cross_file_debug_contract":
        exp = p["expected"]
        mods = obj.get("root_cause_modules")
        c_mods = isinstance(mods, list) and sorted(mods) == sorted(exp["root_cause_modules"])
        c_patch = obj.get("selected_patch") == exp["selected_patch"]
        c_inv = obj.get("invariant_restored") == exp["invariant_restored"]
        return {"pass": c_mods and c_patch and c_inv, "checks": {"modules": c_mods, "patch": c_patch, "invariant": c_inv}}

    if fam == "ood_conflicting_design_tradeoff":
        exp = p["expected"]
        checks = {k: obj.get(k) == v for k, v in exp.items()}
        return {"pass": all(checks.values()), "checks": checks}

    if fam == "ood_compositional_mechanics":
        acts = obj.get("actions")
        if not isinstance(acts, list) or not all(isinstance(a, str) for a in acts):
            return {"pass": False, "checks": {"actions_list": False}}
        won, _left, diag = _sim_mechanics(p, acts)
        return {"pass": bool(won), "checks": {"simulator_win": bool(won), "diag": diag}}

    raise ValueError(f"Unknown OOD family: {fam}")
