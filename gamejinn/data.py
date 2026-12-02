"""Versioned task roots and original procedural fixtures."""

from dataclasses import dataclass
from fractions import Fraction
from random import Random


TRACKS = {
    "engine_architecture": "systems",
    "performance": "systems",
    "debugging": "systems",
    "art_assets": "visual",
    "character_design": "visual",
    "game_writing": "narrative",
    "game_design_math": "systems",
    "game_design_humanities": "narrative",
}
ROOTS = {
    "train": (
        ("Brinewick", "Mara", "reef pilot", "warning bell", "fishers", "dock guild", "storms"),
        ("Glassmere", "Senn", "glass blower", "furnace key", "apprentices", "kiln owners", "fuel rationing"),
        ("Hushfen", "Yori", "eel keeper", "sluice handle", "foragers", "water council", "flood season"),
        ("Pinefold", "Kite", "wood carver", "trail marker", "gatherers", "sawmill", "slope erosion"),
        ("Ashbrook", "Nemi", "clay carrier", "fired token", "potters", "dyers", "a dry spring"),
        ("Saltstep", "Varu", "bridge tender", "lift pulley", "traders", "ferry pilots", "shoaling water"),
        ("Rillwake", "Ivo", "weaver", "shuttle pin", "spinners", "shepherds", "cold nights"),
        ("Mothbank", "Talli", "night nurse", "lantern wick", "night workers", "market keepers", "oil scarcity"),
    ),
    "dev": (
        ("Slateford", "Ila", "map mender", "reed compass", "guides", "surveyors", "shifting paths"),
        ("Kettleholt", "Rusk", "baker", "oven seal", "home cooks", "grain millers", "a harvest shortfall"),
        ("Deerweir", "Sola", "dye maker", "dye vat lever", "gardeners", "cloth traders", "water shortages"),
    ),
    "test": (
        ("Rainbarrow", "Fenn", "seed keeper", "seed tin", "tenants", "estate gardeners", "late frost"),
        ("Wrenlock", "Omi", "lock keeper", "iron gauge", "upstream growers", "downstream fishers", "tide reversals"),
        ("Pearldown", "Tavi", "rope maker", "windlass grip", "cliff runners", "quarry stewards", "rockfall"),
    ),
    "routing_test": (
        ("Alderbank", "Pela", "reed cutter", "reed knife", "basket makers", "marsh wardens", "reed blight"),
        ("Flintmere", "Daro", "kiln stoker", "draft pin", "brick makers", "charcoal sellers", "a fuel shortage"),
        ("Spindlewash", "Mako", "tide clerk", "slate board", "net menders", "toll collectors", "a spring tide"),
    ),
}


@dataclass(frozen=True)
class Case:
    id: str
    root: str
    split: str
    competency: str
    verifier: str
    brief: str
    inputs: dict
    fields: dict
    reference: dict

    def visible(self):
        return {"brief": self.brief, "inputs": self.inputs, "output_fields": self.fields}


def make_cases(split):
    for world in ROOTS[split]:
        for variant in range(3 if split == "train" else 1):
            yield from world_cases(split, variant, world)


def world_cases(split, variant, world):
    town, npc, trade, prop, locals_, officials, pressure = world
    rng = Random(f"gamejinn/v1/{town}/{variant}")

    def case(domain, kind, brief, inputs, fields, reference):
        return Case(
            f"{town.lower()}-{variant}-{kind}", town, split, domain, kind,
            f"In {town}, {brief}", inputs, fields, reference,
        )

    order = ["input", "simulate", "collide", "commit", "render"]
    save = ["player_hp", "room_id", "door_flags"]
    transient = ["buffered_input", "frame_alpha", "hit_flash"]
    rng.shuffle(order)
    saves = save + transient
    rng.shuffle(saves)
    yield case(
        "engine_architecture", "pipeline",
        "design a deterministic room engine and choose its persistent state IDs.",
        {"stages": order, "state_ids": saves},
        {
            "tick_order": "All stage IDs in execution order. Sample input, advance, resolve collision, commit events, draw.",
            "save_fields": "Array of IDs needed for a cold reload of gameplay state.",
            "step_hz": "Integer fixed simulation rate of 60 Hz.",
        },
        {"tick_order": ["input", "simulate", "collide", "commit", "render"],
         "save_fields": save, "step_hz": 60},
    )

    n = rng.randrange(5, 14)
    cpu, render = rng.randrange(150, 401, 25), rng.randrange(1800, 2900, 100)
    frames = [rng.randrange(9000, 21001, 500) for _ in range(10)]
    costs = {"pathfind": n * cpu, "draw": render, "audio": 650}
    trace = sorted(frames)
    yield case(
        "performance", "budget",
        "profile a busy room and choose the largest listed cost center.",
        {"enemies": n, "pathfind_per_enemy_us": cpu, "draw_us": render,
         "audio_us": 650, "frames_us": frames, "p95_limit_us": 16667},
        {"listed_total_us": "Sum of pathfinding, draw and audio costs, integer microseconds.",
         "bottleneck": "Largest listed cost center ID.",
         "p95_us": "Nearest-rank p95 frame time, integer microseconds.",
         "over_budget": "Boolean for p95 strictly exceeding limit."},
        {"listed_total_us": sum(costs.values()), "bottleneck": max(costs, key=costs.get),
         "p95_us": trace[9], "over_budget": trace[9] > 16667},
    )

    damage = rng.randrange(1, 4)
    hp = damage + rng.randrange(3, 9)
    retry_frame = rng.randrange(1, 4)
    cooldown = retry_frame + rng.randrange(1, 4)
    yield case(
        "debugging", "double_hit",
        "repair a double hit that appears when two enemies overlap the player.",
        {"start_hp": hp, "damage": damage, "cooldown_frames": cooldown,
         "contacts": [0, 0, retry_frame, cooldown],
         "bad_trace": [hp - damage, hp - 2 * damage, hp - 2 * damage, hp - 3 * damage]},
        {"write_cooldown_at": "One of accepted_contact, end_of_frame, next_room.",
         "blocked_when": "One of frame_lt_ready, frame_le_ready, never. A hit on the exact ready frame is allowed.",
         "hp_trace": "HP after each contact. Accepting a hit immediately sets ready to current frame plus cooldown."},
        {"write_cooldown_at": "accepted_contact", "blocked_when": "frame_lt_ready",
         "hp_trace": [hp - damage] * 3 + [hp - 2 * damage]},
    )

    width = rng.choice([5, 7, 9])
    height = rng.choice([5, 6, 7])
    silhouette = ["." * (width // 2) + "o" + "." * (width // 2)]
    silhouette += ["." * (width // 2 - 1) + "o+o" + "." * (width // 2 - 1)] * (height - 2)
    silhouette += silhouette[:1]
    yield case(
        "art_assets", "sprite",
        f"draw a pixel-art pickup for the {prop}. Make its silhouette readable when enlarged with nearest filtering.",
        {"width": width, "height": height, "symbols": ".o+", "transparent": ".",
         "anchor": [width // 2, height - 1]},
        {"pixels": "Array of strings using only .o+. Include one connected silhouette, a transparent pixel, both opaque colors and an opaque anchor.",
         "origin": "Input anchor as [x,y].", "filter": "Set to nearest."},
        {"pixels": silhouette, "origin": [width // 2, height - 1], "filter": "nearest"},
    )

    yield case(
        "character_design", "character",
        f"design {npc}, a {trade} with a recognizable silhouette and agency in the local dispute.",
        {"name": npc, "trade": trade, "prop": prop, "pressure": pressure,
         "stakeholders": [locals_, officials], "allowed_roles": ["guide", "rival", "merchant"]},
        {"name": "Use the supplied name.", "role": "A listed gameplay role.",
         "silhouette": "One concrete visual description that names the prop.",
         "goal": "One sentence linking the trade to the pressure.", "voice": "One distinct spoken line.",
         "counterpart": "A stakeholder who can disagree."},
        {"name": npc, "role": "guide", "silhouette": f"A hunched shape carries the {prop} above one shoulder.",
         "goal": f"This {trade} wants both groups to keep working through {pressure}.",
         "voice": f"Keep your voice low. The {prop} carries farther than I can.", "counterpart": officials},
    )

    yield case(
        "game_writing", "encounter",
        f"write a short dialogue encounter with {npc}. Give the player two visible choices and distinct consequences.",
        {"speaker": npc, "prop": prop, "pressure": pressure, "rooms": ["square", "lookout"],
         "state": {"trust": 0}, "witnesses": [locals_, officials]},
        {"speaker": "Speaker ID from the brief.", "line": "Spoken setup that mentions the prop.",
         "options": "Two objects with label, reaction, trust_delta (one -1 and one +1), and next_room from the supplied rooms. Each room and consequence must differ."},
        {"speaker": npc, "line": f"I can lend you the {prop} if you'll use it where everyone can see.",
         "options": [
             {"label": "Make the handoff public", "reaction": f"The {locals_} step aside to let you pass.",
              "trust_delta": 1, "next_room": "square"},
             {"label": "Take it up the back path", "reaction": f"{npc} pulls the shutters closed.",
              "trust_delta": -1, "next_room": "lookout"},
         ]},
    )

    a = rng.randrange(1, 5)
    b = rng.randrange(1, 6)
    c = rng.randrange(2, 7)
    gain = rng.randrange(5, 12)
    runs = rng.randrange(2, 5)
    fraction = Fraction(a, a + b + c)
    yield case(
        "game_design_math", "loot",
        "balance a dungeon reward table using exact independent-draw probabilities.",
        {"weights": {"charm": a, "coin": b, "empty": c}, "charm_shards": gain, "draws": runs},
        {"charm_probability": "Exact rational string for one draw, such as 1/2.",
         "at_least_one": "Exact rational string for one or more charms.",
         "mean_shards": "Exact rational string for all draws. Only charms grant shards."},
        {"charm_probability": str(fraction), "at_least_one": str(1 - (1 - fraction) ** runs),
         "mean_shards": str(runs * fraction * gain)},
    )

    yield case(
        "game_design_humanities", "reading",
        f"analyze the values expressed by a resource-sharing mechanic under {pressure}.",
        {"groups": [locals_, officials], "rule": "Give first access to the group with more tokens.",
         "counter_rule": "Give first access to the group that waited longer."},
        {"stakeholders": "Both group strings.", "mechanic": "A sentence applying the token rule to the groups.",
         "dynamic": "A sentence about an incentive or feedback loop produced by the rule.",
         "interpretation": "A sentence about fairness, legitimacy or the politics of access.",
         "counterfactual": "A sentence reasoning about the waiting rule and a tradeoff.",
         "playtest": "A sentence proposing an observable player behavior to record."},
        {"stakeholders": [locals_, officials],
         "mechanic": f"The token count lets either {locals_} or {officials} claim the first turn.",
         "dynamic": "Groups have an incentive to stockpile tokens and protect priority next round.",
         "interpretation": "The rule presents purchasing power as a fair claim to access.",
         "counterfactual": "Waiting first makes access less tied to wealth but gives players an incentive to queue early.",
         "playtest": "Record which group receives first access and how often players hoard tokens."},
    )

    costs = {"east": rng.randrange(1, 5), "west": rng.randrange(1, 5), "down": rng.randrange(1, 5)}
    charm_room = rng.choice(["east", "west"])
    other_room = "west" if charm_room == "east" else "east"
    yield case(
        "engine_architecture", "dungeon",
        f"wire and replay a small dungeon built around finding the {prop} and returning safely.",
        {"rooms": {"hub": ["east", "west", "down"], "east": ["hub"], "west": ["hub"], "down": ["hub"]},
         "start": "hub", "pickup": prop, "pickup_room": charm_room, "cost": costs,
         "gate_room": "down", "available_moves": sum(costs.values()),
         "checkpoint": "hub"},
        {"edges": "Array of objects with from, to, and requires (pickup string or null). Preserve all directed doors. Only entering down is gated.",
         "win_replay": "Array of room IDs starting and finishing at the hub, picking up the item, entering down through the gate, and staying within the movement budget.",
         "locked_replay": "Array of room IDs ending with a premature attempt to enter down from the hub. Show that without the item the move is rejected."},
        {"edges": [
            {"from": "hub", "to": room, "requires": prop if room == "down" else None}
            for room in (charm_room, other_room, "down")
        ] + [{"from": room, "to": "hub", "requires": None} for room in ("east", "west", "down")],
         "win_replay": ["hub", charm_room, "hub", "down", "hub"],
         "locked_replay": ["hub", "down"]},
    )
