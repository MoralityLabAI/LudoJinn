"""Deterministic checks for the public artifact contract and private scoring."""

import json
import re
from fractions import Fraction


def parse(text):
    def pairs(entries):
        result = dict(entries)
        if len(result) != len(entries):
            raise ValueError("duplicate object key")
        return result

    def constant(value):
        raise ValueError(f"invalid JSON value {value}")

    try:
        output = json.loads(text, object_pairs_hook=pairs, parse_constant=constant)
    except (ValueError, RecursionError):
        return None
    return output if type(output) is dict else None


def contract(fields, output):
    if output is None:
        return "Return exactly one JSON object."
    if set(output) != set(fields):
        return f"Use exactly these top-level fields: {', '.join(fields)}."
    return None


def exact(actual, expected):
    if type(actual) is not type(expected):
        return False
    if type(expected) is list:
        return len(actual) == len(expected) and all(exact(a, b) for a, b in zip(actual, expected))
    return actual == expected


def same_ids(actual, expected):
    return (type(actual) is list and all(type(item) is str for item in actual)
            and sorted(actual) == sorted(expected))


def prose(value, limit=240):
    return type(value) is str and 12 <= len(value.strip()) <= limit and len(value.split()) >= 3


def mentions(value, term):
    return type(value) is str and term.casefold() in value.casefold()


def sprite(inputs, output):
    w, h, colors = inputs["width"], inputs["height"], inputs["symbols"]
    rows = output["pixels"]
    shape = type(rows) is list and len(rows) == h and all(type(r) is str and len(r) == w for r in rows)
    canvas = set("".join(rows)) if shape else set()
    palette = canvas == set(colors)
    opaque = {(x, y) for y, row in enumerate(rows) for x, color in enumerate(row) if color != "."} if shape else set()
    anchor = tuple(inputs["anchor"]) in opaque and exact(output["origin"], inputs["anchor"])
    visited, pending = set(), [next(iter(opaque))] if opaque else []
    while pending:
        point = pending.pop()
        if point not in opaque or point in visited:
            continue
        visited.add(point)
        x, y = point
        pending.extend(((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)))
    return {"dimensions": shape, "palette": palette, "origin": anchor,
            "connected": bool(opaque) and visited == opaque, "filter": output["filter"] == "nearest"}


def character(inputs, output):
    return {
        "name": output["name"] == inputs["name"],
        "role": output["role"] in inputs["allowed_roles"],
        "silhouette": prose(output["silhouette"]) and mentions(output["silhouette"], inputs["prop"]),
        "goal": prose(output["goal"]) and all(mentions(output["goal"], inputs[key]) for key in ("trade", "pressure")),
        "voice": prose(output["voice"], 140),
        "counterpart": output["counterpart"] in inputs["stakeholders"],
    }


def reading(inputs, output):
    return {
        "stakeholders": same_ids(output["stakeholders"], inputs["groups"]),
        "mechanic": prose(output["mechanic"]) and mentions(output["mechanic"], "token"),
        "dynamic": prose(output["dynamic"]),
        "interpretation": prose(output["interpretation"]),
        "counterfactual": prose(output["counterfactual"]) and mentions(output["counterfactual"], "wait"),
        "playtest": prose(output["playtest"]),
        "distinct": len({v.strip().casefold() for v in output.values() if type(v) is str}) == 5,
    }


def encounter(inputs, output):
    opts = output["options"]
    shape = type(opts) is list and len(opts) == 2 and all(
        type(o) is dict and set(o) == {"label", "reaction", "trust_delta", "next_room"} for o in opts
    )
    labels = [o["label"].strip().casefold() for o in opts if type(o["label"]) is str] if shape else []
    reactions = [o["reaction"].strip().casefold() for o in opts if type(o["reaction"]) is str] if shape else []
    deltas = [o["trust_delta"] for o in opts if type(o["trust_delta"]) is int] if shape else []
    rooms = [o["next_room"] for o in opts] if shape else []
    return {
        "speaker": output["speaker"] == inputs["speaker"],
        "setup": prose(output["line"]) and mentions(output["line"], inputs["prop"]),
        "choice": len(set(labels)) == 2 and all(2 <= len(label) <= 55 for label in labels),
        "reaction": len(set(reactions)) == 2 and all(prose(r) for r in reactions),
        "state": sorted(deltas) == [-1, 1],
        "continuity": same_ids(rooms, inputs["rooms"]),
    }


def dungeon(inputs, output):
    target = {(a, b): inputs["pickup"] if b == inputs["gate_room"] else None
              for a, neighbors in inputs["rooms"].items() for b in neighbors}
    edges = output["edges"]
    valid = type(edges) is list and all(
        type(edge) is dict and set(edge) == {"from", "to", "requires"}
        and all(type(edge[k]) is str for k in ("from", "to"))
        for edge in edges
    )
    actual = {(e["from"], e["to"]): e["requires"] for e in edges} if valid else {}
    wiring = valid and len(edges) == len(actual) and actual == target
    win, locked = output["win_replay"], output["locked_replay"]
    return {
        "wiring": wiring,
        "playable": wiring and replay(inputs, actual, win, negative=False),
        "gate_regression": wiring and replay(inputs, actual, locked, negative=True),
    }


def replay(inputs, edges, path, *, negative):
    if type(path) is not list or not 2 <= len(path) <= 32:
        return False
    if not all(type(room) is str and room in inputs["rooms"] for room in path) or path[0] != inputs["start"]:
        return False
    has_item = gate_visited = False
    balance = inputs["available_moves"]
    for index, (source, dest) in enumerate(zip(path, path[1:])):
        if (source, dest) not in edges:
            return False
        if edges[source, dest] is not None and not has_item:
            return negative and index == len(path) - 2 and dest == inputs["gate_room"]
        balance -= inputs["cost"].get(dest, 0)
        if balance < 0:
            return False
        has_item |= dest == inputs["pickup_room"]
        gate_visited |= dest == inputs["gate_room"]
    return not negative and has_item and gate_visited and path[-1] == inputs["checkpoint"]


def hit_checks(inputs, output):
    ready, hp, trace = 0, inputs["start_hp"], []
    for frame in inputs["contacts"]:
        if frame >= ready:
            hp -= inputs["damage"]
            ready = frame + inputs["cooldown_frames"]
        trace.append(hp)
    return {"write_cooldown_at": output["write_cooldown_at"] == "accepted_contact",
            "blocked_when": output["blocked_when"] == "frame_lt_ready",
            "hp_trace": exact(output["hp_trace"], trace)}


def rational(actual, expected):
    if type(actual) is not str or not re.fullmatch(r"[+-]?[0-9]{1,20}(?:/[0-9]{1,20})?", actual):
        return False
    try:
        return Fraction(actual) == Fraction(expected)
    except ZeroDivisionError:
        return False


CHECKS = {"sprite": sprite, "character": character, "reading": reading, "encounter": encounter,
          "dungeon": dungeon, "double_hit": hit_checks}


def assess(case, text):
    output = parse(text)
    problem = contract(case.fields, output)
    if problem:
        return {"pass": False, "checks": {"contract": False}, "contract_error": problem}
    if case.verifier in CHECKS:
        checks = CHECKS[case.verifier](case.inputs, output)
    elif case.verifier == "loot":
        checks = {key: rational(output[key], expected) for key, expected in case.reference.items()}
    else:
        checks = {key: exact(output[key], expected) for key, expected in case.reference.items()}
        if case.verifier == "pipeline":
            checks["save_fields"] = same_ids(output["save_fields"], case.reference["save_fields"])
    return {"pass": all(checks.values()), "checks": checks, "contract_error": None}
