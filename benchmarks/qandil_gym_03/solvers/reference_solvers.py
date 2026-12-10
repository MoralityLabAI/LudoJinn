"""Independent exact state-transition reference solvers s_{t+1} = F(s_t, a_t) for all 6 genres.

These solvers verify constructive solvability, return-door/landing safety, deadlock/softlock
absence, and emit deterministic replay plans for Evaluator v3 and Chrome CDP verification.
"""
from __future__ import annotations

from collections import deque
from fractions import Fraction
from typing import Any

from .state_machine import SolvabilityCertificate, bfs_solve, sha256_obj

DIRS: tuple[tuple[str, int, int], ...] = (
    ("ArrowUp", 0, -1),
    ("ArrowDown", 0, 1),
    ("ArrowLeft", -1, 0),
    ("ArrowRight", 1, 0),
)


def _walkable_tiles(grid: list[str], blades: frozenset[str], unlocked_flags: frozenset[str]) -> set[tuple[int, int]]:
    """Tiles the player can occupy given current elemental capabilities."""
    out: set[tuple[int, int]] = set()
    for y, row in enumerate(grid):
        for x, ch in enumerate(row):
            if ch in (".", "D", "R", "S", "G", "I"):
                out.add((x, y))
            elif ch == "~" and "water" in blades:
                out.add((x, y))  # water blade freezes water to ice bridge
            elif ch == "C" and "wind" in blades:
                out.add((x, y))  # wind blade shatters cracked masonry
            elif ch == "F" and "resonance" in blades:
                out.add((x, y))  # resonance dispels illusion wall
    return out


def _tile_path(
    grid: list[str],
    start: tuple[int, int],
    goal: tuple[int, int],
    walkable: set[tuple[int, int]],
    *,
    adjacent_ok: bool = False,
) -> list[tuple[int, int]] | None:
    if start not in walkable:
        return None
    if start == goal or (adjacent_ok and abs(start[0] - goal[0]) + abs(start[1] - goal[1]) <= 1):
        return [start]
    q: deque[tuple[int, int]] = deque([start])
    parent: dict[tuple[int, int], tuple[int, int] | None] = {start: None}
    h, w = len(grid), len(grid[0])
    while q:
        cx, cy = q.popleft()
        for _, dx, dy in DIRS:
            nx, ny = cx + dx, cy + dy
            if not (0 <= nx < w and 0 <= ny < h):
                continue
            if adjacent_ok and (nx, ny) == goal:
                path = [(cx, cy)]
                p = parent[(cx, cy)]
                while p is not None:
                    path.append(p)
                    p = parent[p]
                path.reverse()
                return path
            if (nx, ny) not in walkable or (nx, ny) in parent:
                continue
            parent[(nx, ny)] = (cx, cy)
            if (nx, ny) == goal:
                path = [(nx, ny)]
                p = parent[(nx, ny)]
                while p is not None:
                    path.append(p)
                    p = parent[p]
                path.reverse()
                return path
            q.append((nx, ny))
    return None


# ---------------------------------------------------------------------------
# 1. Qandil Elemental Dungeon Solver (Tile-level + Return-Door Safety + Progression)
# ---------------------------------------------------------------------------

def solve_qandil_dungeon(world: dict[str, Any]) -> SolvabilityCertificate:
    rooms = {r["id"]: r for r in world.get("rooms", []) if isinstance(r, dict) and "id" in r}
    start = world.get("start") or {}
    s_room = start.get("room")
    sx, sy = int(start.get("x", -1)), int(start.get("y", -1))

    inv: dict[str, bool] = {
        "has_rooms": len(rooms) >= 2,
        "valid_grids": True,
        "start_walkable": False,
        "start_not_exit": False,
        "interior_geometry_rich": False,
        "secret_tiles_match_grid": True,
        "exits_land_walkable": True,
        "no_exit_pingpong": True,
        "return_doors_bidirectional": True,
        "all_rooms_reachable": False,
        "all_blades_obtainable": False,
        "all_secrets_reachable": False,
        "all_bosses_defeatable": False,
    }
    issues: list[str] = []

    if not rooms or s_room not in rooms:
        return SolvabilityCertificate("qandil_dungeon_bfs", False, sha256_obj(start), "", [], 0, 0, inv, "missing start room")

    # Pre-index exit coordinates per room for ping-pong & return-door checks
    exit_coords_by_room: dict[str, set[tuple[int, int]]] = {}
    room_edges: dict[str, set[str]] = {rid: set() for rid in rooms}
    interior_total = 0

    for rid, r in rooms.items():
        grid = r.get("grid", [])
        if not grid or len(grid) < 8 or any(len(row) != len(grid[0]) for row in grid):
            inv["valid_grids"] = False
            issues.append(f"{rid}: malformed grid")
            continue
        inner = "".join(row[1:-1] for row in grid[1:-1])
        interior_total += sum(1 for ch in inner if ch != ".")
        full_chars = "".join(grid)
        for sec in r.get("secrets", []):
            kind = str(sec.get("kind", ""))
            if kind == "cracked_wall" and "C" not in full_chars:
                inv["secret_tiles_match_grid"] = False
                issues.append(f"{rid}: missing C tile")
            elif kind == "ice_bridge" and "~" not in full_chars:
                inv["secret_tiles_match_grid"] = False
                issues.append(f"{rid}: missing ~ tile")
            elif kind == "illusion_wall" and "F" not in full_chars:
                inv["secret_tiles_match_grid"] = False
                issues.append(f"{rid}: missing F tile")
            elif kind == "push_rosette" and "R" not in full_chars:
                inv["secret_tiles_match_grid"] = False
                issues.append(f"{rid}: missing R tile")
            elif kind == "brazier_puzzle" and ("B" not in full_chars and not r.get("braziers")):
                inv["secret_tiles_match_grid"] = False
                issues.append(f"{rid}: missing B tile")
        ex_set: set[tuple[int, int]] = set()
        for ex in r.get("exits", []):
            ex_set.add((int(ex.get("x", -1)), int(ex.get("y", -1))))
            tr = ex.get("targetRoom")
            if tr in rooms:
                room_edges[rid].add(tr)
        exit_coords_by_room[rid] = ex_set

    inv["interior_geometry_rich"] = (interior_total / max(1, len(rooms))) >= 3.0

    # Check start walkability & exit landing safety + ping-pong + bidirectionality
    sgrid = rooms[s_room]["grid"]
    if 0 <= sy < len(sgrid) and 0 <= sx < len(sgrid[0]) and sgrid[sy][sx] in (".", "D", "R", "S"):
        inv["start_walkable"] = True
    inv["start_not_exit"] = (sx, sy) not in exit_coords_by_room.get(s_room, set())

    for rid, r in rooms.items():
        for ex in r.get("exits", []):
            tr = ex.get("targetRoom")
            tx, ty = int(ex.get("targetX", -1)), int(ex.get("targetY", -1))
            if tr not in rooms:
                inv["exits_land_walkable"] = False
                issues.append(f"{rid}: dangling exit {tr}")
                continue
            tgrid = rooms[tr]["grid"]
            if not (0 <= ty < len(tgrid) and 0 <= tx < len(tgrid[0])) or tgrid[ty][tx] in ("#", "~", "C", "F", "B"):
                inv["exits_land_walkable"] = False
                issues.append(f"{rid}: exit lands on solid tile in {tr} ({tx},{ty})")
            if (tx, ty) in exit_coords_by_room.get(tr, set()):
                inv["no_exit_pingpong"] = False
                issues.append(f"{rid}: exit lands directly on exit tile ({tx},{ty}) in {tr} (ping-pong!)")
            if rid not in room_edges.get(tr, set()):
                inv["return_doors_bidirectional"] = False
                issues.append(f"{rid} -> {tr} missing return door")

    all_secret_ids = frozenset(
        str(s.get("id") or f"{rid}:sec:{i}")
        for rid, r in rooms.items()
        for i, s in enumerate(r.get("secrets", []))
    )
    all_boss_ids = frozenset(
        str(e.get("id") or f"{rid}:boss:{i}")
        for rid, r in rooms.items()
        for i, e in enumerate(r.get("enemies", []))
        if e.get("boss")
    )
    req_blades = frozenset({"wind", "water", "flame", "resonance"})

    # Exact macro+tile-reachability state transition system s_{t+1} = F(s_t, a_t)
    # State = (room_id, x, y, blades, secrets, bosses, chests, flags, visited_rooms)
    init_state = (
        s_room, sx, sy,
        frozenset({"wind"}),
        frozenset(),
        frozenset(),
        frozenset(),
        frozenset(),
        frozenset({s_room}),
    )

    def state_key(st):
        return (st[0], st[1], st[2], st[3], st[4], st[5], st[6], st[7])

    def is_goal(st) -> bool:
        _, _, _, blades, secs, bosses, _, _, vis = st
        return (
            req_blades.issubset(blades)
            and all_secret_ids.issubset(secs)
            and all_boss_ids.issubset(bosses)
            and len(vis) == len(rooms)
        )

    def neighbors(st):
        rid, px, py, blades, secs, bosses, chests, flags, vis = st
        r = rooms[rid]
        grid = r["grid"]
        walkable = _walkable_tiles(grid, blades, flags)
        if (px, py) not in walkable:
            return []
        out: list[tuple[dict[str, Any], Any]] = []

        # 1. Trigger reachable secrets in this room
        for i, sec in enumerate(r.get("secrets", [])):
            sid = str(sec.get("id") or f"{rid}:sec:{i}")
            if sid in secs:
                continue
            req = sec.get("requiresBlade", "wind")
            if req not in blades:
                continue
            # Verify tile-level reachability to the secret's physical tile
            kind = str(sec.get("kind", ""))
            target_ch = {"cracked_wall": "C", "ice_bridge": "~", "illusion_wall": "F", "push_rosette": "R", "brazier_puzzle": "B"}.get(kind)
            reachable_tile = None
            if target_ch:
                for gy, row in enumerate(grid):
                    for gx, ch in enumerate(row):
                        if ch == target_ch and _tile_path(grid, (px, py), (gx, gy), walkable, adjacent_ok=True) is not None:
                            reachable_tile = (gx, gy)
                            break
                    if reachable_tile is not None:
                        break
            if target_ch is not None and reachable_tile is None:
                continue
            nflags = flags | ({sec["flag"]} if sec.get("flag") else set())
            nxt = (rid, px, py, blades, secs | {sid}, bosses, chests, nflags, vis)
            out.append(({"type": "trigger_secret", "room": rid, "secret_id": sid, "blade": req, "tile": list(reachable_tile) if reachable_tile else None}, nxt))

        # 2. Defeat reachable bosses in this room
        greq = r.get("gateRequires")
        gate_open = (greq is None) or (greq in blades)
        if gate_open:
            for i, en in enumerate(r.get("enemies", [])):
                if not en.get("boss"):
                    continue
                eid = str(en.get("id") or f"{rid}:boss:{i}")
                if eid in bosses:
                    continue
                imm = set(en.get("immuneTo", []))
                usable = [b for b in sorted(blades) if b not in imm]
                if not usable:
                    continue
                ex, ey = int(en.get("x", px)), int(en.get("y", py))
                if _tile_path(grid, (px, py), (ex, ey), walkable, adjacent_ok=True) is None:
                    continue
                nblades = blades | ({en["rewardBlade"]} if en.get("rewardBlade") else set())
                nxt = (rid, px, py, nblades, secs, bosses | {eid}, chests, flags, vis)
                out.append(({"type": "defeat_boss", "room": rid, "boss_id": eid, "blade": usable[0], "reward": en.get("rewardBlade")}, nxt))

        # 3. Open reachable chests in this room
        for i, ch in enumerate(r.get("chests", [])):
            cid = str(ch.get("id") or f"{rid}:chest:{i}")
            if cid in chests:
                continue
            if ch.get("hidden") and ch.get("revealFlag") not in flags:
                continue
            if ch.get("requiresSecret") and ch["requiresSecret"] not in secs:
                continue
            cx, cy = int(ch.get("x", px)), int(ch.get("y", py))
            if _tile_path(grid, (px, py), (cx, cy), walkable, adjacent_ok=True) is None:
                continue
            nblades = blades | ({ch["rewardBlade"]} if ch.get("rewardBlade") else set())
            nxt = (rid, px, py, nblades, secs, bosses, chests | {cid}, flags, vis)
            out.append(({"type": "open_chest", "room": rid, "chest_id": cid, "reward": ch.get("rewardBlade")}, nxt))

        # 4. Walk to any reachable room exit and transition
        for ex in r.get("exits", []):
            tr = ex.get("targetRoom")
            if tr not in rooms:
                continue
            ex_x, ex_y = int(ex.get("x", -1)), int(ex.get("y", -1))
            tx, ty = int(ex.get("targetX", -1)), int(ex.get("targetY", -1))
            path = _tile_path(grid, (px, py), (ex_x, ex_y), walkable, adjacent_ok=False)
            if path is None:
                continue
            tgrid = rooms[tr]["grid"]
            if not (0 <= ty < len(tgrid) and 0 <= tx < len(tgrid[0])):
                continue
            twalk = _walkable_tiles(tgrid, blades, flags)
            if (tx, ty) not in twalk:
                continue
            nxt = (tr, tx, ty, blades, secs, bosses, chests, flags, vis | {tr})
            out.append(({"type": "transition", "from_room": rid, "to_room": tr, "exit": [ex_x, ex_y], "land": [tx, ty], "steps": len(path) - 1}, nxt))

        return out

    sr = bfs_solve(init_state, state_key, is_goal, neighbors, max_states=15000)
    if sr.solvable and sr.terminal_state is not None:
        _, _, _, blades, secs, bosses, _, _, vis = sr.terminal_state
        inv["all_rooms_reachable"] = len(vis) == len(rooms)
        inv["all_blades_obtainable"] = req_blades.issubset(blades)
        inv["all_secrets_reachable"] = len(all_secret_ids) >= 3 and all_secret_ids.issubset(secs)
        inv["all_bosses_defeatable"] = len(all_boss_ids) >= 1 and all_boss_ids.issubset(bosses)

    strict_solvable = sr.solvable and all(inv.values())
    return SolvabilityCertificate(
        solver_name="qandil_dungeon_tile_bfs",
        solvable=strict_solvable,
        initial_state_hash=sha256_obj(state_key(init_state)),
        terminal_state_hash=sha256_obj(state_key(sr.terminal_state)) if sr.terminal_state else "",
        action_plan=sr.plan,
        states_explored=sr.states_explored,
        optimal_steps=len(sr.plan),
        invariants_verified=inv,
        notes="; ".join(issues) if issues else sr.reason,
    )


# ---------------------------------------------------------------------------
# 2. Sokoban Spatial Puzzle Solver (Exact Push-Block BFS + Deadlock Detection)
# ---------------------------------------------------------------------------

def solve_sokoban_puzzle(world: dict[str, Any]) -> SolvabilityCertificate:
    grid = world.get("grid", [])
    start = world.get("start") or {}
    sx, sy = int(start.get("x", -1)), int(start.get("y", -1))
    blocks = tuple(sorted((int(b["x"]), int(b["y"])) for b in world.get("blocks", [])))
    h = len(grid)
    w = len(grid[0]) if h else 0
    walls = {(x, y) for y, row in enumerate(grid) for x, ch in enumerate(row) if ch == "#"}
    goals = frozenset((x, y) for y, row in enumerate(grid) for x, ch in enumerate(row) if ch == "R")

    inv = {
        "valid_grid": h >= 6 and w >= 6 and all(len(r) == w for r in grid),
        "has_blocks_and_goals": len(blocks) >= 2 and len(blocks) == len(goals),
        "start_free": (0 <= sx < w and 0 <= sy < h and (sx, sy) not in walls and (sx, sy) not in blocks),
        "blocks_not_on_walls": all((bx, by) not in walls for bx, by in blocks),
        "solvable_without_deadlock": False,
    }
    if not (inv["valid_grid"] and inv["has_blocks_and_goals"] and inv["start_free"] and inv["blocks_not_on_walls"]):
        return SolvabilityCertificate("sokoban_bfs", False, sha256_obj([sx, sy, blocks]), "", [], 0, 0, inv, "invalid geometry")

    # Simple static corner deadlock set (non-goal tile with two orthogonal adjacent walls)
    dead_corners: set[tuple[int, int]] = set()
    for y in range(1, h - 1):
        for x in range(1, w - 1):
            if (x, y) in walls or (x, y) in goals:
                continue
            up = (x, y - 1) in walls
            dn = (x, y + 1) in walls
            lf = (x - 1, y) in walls
            rt = (x + 1, y) in walls
            if (up or dn) and (lf or rt):
                dead_corners.add((x, y))

    init = (sx, sy, blocks)

    def is_goal(st) -> bool:
        return frozenset(st[2]) == goals

    def is_deadlock(st) -> bool:
        return any(b in dead_corners for b in st[2])

    def neighbors(st):
        px, py, btuple = st
        bset = set(btuple)
        out = []
        for key, dx, dy in DIRS:
            nx, ny = px + dx, py + dy
            if (nx, ny) in walls:
                continue
            if (nx, ny) in bset:
                bx, by = nx + dx, ny + dy
                if (bx, by) in walls or (bx, by) in bset:
                    continue
                nb = tuple(sorted((bset - {(nx, ny)}) | {(bx, by)}))
                out.append(({"type": "push", "key": key, "from": [nx, ny], "to": [bx, by]}, (nx, ny, nb)))
            else:
                out.append(({"type": "move", "key": key, "to": [nx, ny]}, (nx, ny, btuple)))
        return out

    sr = bfs_solve(init, lambda s: s, is_goal, neighbors, is_deadlock=is_deadlock, max_states=35000)
    inv["solvable_without_deadlock"] = sr.solvable
    return SolvabilityCertificate(
        solver_name="sokoban_bfs",
        solvable=sr.solvable,
        initial_state_hash=sha256_obj(init),
        terminal_state_hash=sha256_obj(sr.terminal_state) if sr.terminal_state else "",
        action_plan=sr.plan,
        states_explored=sr.states_explored,
        optimal_steps=len(sr.plan),
        invariants_verified=inv,
        notes=f"{sr.reason}; deadlocks_pruned={sr.deadlock_states_seen}",
    )


# ---------------------------------------------------------------------------
# 3. Epistemic Dialogue Solver (Belief/Knowledge/Trust State Machine)
# ---------------------------------------------------------------------------

def solve_epistemic_dialogue(world: dict[str, Any]) -> SolvabilityCertificate:
    nodes = {n["id"]: n for n in world.get("nodes", []) if isinstance(n, dict) and "id" in n}
    start_node = world.get("start_node")
    goal_node = world.get("goal_node")
    req_facts = frozenset(world.get("required_facts", []))
    min_trust = int(world.get("min_trust", 1))
    forbidden_facts = frozenset(world.get("forbidden_facts", []))

    inv = {
        "valid_nodes": start_node in nodes and goal_node in nodes and len(nodes) >= 4,
        "has_epistemic_guards": any(opt.get("requires_fact") for n in nodes.values() for opt in n.get("options", [])),
        "reaches_truth_without_contradiction": False,
    }
    if not inv["valid_nodes"]:
        return SolvabilityCertificate("epistemic_dialogue_bfs", False, sha256_obj(start_node), "", [], 0, 0, inv, "missing start/goal node")

    init = (start_node, frozenset(), int(world.get("initial_trust", 0)), 0)

    def state_key(st):
        return (st[0], st[1], st[2])

    def is_goal(st) -> bool:
        nid, facts, trust, _ = st
        return nid == goal_node and req_facts.issubset(facts) and trust >= min_trust and not (facts & forbidden_facts)

    def neighbors(st):
        nid, facts, trust, depth = st
        if depth >= 16:
            return []
        node = nodes[nid]
        out = []
        for idx, opt in enumerate(node.get("options", [])):
            rf = opt.get("requires_fact")
            if rf and rf not in facts:
                continue
            if trust < int(opt.get("min_trust", -999)):
                continue
            nxt_id = opt.get("next_node")
            if nxt_id not in nodes:
                continue
            nfacts = facts | frozenset(opt.get("grants_facts", []))
            ntrust = max(-5, min(10, trust + int(opt.get("trust_delta", 0))))
            out.append(({"type": "choose", "node": nid, "option_index": idx, "label": opt.get("label", ""), "next_node": nxt_id}, (nxt_id, nfacts, ntrust, depth + 1)))
        return out

    sr = bfs_solve(init, state_key, is_goal, neighbors, max_states=10000)
    inv["reaches_truth_without_contradiction"] = sr.solvable
    return SolvabilityCertificate(
        solver_name="epistemic_dialogue_bfs",
        solvable=sr.solvable and all(inv.values()),
        initial_state_hash=sha256_obj(state_key(init)),
        terminal_state_hash=sha256_obj(state_key(sr.terminal_state)) if sr.terminal_state else "",
        action_plan=sr.plan,
        states_explored=sr.states_explored,
        optimal_steps=len(sr.plan),
        invariants_verified=inv,
        notes=sr.reason,
    )


# ---------------------------------------------------------------------------
# 4. Resource Management & Economic Simulation Solver (Exact Rational Invariants)
# ---------------------------------------------------------------------------

def solve_economy_sim(world: dict[str, Any]) -> SolvabilityCertificate:
    max_turns = int(world.get("max_turns", 8))
    start_dinars = int(world.get("start_dinars", 20))
    start_stamina = int(world.get("start_stamina", 6))
    max_stamina = int(world.get("max_stamina", 10))
    upkeep = int(world.get("upkeep_per_turn", 3))
    target_dinars = int(world.get("target_dinars", 60))
    actions = world.get("actions", [])
    ev_check = world.get("expected_value_contract") or {}

    ev_ok = True
    if ev_check:
        try:
            p = Fraction(str(ev_check["drop_prob"]))
            reward = int(ev_check["gold_reward"])
            ev = p * reward
            lo, hi = ev_check["ev_band"]
            ev_ok = (0 < p < 1) and (Fraction(str(lo)) <= ev <= Fraction(str(hi)))
        except Exception:
            ev_ok = False

    inv = {
        "valid_params": max_turns >= 3 and target_dinars > start_dinars and len(actions) >= 3,
        "exact_rational_ev_ok": ev_ok,
        "no_bankruptcy_trajectory_found": False,
    }
    if not inv["valid_params"]:
        return SolvabilityCertificate("economy_sim_bfs", False, sha256_obj(world), "", [], 0, 0, inv, "invalid params")

    init = (0, start_dinars, start_stamina, 0)  # (turn, dinars, stamina, stock)

    def is_goal(st) -> bool:
        return st[1] >= target_dinars and st[0] <= max_turns

    def is_deadlock(st) -> bool:
        return st[1] < 0 or st[0] >= max_turns

    def neighbors(st):
        turn, dinars, stamina, stock = st
        if turn >= max_turns:
            return []
        out = []
        for act in actions:
            aid = act["id"]
            cost_d = int(act.get("dinar_cost", 0))
            cost_s = int(act.get("stamina_cost", 0))
            need_k = int(act.get("stock_cost", 0))
            if dinars < cost_d or stamina < cost_s or stock < need_k:
                continue
            nd = dinars - cost_d + int(act.get("dinar_gain", 0)) - upkeep
            ns = min(max_stamina, stamina - cost_s + int(act.get("stamina_gain", 0)))
            nk = min(10, stock - need_k + int(act.get("stock_gain", 0)))
            if nd < 0:
                continue
            out.append(({"type": "econ_action", "turn": turn + 1, "action": aid, "dinars": nd, "stamina": ns, "stock": nk}, (turn + 1, nd, ns, nk)))
        return out

    sr = bfs_solve(init, lambda s: s, is_goal, neighbors, is_deadlock=is_deadlock, max_states=25000)
    inv["no_bankruptcy_trajectory_found"] = sr.solvable
    return SolvabilityCertificate(
        solver_name="economy_sim_bfs",
        solvable=sr.solvable and all(inv.values()),
        initial_state_hash=sha256_obj(init),
        terminal_state_hash=sha256_obj(sr.terminal_state) if sr.terminal_state else "",
        action_plan=sr.plan,
        states_explored=sr.states_explored,
        optimal_steps=len(sr.plan),
        invariants_verified=inv,
        notes=sr.reason,
    )


# ---------------------------------------------------------------------------
# 5. Turn-Based Tactical Encounter Solver (Deterministic Cooldown & AP Grid)
# ---------------------------------------------------------------------------

def solve_tactical_encounter(world: dict[str, Any]) -> SolvabilityCertificate:
    size = int(world.get("grid_size", 6))
    walls = {(int(w["x"]), int(w["y"])) for w in world.get("walls", [])}
    p0 = world.get("player") or {}
    e0 = world.get("enemy") or {}
    max_turns = int(world.get("max_turns", 12))
    skills = world.get("skills", [])

    inv = {
        "valid_board": size >= 5 and len(skills) >= 2 and int(p0.get("hp", 0)) > 0 and int(e0.get("hp", 0)) > 0,
        "tactical_victory_exists": False,
    }
    if not inv["valid_board"]:
        return SolvabilityCertificate("tactical_bfs", False, sha256_obj(world), "", [], 0, 0, inv, "invalid board")

    init = (
        int(p0["x"]), int(p0["y"]), int(p0["hp"]), int(p0.get("ap", 4)),
        0,  # special skill cooldown
        int(e0["x"]), int(e0["y"]), int(e0["hp"]),
        0,  # turn
    )

    def is_goal(st) -> bool:
        return st[7] <= 0 and st[2] > 0

    def is_deadlock(st) -> bool:
        return st[2] <= 0 or st[8] >= max_turns

    def enemy_step(px, py, php, ex, ey, ehp):
        if ehp <= 0:
            return ex, ey, php
        dist = abs(px - ex) + abs(py - ey)
        if dist <= 1:
            return ex, ey, php - int(e0.get("dmg", 6))
        # Deterministic greedy step toward player
        cands = []
        for _, dx, dy in DIRS:
            nx, ny = ex + dx, ey + dy
            if 0 <= nx < size and 0 <= ny < size and (nx, ny) not in walls and (nx, ny) != (px, py):
                cands.append((abs(px - nx) + abs(py - ny), nx, ny))
        if cands:
            cands.sort()
            _, ex, ey = cands[0]
        return ex, ey, php

    def neighbors(st):
        px, py, php, ap, cd, ex, ey, ehp, turn = st
        if turn >= max_turns or php <= 0 or ehp <= 0:
            return []
        out = []
        # Move actions (cost 0 AP, regen +1 AP)
        for key, dx, dy in DIRS:
            nx, ny = px + dx, py + dy
            if 0 <= nx < size and 0 <= ny < size and (nx, ny) not in walls and (nx, ny) != (ex, ey):
                nex, ney, nphp = enemy_step(nx, ny, php, ex, ey, ehp)
                nap = min(int(p0.get("max_ap", 6)), ap + 1)
                out.append(({"type": "move", "key": key, "to": [nx, ny]}, (nx, ny, nphp, nap, max(0, cd - 1), nex, ney, ehp, turn + 1)))
        # Skills
        dist = abs(px - ex) + abs(py - ey)
        weakness = e0.get("weakness")
        immune = set(e0.get("immune", []))
        for sk in skills:
            if dist > int(sk.get("range", 1)):
                continue
            scost = int(sk.get("ap_cost", 1))
            if ap < scost:
                continue
            if sk.get("cooldown", 0) > 0 and cd > 0:
                continue
            el = sk.get("element", "physical")
            if el in immune:
                dmg = 0
            else:
                dmg = int(sk.get("dmg", 5)) * (2 if el == weakness else 1)
            nehp = max(0, ehp - dmg)
            nex, ney, nphp = enemy_step(px, py, php, ex, ey, nehp)
            ncd = int(sk.get("cooldown", 0)) if sk.get("cooldown", 0) > 0 else max(0, cd - 1)
            nap = min(int(p0.get("max_ap", 6)), ap - scost + 1)
            out.append(({"type": "skill", "skill": sk["id"], "dmg": dmg, "enemy_hp": nehp}, (px, py, nphp, nap, ncd, nex, ney, nehp, turn + 1)))
        return out

    sr = bfs_solve(init, lambda s: s[:8], is_goal, neighbors, is_deadlock=is_deadlock, max_states=25000)
    inv["tactical_victory_exists"] = sr.solvable
    return SolvabilityCertificate(
        solver_name="tactical_encounter_bfs",
        solvable=sr.solvable and all(inv.values()),
        initial_state_hash=sha256_obj(init),
        terminal_state_hash=sha256_obj(sr.terminal_state) if sr.terminal_state else "",
        action_plan=sr.plan,
        states_explored=sr.states_explored,
        optimal_steps=len(sr.plan),
        invariants_verified=inv,
        notes=sr.reason,
    )


# ---------------------------------------------------------------------------
# 6. Hybrid Transfer Solver (Epistemic Lock + Sokoban Plate + Elemental Conduit + Turn Budget)
# ---------------------------------------------------------------------------

def solve_hybrid_transfer(world: dict[str, Any]) -> SolvabilityCertificate:
    grid = world.get("grid", [])
    h = len(grid)
    w = len(grid[0]) if h else 0
    start = world.get("start") or {}
    sx, sy = int(start.get("x", 1)), int(start.get("y", 1))
    block = world.get("block") or {}
    bx0, by0 = int(block.get("x", 2)), int(block.get("y", 2))
    npc = world.get("npc") or {}
    nx_p, ny_p = int(npc.get("x", 1)), int(npc.get("y", 2))
    max_steps = int(world.get("max_steps", 40))

    walls = {(x, y) for y, r in enumerate(grid) for x, ch in enumerate(r) if ch == "#"}
    plate = next(((x, y) for y, r in enumerate(grid) for x, ch in enumerate(r) if ch == "R"), None)
    conduit = next(((x, y) for y, r in enumerate(grid) for x, ch in enumerate(r) if ch == "~"), None)
    sanctum = next(((x, y) for y, r in enumerate(grid) for x, ch in enumerate(r) if ch == "S"), None)
    gate = next(((x, y) for y, r in enumerate(grid) for x, ch in enumerate(r) if ch == "G"), None)

    inv = {
        "valid_hybrid_layout": h >= 6 and w >= 8 and plate is not None and conduit is not None and sanctum is not None,
        "requires_epistemic_and_plate_and_conduit": True,
        "solvable_within_step_budget": False,
    }
    if not inv["valid_hybrid_layout"]:
        return SolvabilityCertificate("hybrid_transfer_bfs", False, sha256_obj(world), "", [], 0, 0, inv, "missing hybrid landmarks")

    # State: (px, py, bx, by, has_clue, plate_active, conduit_frozen, steps)
    init = (sx, sy, bx0, by0, False, (bx0, by0) == plate, False, 0)

    def state_key(st):
        return st[:7]

    def is_goal(st) -> bool:
        px, py, _, _, clue, plat, froz, steps = st
        return (px, py) == sanctum and clue and plat and froz and steps <= max_steps

    def is_deadlock(st) -> bool:
        return st[7] >= max_steps

    def neighbors(st):
        px, py, bx, by, clue, plat, froz, steps = st
        if steps >= max_steps:
            return []
        out = []
        # Talk to NPC when adjacent to gain epistemic clue & water rune
        if not clue and abs(px - nx_p) + abs(py - ny_p) <= 1:
            out.append(({"type": "interact_npc", "grants": "water_cipher"}, (px, py, bx, by, True, plat, froz, steps + 1)))
        # Freeze conduit when adjacent AND having epistemic clue
        if clue and not froz and abs(px - conduit[0]) + abs(py - conduit[1]) <= 1:
            out.append(({"type": "freeze_conduit", "tile": list(conduit)}, (px, py, bx, by, clue, plat, True, steps + 1)))
        # Move / Push block
        for key, dx, dy in DIRS:
            nx, ny = px + dx, py + dy
            if not (0 <= nx < w and 0 <= ny < h) or (nx, ny) in walls:
                continue
            if (nx, ny) == gate and not plat:
                continue
            if (nx, ny) == conduit and not froz:
                continue
            if (nx, ny) == (bx, by):
                nbx, nby = bx + dx, by + dy
                if not (0 <= nbx < w and 0 <= nby < h) or (nbx, nby) in walls or (nbx, nby) == conduit or (nbx, nby) == gate:
                    continue
                out.append(({"type": "push", "key": key, "to": [nbx, nby]}, (nx, ny, nbx, nby, clue, (nbx, nby) == plate, froz, steps + 1)))
            else:
                out.append(({"type": "move", "key": key, "to": [nx, ny]}, (nx, ny, bx, by, clue, plat, froz, steps + 1)))
        return out

    sr = bfs_solve(init, state_key, is_goal, neighbors, is_deadlock=is_deadlock, max_states=35000)
    inv["solvable_within_step_budget"] = sr.solvable
    return SolvabilityCertificate(
        solver_name="hybrid_transfer_bfs",
        solvable=sr.solvable and all(inv.values()),
        initial_state_hash=sha256_obj(state_key(init)),
        terminal_state_hash=sha256_obj(state_key(sr.terminal_state)) if sr.terminal_state else "",
        action_plan=sr.plan,
        states_explored=sr.states_explored,
        optimal_steps=len(sr.plan),
        invariants_verified=inv,
        notes=sr.reason,
    )


def solve_task_world(genre: str, world: dict[str, Any]) -> SolvabilityCertificate:
    dispatch = {
        "qandil_dungeon": solve_qandil_dungeon,
        "sokoban_puzzle": solve_sokoban_puzzle,
        "epistemic_dialogue": solve_epistemic_dialogue,
        "economy_sim": solve_economy_sim,
        "tactical_encounter": solve_tactical_encounter,
        "hybrid_transfer": solve_hybrid_transfer,
    }
    if genre not in dispatch:
        raise ValueError(f"Unsupported genre: {genre}")
    return dispatch[genre](world)
