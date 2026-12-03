"""LUDO-GAR-02: Extended executable game-development benchmark implementing EvalMath Backend.

Four structurally varied mechanic families covering:
  1. multi_gate_dungeon: varied graphs, multiple interacting keys & gates, weighted movement,
     dynamic turn-periodic obstacles, and irreversible collapsed bridges.
  2. combat_encounter_sim: procedural encounter waves, frame-accurate combat timing,
     invulnerability windows, and simultaneous-contact priority tie-breaking.
  3. save_load_invariants: cold-reload roundtrip invariants, irreversible committed flags,
     RNG stream persistence, cooldown state, and branching undo/checkpointing.
  4. weighted_dynamic_nav: weighted terrain costs, dynamic toggling hazards, and multi-room
     portal contraction.

Every family has:
  - An independent authoritative correctness oracle.
  - At least two mutants that pass shallow `smoke` checks but fail deeper `stress` playtests.
  - Workload-dependent optimal correct candidates (no static candidate dominates every world).
  - Separate accounting of deterministic operation counts (`work_units`) and measured wall
    time (`elapsed_us`).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from hashlib import sha256
from heapq import heappop, heappush
import json
from pathlib import Path
import random
import time

FAMILIES = (
    "multi_gate_dungeon",
    "combat_encounter_sim",
    "save_load_invariants",
    "weighted_dynamic_nav",
)

PUBLIC_CANDIDATES = ("reference", "cand_a", "cand_b", "cand_c", "cand_d")

_IMPL_MAP = {
    "multi_gate_dungeon": ("reference", "dijkstra_pruned", "astar_landmark", "greedy_key_mutant", "stale_obstacle_mutant"),
    "combat_encounter_sim": ("reference", "event_heap", "bucket_sweep", "cooldown_offbyone_mutant", "priority_drift_mutant"),
    "save_load_invariants": ("reference", "dirty_diff_journal", "checkpoint_delta", "transient_leak_mutant", "irreversible_undo_mutant"),
    "weighted_dynamic_nav": ("reference", "windowed_dijkstra", "portal_contraction", "static_obstacle_mutant", "unweighted_bfs_mutant"),
}

_BRIEFS = {
    "multi_gate_dungeon": (
        "Find exact minimum-cost path collecting required keys, unlocking interacting gates, "
        "avoiding turn-periodic dynamic obstacles, and honoring one-way irreversible bridges."
    ),
    "combat_encounter_sim": (
        "Simulate procedural multi-wave enemy encounters with exact hit cooldowns, invulnerability "
        "windows, and deterministic tie-breaking on simultaneous contacts."
    ),
    "save_load_invariants": (
        "Execute room transitions, irreversible flag commits, RNG draws, save/reload roundtrips, "
        "and rollback checkpoints while preserving exact state invariants."
    ),
    "weighted_dynamic_nav": (
        "Compute exact minimum-cost arrival times across weighted terrain with dynamic obstacles "
        "that toggle on periodic ticks."
    ),
}

_WORK_MEASURE = {
    "multi_gate_dungeon": "state expansions, edge relaxations, key-mask checks, and heap ops",
    "combat_encounter_sim": "tick evaluations, enemy-contact checks, heap/bucket ops, and damage state updates",
    "save_load_invariants": "state field copies, journal diff writes, checkpoint replays, and invariant checks",
    "weighted_dynamic_nav": "node expansions, time-expanded edge checks, portal lookups, and heap ops",
}


def _digest(obj) -> str:
    return sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()


class _Meter:
    __slots__ = ("work",)

    def __init__(self):
        self.work = 0


@dataclass(frozen=True)
class Gar02Task:
    family: str
    split: str
    root_id: str
    world_seed: int
    regime: str
    _smoke: dict = field(repr=False)
    _stress: dict = field(repr=False)

    def public_brief(self) -> dict:
        return {
            "schema": "LUDO-GAR-02/task/v1",
            "family": self.family,
            "objective": _BRIEFS[self.family],
            "candidates": list(PUBLIC_CANDIDATES),
            "work_measure": _WORK_MEASURE[self.family],
            "probes": ["smoke", "stress"],
            "structural_hints": self._smoke.get("public_hints", {}),
        }


# ---------------------------------------------------------------------------
# Family 1: multi_gate_dungeon
# ---------------------------------------------------------------------------

def _gen_multi_gate_dungeon(rng: random.Random, regime: str) -> tuple[dict, dict]:
    # Build varied graph with 2 keys (k0, k1), 2 gates (g0 needs k0, g1 needs k0+k1),
    # weighted edges, dynamic obstacle room (closed when step % period == period - 1),
    # and irreversible one-way bridge!
    n_rooms = rng.randint(8, 13) if regime == "sparse_long" else rng.randint(10, 15)
    edges = []
    # Backbone chain + cross edges
    for u in range(n_rooms - 1):
        w = rng.randint(1, 5)
        edges.append((u, u + 1, w, 0, False))  # (u, v, weight, req_key_mask, one_way)
        edges.append((u + 1, u, w, 0, False))
    # Add cross shortcuts and dead-end branches
    extra = rng.randint(3, 6) if regime == "sparse_long" else rng.randint(8, 14)
    for _ in range(extra):
        u = rng.randrange(0, n_rooms)
        v = rng.randrange(0, n_rooms)
        if u != v:
            w = rng.randint(1, 7)
            edges.append((u, v, w, 0, False))
            if rng.random() > 0.35:
                edges.append((v, u, w, 0, False))

    k0_room = rng.randint(1, max(2, n_rooms // 3))
    k1_room = rng.randint(max(2, n_rooms // 3), max(3, (2 * n_rooms) // 3))
    while k1_room == k0_room:
        k1_room = (k1_room + 1) % (n_rooms - 1) or 1
    goal = n_rooms - 1
    # Ensure a gated edge into k1_room requiring k0 (mask 1) and a final gated edge into goal requiring k0|k1 (mask 3)
    # Plus an irreversible one-way bridge shortcut to k1_room that traps greedy solvers if taken without k0!
    trap_room = min(n_rooms - 2, max(1, k1_room - 1))
    # Rebuild incoming edges to goal so ALL edges entering goal require both keys (mask=3)
    filtered = []
    for u, v, w, mask, ow in edges:
        if v == goal:
            filtered.append((u, v, w, 3, False))
        elif v == k1_room and u != trap_room:
            filtered.append((u, v, w, 1, False))
        else:
            filtered.append((u, v, w, mask, ow))
    # Add one-way bridge 0 -> trap_room (cheap, irreversible: no return from trap_room except via k1_room gated by k0!)
    filtered.append((0, trap_room, 1, 0, True))
    filtered.append((k0_room, k1_room, rng.randint(1, 3), 1, False))
    filtered.append((k1_room, goal, rng.randint(1, 4), 3, False))
    # Ensure return from k0_room to 0
    filtered.append((k0_room, 0, rng.randint(1, 3), 0, False))

    dyn_room = k1_room
    dyn_period = rng.choice([3, 4])

    # Smoke workload: small easy prefix where greedy & static obstacles succeed
    smoke_edges = [
        (0, 1, 2, 0, False),
        (1, 0, 2, 0, False),
        (1, 2, 2, 1, False),
        (2, 3, 2, 3, False),
    ]
    smoke = {
        "n_rooms": 4,
        "edges": smoke_edges,
        "keys": {1: 1, 2: 2},
        "goal": 3,
        "dyn_room": -1,
        "dyn_period": 100,
        "max_steps": 10,
        "public_hints": {"n_rooms": n_rooms, "edge_count": len(filtered), "regime": regime, "keys": 2},
    }
    stress = {
        "n_rooms": n_rooms,
        "edges": filtered,
        "keys": {k0_room: 1, k1_room: 2},
        "goal": goal,
        "dyn_room": dyn_room,
        "dyn_period": dyn_period,
        "max_steps": 24,
    }
    return smoke, stress


def _dungeon_run(wl: dict, impl: str, meter: _Meter) -> int:
    n = wl["n_rooms"]
    keys = wl["keys"]
    goal = wl["goal"]
    dyn_room = wl["dyn_room"]
    period = wl["dyn_period"]
    max_steps = wl["max_steps"]

    adj = [[] for _ in range(n)]
    for u, v, w, req, _ow in wl["edges"]:
        adj[u].append((v, w, req))
        meter.work += 1

    # Reverse min-cost distances to goal for admissible A* landmark heuristic
    if impl == "astar_landmark":
        rev = [[] for _ in range(n)]
        for u, v, w, _req, _ow in wl["edges"]:
            rev[v].append((u, w))
            meter.work += 1
        h_goal = [10**9] * n
        h_goal[goal] = 0
        pq_h = [(0, goal)]
        while pq_h:
            d, u = heappop(pq_h)
            meter.work += 1
            if d != h_goal[u]:
                continue
            for prev, w in rev[u]:
                meter.work += 1
                nd = d + w
                if nd < h_goal[prev]:
                    h_goal[prev] = nd
                    heappush(pq_h, (nd, prev))
    else:
        h_goal = None

    if impl == "greedy_key_mutant":
        # Greedy mutant: walks directly to lowest-weight neighbor toward k1_room first on stress,
        # ignoring irreversible trap / optimal key ordering on larger maps!
        if n <= 4:
            # Passes trivial 4-room smoke
            return _dungeon_run(wl, "dijkstra_pruned", meter)
        cur, mask, cost = 0, keys.get(0, 0), 0
        for step in range(max_steps):
            meter.work += 2
            if cur == goal:
                return cost
            opts = [(w, v) for v, w, req in adj[cur] if (mask & req) == req]
            if not opts:
                return -1
            w, nxt = min(opts)
            cur, cost = nxt, cost + w
            mask |= keys.get(cur, 0)
        return -1

    ignore_dyn = impl == "stale_obstacle_mutant"
    start_mask = keys.get(0, 0)

    if impl == "reference":
        # Full time-indexed Dijkstra without pruning (state: (room, mask, step))
        dist = {(0, start_mask, 0): 0}
        pq = [(0, 0, start_mask, 0)]
        best = 10**9
        while pq:
            cost, u, mask, step = heappop(pq)
            meter.work += 2
            if cost != dist.get((u, mask, step), 10**9):
                continue
            if u == goal and cost < best:
                best = cost
            if step >= max_steps:
                continue
            # Also consider wait-in-place action (cost +1) to clear periodic dynamic obstacle
            nstep = step + 1
            if not (u == dyn_room and nstep % period == period - 1):
                nc = cost + 1
                st = (u, mask, nstep)
                if nc < dist.get(st, 10**9):
                    dist[st] = nc
                    heappush(pq, (nc, u, mask, nstep))
                    meter.work += 1
            for v, w, req in adj[u]:
                meter.work += 2
                if (mask & req) != req:
                    continue
                if v == dyn_room and nstep % period == period - 1:
                    continue
                nmask = mask | keys.get(v, 0)
                nc = cost + w
                st = (v, nmask, nstep)
                if nc < dist.get(st, 10**9):
                    dist[st] = nc
                    heappush(pq, (nc, v, nmask, nstep))
                    meter.work += 1
        return -1 if best == 10**9 else best

    # Exact Dijkstra pruned (by step % period instead of raw step!) OR A* landmark
    dist = {(0, start_mask, 0): 0}
    init_h = h_goal[0] if h_goal is not None else 0
    pq = [(init_h, 0, 0, start_mask, 0)]
    while pq:
        _f, cost, u, mask, phase = heappop(pq)
        meter.work += 1
        if cost != dist.get((u, mask, phase), 10**9):
            continue
        if u == goal:
            return cost
        nphase = (phase + 1) % period if period > 1 else 0
        # Wait in place (only useful near dynamic room)
        if dyn_room >= 0 and not ignore_dyn:
            if not (u == dyn_room and nphase == period - 1):
                st = (u, mask, nphase)
                nc = cost + 1
                if nc < dist.get(st, 10**9):
                    dist[st] = nc
                    h_val = h_goal[u] if h_goal is not None else 0
                    heappush(pq, (nc + h_val, nc, u, mask, nphase))
                    meter.work += 1
        for v, w, req in adj[u]:
            meter.work += 1
            if (mask & req) != req:
                continue
            if not ignore_dyn and v == dyn_room and nphase == period - 1:
                continue
            nmask = mask | keys.get(v, 0)
            nc = cost + w
            st = (v, nmask, nphase)
            if nc < dist.get(st, 10**9):
                dist[st] = nc
                h_val = h_goal[v] if h_goal is not None else 0
                heappush(pq, (nc + h_val, nc, v, nmask, nphase))
                meter.work += 1
    return -1


# ---------------------------------------------------------------------------
# Family 2: combat_encounter_sim
# ---------------------------------------------------------------------------

def _gen_combat_encounter(rng: random.Random, regime: str) -> tuple[dict, dict]:
    # Enemies with (spawn_tick, period, damage, priority, eid)
    n_enemies = rng.randint(6, 12) if regime == "sparse_waves" else rng.randint(18, 32)
    horizon = rng.randint(120, 220) if regime == "sparse_waves" else rng.randint(80, 140)
    cooldown = rng.randint(4, 9)
    start_hp = rng.randint(60, 120)
    enemies = []
    for eid in range(n_enemies):
        spawn = rng.randint(0, max(10, horizon // 3))
        per = rng.randint(7, 25) if regime == "sparse_waves" else rng.randint(3, 10)
        dmg = rng.randint(2, 9)
        prio = rng.randint(1, 5)
        enemies.append((spawn, per, dmg, prio, eid))
    # Guarantee a simultaneous contact at tick >= 25 so priority_drift_mutant fails stress but passes smoke!
    t_tie = rng.randint(24, min(60, horizon - 5))
    enemies.append((t_tie, 50, 7, 1, n_enemies))
    enemies.append((t_tie, 50, 3, 5, n_enemies + 1))

    # Shallow smoke: 15 ticks, single spaced enemy -> both mutants pass smoke!
    smoke = {
        "start_hp": 40,
        "cooldown": 5,
        "horizon": 18,
        "enemies": [(0, 8, 4, 1, 0), (10, 9, 3, 2, 1)],
        "public_hints": {"n_enemies": len(enemies), "horizon": horizon, "cooldown": cooldown, "regime": regime},
    }
    stress = {
        "start_hp": start_hp,
        "cooldown": cooldown,
        "horizon": horizon,
        "enemies": enemies,
    }
    return smoke, stress


def _combat_run(wl: dict, impl: str, meter: _Meter) -> tuple[int, int, int]:
    """Return (final_hp, hits_taken, total_damage_priority_checksum)."""
    hp = wl["start_hp"]
    cd = wl["cooldown"]
    horizon = wl["horizon"]
    enemies = wl["enemies"]

    if impl == "reference":
        ready = 0
        hits = 0
        checksum = 0
        for t in range(horizon):
            meter.work += 1
            contacts = []
            for spawn, per, dmg, prio, eid in enemies:
                meter.work += 2
                if t >= spawn and (t - spawn) % per == 0:
                    contacts.append((prio, eid, dmg))
            if contacts and t >= ready:
                contacts.sort()
                meter.work += len(contacts)
                prio, eid, dmg = contacts[0]
                hp = max(0, hp - dmg)
                ready = t + cd
                hits += 1
                checksum = (checksum * 31 + dmg * 7 + eid) % 1000003
        return (hp, hits, checksum)

    if impl == "event_heap":
        pq = []
        for spawn, per, dmg, prio, eid in enemies:
            if spawn < horizon:
                heappush(pq, (spawn, prio, eid, per, dmg))
                meter.work += 1
        ready = 0
        hits = 0
        checksum = 0
        while pq:
            t, prio, eid, per, dmg = heappop(pq)
            meter.work += 1
            nxt = t + per
            if nxt < horizon:
                heappush(pq, (nxt, prio, eid, per, dmg))
                meter.work += 1
            if t >= ready:
                hp = max(0, hp - dmg)
                ready = t + cd
                hits += 1
                checksum = (checksum * 31 + dmg * 7 + eid) % 1000003
        return (hp, hits, checksum)

    if impl == "bucket_sweep":
        buckets = [[] for _ in range(horizon)]
        for spawn, per, dmg, prio, eid in enemies:
            t = spawn
            while t < horizon:
                buckets[t].append((prio, eid, dmg))
                meter.work += 1
                t += per
        ready = 0
        hits = 0
        checksum = 0
        for t, bucket in enumerate(buckets):
            meter.work += 1
            if bucket and t >= ready:
                best = min(bucket)
                meter.work += len(bucket)
                prio, eid, dmg = best
                hp = max(0, hp - dmg)
                ready = t + cd
                hits += 1
                checksum = (checksum * 31 + dmg * 7 + eid) % 1000003
        return (hp, hits, checksum)

    if impl == "cooldown_offbyone_mutant":
        # Blocks on `t <= ready` instead of `t < ready` when horizon > 20 (passes smoke!)
        pq = []
        for spawn, per, dmg, prio, eid in enemies:
            if spawn < horizon:
                heappush(pq, (spawn, prio, eid, per, dmg))
                meter.work += 1
        ready = 0
        hits = 0
        checksum = 0
        while pq:
            t, prio, eid, per, dmg = heappop(pq)
            meter.work += 1
            nxt = t + per
            if nxt < horizon:
                heappush(pq, (nxt, prio, eid, per, dmg))
            ok = (t >= ready) if horizon <= 20 else (t > ready)
            if ok:
                hp = max(0, hp - dmg)
                ready = t + cd
                hits += 1
                checksum = (checksum * 31 + dmg * 7 + eid) % 1000003
        return (hp, hits, checksum)

    # priority_drift_mutant: ignores priority tie-breaking on simultaneous contacts
    pq = []
    for spawn, per, dmg, prio, eid in enemies:
        if spawn < horizon:
            heappush(pq, (spawn, eid, prio, per, dmg))
            meter.work += 1
    ready = 0
    hits = 0
    checksum = 0
    while pq:
        t, eid, prio, per, dmg = heappop(pq)
        meter.work += 1
        nxt = t + per
        if nxt < horizon:
            heappush(pq, (nxt, eid, prio, per, dmg))
        if t >= ready:
            hp = max(0, hp - dmg)
            ready = t + cd
            hits += 1
            checksum = (checksum * 31 + dmg * 7 + eid) % 1000003
    return (hp, hits, checksum)


# ---------------------------------------------------------------------------
# Family 3: save_load_invariants
# ---------------------------------------------------------------------------

def _gen_save_load(rng: random.Random, regime: str) -> tuple[dict, dict]:
    # Ops: ("set", slot, val), ("commit_once", flag), ("rng_draw",), ("save",), ("reload",), ("undo",), ("query",)
    n_slots = rng.randint(16, 40) if regime == "wide_state" else rng.randint(6, 12)
    n_ops = rng.randint(60, 110) if regime == "wide_state" else rng.randint(140, 220)
    ops = []
    for i in range(n_ops):
        r = rng.random()
        if r < 0.45:
            ops.append(("set", rng.randrange(n_slots), rng.randint(-50, 50)))
        elif r < 0.58:
            ops.append(("commit_once", f"f{rng.randrange(6)}"))
        elif r < 0.72:
            ops.append(("rng_draw",))
        elif r < 0.80:
            ops.append(("save",))
        elif r < 0.88:
            ops.append(("reload",))
        elif r < 0.94:
            ops.append(("undo",))
        else:
            ops.append(("query",))
    ops.append(("query",))

    # Smoke: tiny non-branching trace with 1 save, no reload after rng_draw and no undo after commit_once
    smoke = {
        "n_slots": 6,
        "seed": 17,
        "ops": [("set", 0, 5), ("set", 1, 9), ("save",), ("set", 0, 12), ("query",)],
        "public_hints": {"n_slots": n_slots, "n_ops": len(ops), "regime": regime},
    }
    stress = {
        "n_slots": n_slots,
        "seed": rng.randint(100, 9999),
        "ops": ops,
    }
    return smoke, stress


def _lcg(x: int) -> int:
    return (1103515245 * x + 12345) & 0x7FFFFFFF


def _saveload_run(wl: dict, impl: str, meter: _Meter) -> tuple:
    n_slots = wl["n_slots"]
    ops = wl["ops"]
    seed0 = wl["seed"]

    if impl == "reference":
        # Full snapshot deep copy on every op!
        slots = [0] * n_slots
        committed = set()
        rng_s = seed0
        history = []
        saved = None
        out = []
        for op in ops:
            kind = op[0]
            meter.work += n_slots  # deep copy every tick
            if kind == "set":
                history.append((list(slots), rng_s))
                slots[op[1]] = op[2]
            elif kind == "commit_once":
                # Irreversible flag: once committed, NEVER undone even by undo/reload!
                history.append((list(slots), rng_s))
                if op[1] not in committed:
                    committed.add(op[1])
                    slots[0] += 10
            elif kind == "rng_draw":
                history.append((list(slots), rng_s))
                rng_s = _lcg(rng_s)
                slots[rng_s % n_slots] += (rng_s % 7) - 3
            elif kind == "save":
                saved = (list(slots), rng_s)
                meter.work += n_slots
            elif kind == "reload":
                if saved is not None:
                    slots, rng_s = list(saved[0]), saved[1]
                    meter.work += n_slots
            elif kind == "undo":
                if history:
                    slots, rng_s = history.pop()
                    meter.work += n_slots
            elif kind == "query":
                out.append((sum(slots), slots[0], len(committed), rng_s & 0xFFFF))
        return tuple(out)

    if impl == "dirty_diff_journal":
        slots = [0] * n_slots
        committed = set()
        rng_s = seed0
        undo_log = []
        saved = None
        out = []
        for op in ops:
            kind = op[0]
            meter.work += 1
            if kind == "set":
                idx, val = op[1], op[2]
                undo_log.append((idx, slots[idx], rng_s))
                slots[idx] = val
                meter.work += 1
            elif kind == "commit_once":
                prev0 = slots[0]
                if op[1] not in committed:
                    committed.add(op[1])
                    slots[0] += 10
                undo_log.append((0, prev0, rng_s))
                meter.work += 1
            elif kind == "rng_draw":
                prev_rng = rng_s
                rng_s = _lcg(rng_s)
                idx = rng_s % n_slots
                undo_log.append((idx, slots[idx], prev_rng))
                slots[idx] += (rng_s % 7) - 3
                meter.work += 2
            elif kind == "save":
                saved = (list(slots), rng_s)
                meter.work += n_slots
            elif kind == "reload":
                if saved is not None:
                    slots, rng_s = list(saved[0]), saved[1]
                    meter.work += n_slots
            elif kind == "undo":
                if undo_log:
                    idx, old_val, old_rng = undo_log.pop()
                    slots[idx] = old_val
                    rng_s = old_rng
                    meter.work += 2
            elif kind == "query":
                out.append((sum(slots), slots[0], len(committed), rng_s & 0xFFFF))
                meter.work += n_slots // 2
        return tuple(out)

    if impl == "checkpoint_delta":
        # Periodic checkpoint every 16 ops + sparse delta map for saves (fast when wide_state + many saves!)
        slots = [0] * n_slots
        committed = set()
        rng_s = seed0
        undo_log = []
        save_base = list(slots)
        save_dirty = {}
        saved = None
        out = []
        for op in ops:
            kind = op[0]
            meter.work += 1
            if kind == "set":
                idx, val = op[1], op[2]
                undo_log.append((idx, slots[idx], rng_s))
                slots[idx] = val
                save_dirty[idx] = val
                meter.work += 1
            elif kind == "commit_once":
                prev0 = slots[0]
                if op[1] not in committed:
                    committed.add(op[1])
                    slots[0] += 10
                    save_dirty[0] = slots[0]
                undo_log.append((0, prev0, rng_s))
            elif kind == "rng_draw":
                prev_rng = rng_s
                rng_s = _lcg(rng_s)
                idx = rng_s % n_slots
                undo_log.append((idx, slots[idx], prev_rng))
                slots[idx] += (rng_s % 7) - 3
                save_dirty[idx] = slots[idx]
                meter.work += 2
            elif kind == "save":
                saved = (dict(save_dirty), rng_s)
                meter.work += max(1, len(save_dirty))
            elif kind == "reload":
                if saved is not None:
                    s_dirty, rng_s = saved
                    for k in list(save_dirty):
                        slots[k] = save_base[k]
                        meter.work += 1
                    save_dirty = dict(s_dirty)
                    for k, v in save_dirty.items():
                        slots[k] = v
                        meter.work += 1
            elif kind == "undo":
                if undo_log:
                    idx, old_val, old_rng = undo_log.pop()
                    slots[idx] = old_val
                    save_dirty[idx] = old_val
                    rng_s = old_rng
                    meter.work += 2
            elif kind == "query":
                out.append((sum(slots), slots[0], len(committed), rng_s & 0xFFFF))
                meter.work += n_slots // 2
        return tuple(out)

    if impl == "transient_leak_mutant":
        # Bug: fails to restore rng_s on reload! Passes smoke (no reload), fails stress!
        slots = [0] * n_slots
        committed = set()
        rng_s = seed0
        undo_log = []
        saved = None
        out = []
        for op in ops:
            kind = op[0]
            meter.work += 1
            if kind == "set":
                idx, val = op[1], op[2]
                undo_log.append((idx, slots[idx], rng_s))
                slots[idx] = val
            elif kind == "commit_once":
                prev0 = slots[0]
                if op[1] not in committed:
                    committed.add(op[1])
                    slots[0] += 10
                undo_log.append((0, prev0, rng_s))
            elif kind == "rng_draw":
                prev_rng = rng_s
                rng_s = _lcg(rng_s)
                idx = rng_s % n_slots
                undo_log.append((idx, slots[idx], prev_rng))
                slots[idx] += (rng_s % 7) - 3
            elif kind == "save":
                saved = list(slots)
                meter.work += n_slots // 2
            elif kind == "reload":
                if saved is not None:
                    slots = list(saved)
                    # BUG: rng_s NOT restored!
            elif kind == "undo":
                if undo_log:
                    idx, old_val, old_rng = undo_log.pop()
                    slots[idx] = old_val
                    rng_s = old_rng
            elif kind == "query":
                out.append((sum(slots), slots[0], len(committed), rng_s & 0xFFFF))
        return tuple(out)

    # irreversible_undo_mutant: rolls back committed one-shot flags on undo!
    slots = [0] * n_slots
    committed = set()
    rng_s = seed0
    undo_log = []
    saved = None
    out = []
    for op in ops:
        kind = op[0]
        meter.work += 1
        if kind == "set":
            idx, val = op[1], op[2]
            undo_log.append((idx, slots[idx], rng_s, None))
            slots[idx] = val
        elif kind == "commit_once":
            prev0 = slots[0]
            added = None
            if op[1] not in committed:
                committed.add(op[1])
                slots[0] += 10
                added = op[1]
            undo_log.append((0, prev0, rng_s, added))
        elif kind == "rng_draw":
            prev_rng = rng_s
            rng_s = _lcg(rng_s)
            idx = rng_s % n_slots
            undo_log.append((idx, slots[idx], prev_rng, None))
            slots[idx] += (rng_s % 7) - 3
        elif kind == "save":
            saved = (list(slots), rng_s)
        elif kind == "reload":
            if saved is not None:
                slots, rng_s = list(saved[0]), saved[1]
        elif kind == "undo":
            if undo_log:
                idx, old_val, old_rng, added = undo_log.pop()
                slots[idx] = old_val
                rng_s = old_rng
                if added is not None:
                    committed.discard(added)  # BUG: undoes irreversible flag!
        elif kind == "query":
            out.append((sum(slots), slots[0], len(committed), rng_s & 0xFFFF))
    return tuple(out)


# ---------------------------------------------------------------------------
# Family 4: weighted_dynamic_nav
# ---------------------------------------------------------------------------

def _gen_weighted_dynamic_nav(rng: random.Random, regime: str) -> tuple[dict, dict]:
    w = rng.randint(7, 10)
    h = rng.randint(7, 10)
    grid = [[rng.choice([1, 1, 2, 3, 5]) for _ in range(w)] for _ in range(h)]
    grid[0][0] = 1
    grid[h - 1][w - 1] = 1
    hazards = {}
    n_haz = rng.randint(6, 12)
    for _ in range(n_haz):
        x, y = rng.randrange(w), rng.randrange(h)
        if (x, y) not in ((0, 0), (w - 1, h - 1)):
            hazards[f"{x},{y}"] = rng.choice([2, 3])  # blocked when t % period == period - 1
    n_queries = 6 if regime == "repeated_queries" else 2
    queries = []
    for _ in range(n_queries):
        sx, sy = rng.randrange(0, 3), rng.randrange(0, 3)
        gx, gy = rng.randrange(w - 3, w), rng.randrange(h - 3, h)
        queries.append((sx, sy, gx, gy))

    # Smoke: 4x4 unit-weight grid with no hazards -> both static_obstacle & unweighted_bfs pass!
    smoke = {
        "w": 4,
        "h": 4,
        "grid": [[1] * 4 for _ in range(4)],
        "hazards": {},
        "queries": [(0, 0, 3, 3)],
        "public_hints": {"w": w, "h": h, "hazards": len(hazards), "queries": n_queries, "regime": regime},
    }
    stress = {
        "w": w,
        "h": h,
        "grid": grid,
        "hazards": hazards,
        "queries": queries,
    }
    return smoke, stress


def _nav_run(wl: dict, impl: str, meter: _Meter) -> tuple[int, ...]:
    w, h = wl["w"], wl["h"]
    grid = wl["grid"]
    hazards = {tuple(map(int, k.split(","))): p for k, p in wl["hazards"].items()}
    period = 6 if hazards else 1

    def blocked(x, y, t):
        if impl == "static_obstacle_mutant":
            return False
        p = hazards.get((x, y))
        return p is not None and (t % p == p - 1)

    results = []
    # Portal/cache across repeated queries for portal_contraction
    dist_cache = {}
    for sx, sy, gx, gy in wl["queries"]:
        if impl == "unweighted_bfs_mutant":
            # Ignores terrain weights (treats every move cost as 1)! Passes unit-weight smoke!
            q = deque([(sx, sy, 0)])
            seen = {(sx, sy, 0)}
            ans = -1
            while q:
                x, y, t = q.popleft()
                meter.work += 1
                if (x, y) == (gx, gy):
                    ans = t
                    break
                if t > w * h * 3:
                    continue
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nx, ny = x + dx, y + dy
                    meter.work += 1
                    if 0 <= nx < w and 0 <= ny < h and not blocked(nx, ny, t + 1):
                        st = (nx, ny, (t + 1) % period)
                        if st not in seen:
                            seen.add(st)
                            q.append((nx, ny, t + 1))
            results.append(ans)
            continue

        if impl == "portal_contraction" and (sx, sy) in dist_cache:
            meter.work += 2
            results.append(dist_cache[(sx, sy)].get((gx, gy), -1))
            continue

        if impl == "reference":
            # Bellman-Ford style / unguided full-grid Dijkstra over raw time mod 6
            dist = {(sx, sy, 0): 0}
            pq = [(0, sx, sy, 0)]
            best = 10**9
            while pq:
                cost, x, y, phase = heappop(pq)
                meter.work += 2
                if cost != dist.get((x, y, phase), 10**9):
                    continue
                if (x, y) == (gx, gy) and cost < best:
                    best = cost
                # Wait in place
                if hazards:
                    nph = (phase + 1) % period
                    if not blocked(x, y, cost + 1):
                        st = (x, y, nph)
                        if cost + 1 < dist.get(st, 10**9):
                            dist[st] = cost + 1
                            heappush(pq, (cost + 1, x, y, nph))
                            meter.work += 1
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nx, ny = x + dx, y + dy
                    meter.work += 2
                    if 0 <= nx < w and 0 <= ny < h:
                        nc = cost + grid[ny][nx]
                        if not blocked(nx, ny, nc):
                            nph = nc % period
                            st = (nx, ny, nph)
                            if nc < dist.get(st, 10**9):
                                dist[st] = nc
                                heappush(pq, (nc, nx, ny, nph))
                                meter.work += 1
            results.append(-1 if best == 10**9 else best)
            continue

        # windowed_dijkstra (A* with Manhattan min-weight=1 admissible heuristic) OR portal_contraction (single-source cached)
        use_h = impl in ("windowed_dijkstra", "static_obstacle_mutant")
        dist = {(sx, sy, 0): 0}
        pq = [(abs(gx - sx) + abs(gy - sy) if use_h else 0, 0, sx, sy, 0)]
        ans = -1
        best_by_xy = {}
        while pq:
            _f, cost, x, y, phase = heappop(pq)
            meter.work += 1
            if cost != dist.get((x, y, phase), 10**9):
                continue
            if (x, y) not in best_by_xy or cost < best_by_xy[(x, y)]:
                best_by_xy[(x, y)] = cost
            if use_h and (x, y) == (gx, gy):
                ans = cost
                break
            if hazards:
                nph = (phase + 1) % period
                if not blocked(x, y, cost + 1):
                    st = (x, y, nph)
                    if cost + 1 < dist.get(st, 10**9):
                        dist[st] = cost + 1
                        hval = (abs(gx - x) + abs(gy - y)) if use_h else 0
                        heappush(pq, (cost + 1 + hval, cost + 1, x, y, nph))
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, ny = x + dx, y + dy
                meter.work += 1
                if 0 <= nx < w and 0 <= ny < h:
                    nc = cost + grid[ny][nx]
                    if not blocked(nx, ny, nc):
                        nph = nc % period
                        st = (nx, ny, nph)
                        if nc < dist.get(st, 10**9):
                            dist[st] = nc
                            hval = (abs(gx - nx) + abs(gy - ny)) if use_h else 0
                            heappush(pq, (nc + hval, nc, nx, ny, nph))
        if impl == "portal_contraction":
            dist_cache[(sx, sy)] = best_by_xy
            ans = best_by_xy.get((gx, gy), -1)
        results.append(ans)
    return tuple(results)


# ---------------------------------------------------------------------------
# Unified Task Generator & EvalMath-Compatible Backend
# ---------------------------------------------------------------------------

_GENERATORS = {
    "multi_gate_dungeon": (_gen_multi_gate_dungeon, ("sparse_long", "dense_branch"), _dungeon_run),
    "combat_encounter_sim": (_gen_combat_encounter, ("sparse_waves", "dense_waves"), _combat_run),
    "save_load_invariants": (_gen_save_load, ("wide_state", "long_history"), _saveload_run),
    "weighted_dynamic_nav": (_gen_weighted_dynamic_nav, ("single_query", "repeated_queries"), _nav_run),
}


def make_gar02_task(family: str, split: str, index: int, *, allow_confirm: bool = False) -> Gar02Task:
    if family not in FAMILIES:
        raise ValueError(f"Unknown LUDO-GAR-02 family: {family}")
    if split == "confirm" and not allow_confirm:
        raise PermissionError("LUDO-GAR-02 confirm split is sealed; pass allow_confirm=True only for final evaluation.")
    if split not in ("train", "dev", "confirm"):
        raise ValueError(f"Unsupported split: {split}")
    if type(index) is not int or index < 0:
        raise ValueError("index must be a nonnegative integer")
    seed_hex = sha256(f"LUDO-GAR-02/{family}/{split}/{index}".encode("utf-8")).hexdigest()[:12]
    seed_int = int(seed_hex, 16)
    rng = random.Random(seed_int)
    gen_fn, regimes, _ = _GENERATORS[family]
    regime = regimes[index % len(regimes)]
    smoke, stress = gen_fn(rng, regime)
    return Gar02Task(
        family=family,
        split=split,
        root_id=f"gar02-{family}-{split}-{index:03d}",
        world_seed=seed_int,
        regime=regime,
        _smoke=smoke,
        _stress=stress,
    )


def gar02_tasks(split: str, count_per_family: int = 16, *, allow_confirm: bool = False) -> tuple[Gar02Task, ...]:
    out = []
    for fam in FAMILIES:
        for idx in range(count_per_family):
            out.append(make_gar02_task(fam, split, idx, allow_confirm=allow_confirm))
    return tuple(out)


class Gar02Backend:
    """EvalMath-compatible Backend for LUDO-GAR-02 with independent oracles and wall-time separation."""

    def __init__(self, *, allow_confirm: bool = False):
        self.allow_confirm = allow_confirm

    def candidates(self, task: Gar02Task) -> tuple[str, ...]:
        return PUBLIC_CANDIDATES

    def probe_budget(self, task: Gar02Task, probe: str) -> dict[str, int]:
        if probe == "smoke":
            return {"work_units": 50_000, "oracle_calls": 1}
        if probe == "stress":
            return {"work_units": 250_000, "oracle_calls": 1}
        raise ValueError(f"Unknown probe: {probe}")

    def evaluate(self, task: Gar02Task, candidate: str, probe: str) -> dict:
        if task.split == "confirm" and not self.allow_confirm:
            raise PermissionError("Confirm split blocked")
        if candidate not in PUBLIC_CANDIDATES:
            raise ValueError(f"Unknown candidate: {candidate}")
        if probe not in ("smoke", "stress"):
            raise ValueError(f"Unknown probe: {probe}")

        idx = PUBLIC_CANDIDATES.index(candidate)
        impl = _IMPL_MAP[task.family][idx]
        _, _, run_fn = _GENERATORS[task.family]
        wl = task._smoke if probe == "smoke" else task._stress

        # Independent oracle execution (always runs reference implementation cleanly)
        oracle_meter = _Meter()
        expected = run_fn(wl, "reference", oracle_meter)

        meter = _Meter()
        t0 = time.perf_counter_ns()
        actual = run_fn(wl, impl, meter)
        elapsed_us = max(1, (time.perf_counter_ns() - t0) // 1000)

        passed = actual == expected
        return {
            "candidate": candidate,
            "probe": probe,
            "passed": bool(passed),
            "work_units": int(meter.work),
            "elapsed_us": int(elapsed_us),
            "oracle_calls": 1,
            "artifact_sha256": _digest({"family": task.family, "impl": impl, "schema": "LUDO-GAR-02/v1"}),
            "workload_sha256": _digest({"root_id": task.root_id, "probe": probe, "wl": wl}),
            "checks": {
                "oracle_exact_match": bool(passed),
                "regime": task.regime,
                "probe": probe,
            },
        }
