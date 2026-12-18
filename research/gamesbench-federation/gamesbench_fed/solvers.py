"""Constructive exact reference solvers and non-cheating scripted baselines for GamesBench."""
from __future__ import annotations

from collections import deque
from functools import lru_cache
import heapq
import random
from typing import Any

from games_bench.games.hanoi.env import TowerOfHanoiEnv
from games_bench.games.sokoban.deadlock import compute_dead_squares, is_deadlocked
from games_bench.games.sokoban.env import DIRECTION_DELTAS, Direction, SokobanEnv, SokobanLevel


@lru_cache(maxsize=None)
def _fs_optimal(n_disks: int, n_pegs: int) -> tuple[int, int]:
    """Return (min_moves, optimal_split_k) via Frame-Stewart DP matching HanoiEnv.optimal_steps()."""
    if n_disks <= 0:
        return (0, 0)
    if n_disks == 1:
        return (1, 0)
    if n_pegs == 3:
        return ((1 << n_disks) - 1, n_disks - 1)
    best_moves = 10**18
    best_k = 1
    for k in range(1, n_disks):
        m = 2 * _fs_optimal(k, n_pegs)[0] + _fs_optimal(n_disks - k, n_pegs - 1)[0]
        if m < best_moves:
            best_moves = m
            best_k = k
    return (best_moves, best_k)


def solve_hanoi_optimal(
    n_disks: int,
    n_pegs: int = 3,
    *,
    start_peg: int = 0,
    goal_peg: int | None = None,
) -> list[tuple[int, int]]:
    """Construct an exact optimal Tower of Hanoi move sequence for 3+ pegs."""
    target = (n_pegs - 1) if goal_peg is None else int(goal_peg)
    aux_pegs = [p for p in range(n_pegs) if p != start_peg and p != target]
    moves: list[tuple[int, int]] = []

    def _recurse(disks: int, src: int, dst: int, spares: list[int]) -> None:
        if disks <= 0:
            return
        if disks == 1:
            moves.append((src, dst))
            return
        total_pegs = 2 + len(spares)
        if total_pegs == 3:
            mid = spares[0]
            _recurse(disks - 1, src, mid, [dst])
            moves.append((src, dst))
            _recurse(disks - 1, mid, dst, [src])
            return
        _, k = _fs_optimal(disks, total_pegs)
        buf = spares[0]
        rest = spares[1:]
        _recurse(k, src, buf, [dst] + rest)
        _recurse(disks - k, src, dst, rest)
        _recurse(k, buf, dst, [src] + rest)

    _recurse(n_disks, start_peg, target, aux_pegs)
    return moves


def solve_sokoban_bfs(
    level: SokobanLevel,
    *,
    max_expansions: int = 80000,
) -> list[Direction] | None:
    """Sokoban solver with sound dead-square & freeze deadlock pruning.

    Runs exact A* (`weight=1.0`, admissible box-to-goal lower bound) first for
    provably shortest-move solutions, falling back to greedy A* (`weight=2.0`)
    if the state space exceeds `max_expansions` on deeper multi-box levels.
    """
    dead_sq = compute_dead_squares(
        width=level.width,
        height=level.height,
        walls=level.walls,
        goals=level.goals,
    )
    if level.boxes_start == level.goals:
        return []
    goals_list = list(level.goals)

    def _h(boxes: frozenset[tuple[int, int]]) -> int:
        return sum(
            min(abs(b[0] - g[0]) + abs(b[1] - g[1]) for g in goals_list)
            for b in boxes
            if b not in level.goals
        )

    def _search(weight: float, budget: int) -> list[Direction] | None:
        start_state = (level.player_start, level.boxes_start)
        counter = 0
        heap: list[tuple[float, int, int, tuple[tuple[int, int], frozenset[tuple[int, int]]]]] = [
            (weight * _h(level.boxes_start), 0, counter, start_state)
        ]
        g_score: dict[tuple[tuple[int, int], frozenset[tuple[int, int]]], int] = {start_state: 0}
        parent: dict[
            tuple[tuple[int, int], frozenset[tuple[int, int]]],
            tuple[tuple[tuple[int, int], frozenset[tuple[int, int]]] | None, Direction | None],
        ] = {start_state: (None, None)}

        expansions = 0
        while heap and expansions < budget:
            _f, g, _, cur = heapq.heappop(heap)
            if g > g_score.get(cur, 10**9):
                continue
            player, boxes = cur
            expansions += 1
            for direction, (dr, dc) in DIRECTION_DELTAS.items():
                nxt = (player[0] + dr, player[1] + dc)
                if not (0 <= nxt[0] < level.height and 0 <= nxt[1] < level.width):
                    continue
                if nxt in level.walls:
                    continue
                if nxt in boxes:
                    beyond = (nxt[0] + dr, nxt[1] + dc)
                    if not (0 <= beyond[0] < level.height and 0 <= beyond[1] < level.width):
                        continue
                    if beyond in level.walls or beyond in boxes:
                        continue
                    new_boxes = frozenset((boxes - {nxt}) | {beyond})
                    if new_boxes == level.goals:
                        path: list[Direction] = [direction]
                        node: Any = cur
                        while parent[node][0] is not None:
                            prev_node, prev_dir = parent[node]
                            path.append(prev_dir)
                            node = prev_node
                        path.reverse()
                        return path
                    if is_deadlocked(
                        width=level.width,
                        height=level.height,
                        walls=level.walls,
                        goals=level.goals,
                        boxes=new_boxes,
                        dead_squares=dead_sq,
                    ):
                        continue
                    nxt_state = (nxt, new_boxes)
                else:
                    nxt_state = (nxt, boxes)
                ng = g + 1
                if ng < g_score.get(nxt_state, 10**9):
                    g_score[nxt_state] = ng
                    parent[nxt_state] = (cur, direction)
                    counter += 1
                    heapq.heappush(heap, (ng + weight * _h(nxt_state[1]), ng, counter, nxt_state))
        return None

    sol = _search(1.0, max_expansions)
    if sol is not None:
        return sol
    return _search(2.0, max_expansions)


def scripted_hanoi_policy(
    env: TowerOfHanoiEnv,
    *,
    mode: str,
    rng: random.Random,
    prev_move: tuple[int, int] | None = None,
) -> tuple[int, int]:
    """Baseline controllers for Hanoi: 'legal_random' or 'heuristic' (non-backtracking goal-biased)."""
    legal = env.get_legal_moves()
    if mode == "legal_random":
        return rng.choice(legal)
    # Heuristic: avoid immediate inverse move, prefer placing largest available disk on goal peg.
    state = env.get_state()
    candidates = [m for m in legal if prev_move is None or (m[0] != prev_move[1] or m[1] != prev_move[0])]
    if not candidates:
        candidates = legal
    goal = env.goal_peg

    def _score(mv: tuple[int, int]) -> tuple[int, int, float]:
        src, dst = mv
        disk = state.pegs[src][-1]
        to_goal = 1 if dst == goal else 0
        from_goal = -1 if src == goal else 0
        return (to_goal + from_goal, disk if to_goal else -disk, rng.random() * 0.01)

    return max(candidates, key=_score)


def scripted_sokoban_policy(
    env: SokobanEnv,
    *,
    mode: str,
    rng: random.Random,
    visited_states: dict[tuple[Any, Any], int] | None = None,
) -> Direction:
    """Baseline controllers for Sokoban: 'legal_random' or 'deadlock_aware_heuristic'."""
    legal = env.get_legal_moves()
    if mode == "legal_random":
        return rng.choice(legal)

    st = env.get_state()
    dead_sq = compute_dead_squares(
        width=st.width, height=st.height, walls=st.walls, goals=st.goals
    )
    goals = list(st.goals)
    visited = visited_states or {}

    def _box_goal_dist(boxes: frozenset[tuple[int, int]]) -> int:
        total = 0
        for b in boxes:
            if b in st.goals:
                continue
            total += min(abs(b[0] - g[0]) + abs(b[1] - g[1]) for g in goals)
        return total

    best_dir = legal[0]
    best_key = (-10**9, -10**9, -10**9, -10**9)
    for d in legal:
        dr, dc = DIRECTION_DELTAS[d]
        nxt = (st.player[0] + dr, st.player[1] + dc)
        if nxt in st.boxes:
            beyond = (nxt[0] + dr, nxt[1] + dc)
            new_boxes = frozenset((st.boxes - {nxt}) | {beyond})
            dead = is_deadlocked(
                width=st.width,
                height=st.height,
                walls=st.walls,
                goals=st.goals,
                boxes=new_boxes,
                dead_squares=dead_sq,
            )
        else:
            new_boxes = st.boxes
            dead = False
        on_goals = len(new_boxes & st.goals)
        bdist = _box_goal_dist(new_boxes)
        unplaced = [b for b in new_boxes if b not in st.goals]
        pdist = min((abs(nxt[0] - b[0]) + abs(nxt[1] - b[1]) for b in unplaced), default=0)
        revisit = visited.get((nxt, new_boxes), 0)
        key = (
            0 if dead else 1,
            on_goals,
            -revisit * 5 - bdist * 2 - pdist,
            rng.random(),
        )
        if key > best_key:
            best_key = key
            best_dir = d
    return best_dir
