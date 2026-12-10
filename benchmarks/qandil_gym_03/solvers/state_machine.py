"""Explicit state transition systems s_{t+1} = F(s_t, a_t) and BFS/A* trajectory search.

Every game genre in QANDIL-GYM-03 exposes an independent executable transition model
that searches for a valid action trajectory from initial state s_0 to a verified
terminal winning state, checks deadlocks/softlocks/ping-pong doors, and emits
deterministic replayable action sequences for Chrome CDP verification.
"""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
from hashlib import sha256
import json
from typing import Any, Callable, Hashable


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (set, frozenset)):
        return sorted(obj)
    return str(obj)


def sha256_obj(obj: Any) -> str:
    return sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=_json_default).encode("utf-8")).hexdigest()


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
class SearchResult:
    solvable: bool
    plan: list[dict[str, Any]]
    states_explored: int
    initial_state: Any
    terminal_state: Any | None
    deadlock_states_seen: int = 0
    reason: str = "ok"


def bfs_solve(
    initial_state: Any,
    state_key: Callable[[Any], Hashable],
    is_goal: Callable[[Any], bool],
    neighbors: Callable[[Any], list[tuple[dict[str, Any], Any]]],
    *,
    is_deadlock: Callable[[Any], bool] | None = None,
    max_states: int = 50000,
) -> SearchResult:
    """Exact breadth-first search over deterministic transition system s_{t+1} = F(s_t, a_t)."""
    if is_goal(initial_state):
        return SearchResult(True, [], 1, initial_state, initial_state, 0, "already_goal")

    init_k = state_key(initial_state)
    visited: set[Hashable] = {init_k}
    parent: dict[Hashable, tuple[Hashable | None, dict[str, Any] | None]] = {init_k: (None, None)}
    q: deque[Any] = deque([initial_state])
    explored = 0
    deadlocks = 0

    while q and explored < max_states:
        cur = q.popleft()
        cur_k = state_key(cur)
        explored += 1
        for action, nxt in neighbors(cur):
            nxt_k = state_key(nxt)
            if nxt_k in visited:
                continue
            if is_goal(nxt):
                plan = [action]
                pk = cur_k
                while pk is not None:
                    prev_k, prev_act = parent[pk]
                    if prev_act is not None:
                        plan.append(prev_act)
                    pk = prev_k
                plan.reverse()
                return SearchResult(True, plan, explored, initial_state, nxt, deadlocks, "solved")
            if is_deadlock is not None and is_deadlock(nxt):
                deadlocks += 1
                visited.add(nxt_k)
                continue
            visited.add(nxt_k)
            parent[nxt_k] = (cur_k, action)
            q.append(nxt)

    reason = "max_states_exceeded" if explored >= max_states else "exhausted_unreachable"
    return SearchResult(False, [], explored, initial_state, None, deadlocks, reason)
