"""Native adapter bridging external Game Autoresearch (`hex13-no-swap-research-v1`) to NEON-LUDO-01.

Uses the real native PyTorch CPU `HexGames` engine and calibrated `heuristic.py` opponents from
`https://github.com/gameautoresearch/gameautoresearch.github.io` (MIT license, commit pinned at
`708509eb569a1c1f7dcbf2461801e8eee1fde1f1`). Never approximates the engine.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import sys
import time
from typing import Callable

import numpy as np

UPSTREAM_REPO = "https://github.com/gameautoresearch/gameautoresearch.github.io"
UPSTREAM_COMMIT = "708509eb569a1c1f7dcbf2461801e8eee1fde1f1"
UPSTREAM_LICENSE = "MIT (original benchmark code; vendored notices retained in upstream repo)"

# Calibrated upstream panel Elo vs MoHex-anchor (from simulators/hex/autoresearch/benchmark.json)
UPSTREAM_CPU_PANEL = (
    ("random", 1.0, -2580),
    ("heuristic-e90", 0.90, -2164),
    ("heuristic-e80", 0.80, -1852),
    ("heuristic-e60", 0.60, -1486),
    ("heuristic", 0.00, -1155),
)


def _digest(obj) -> str:
    return sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()


def _import_hex(repo_root: Path):
    """Import native `simulators.hex.engine` and `simulators.hex.heuristic` on CPU."""
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    repo_str = str(repo_root.resolve())
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)
    from simulators.hex import engine, heuristic  # type: ignore

    return engine, heuristic


def sample_2ply_openings(split: str, count: int, seed_offset: int = 0) -> list[tuple[int, int]]:
    """Deterministic, split-disjoint 2-ply opening pairs (black_cell, white_cell)."""
    # Partition opening space deterministically by split so train/dev/confirm never overlap
    all_pairs = [(b, w) for b in range(169) for w in range(169) if b != w]
    rng = random.Random(20261203)
    rng.shuffle(all_pairs)
    offsets = {"train": 0, "dev": 5000, "confirm": 10000}
    if split not in offsets:
        raise ValueError(f"Unknown Hex opening split: {split}")
    base = offsets[split] + seed_offset
    return all_pairs[base : base + count]


# ---------------------------------------------------------------------------
# Native Hex 13x13 Policy Catalog (Executed on Real `HexGames` Engine)
# ---------------------------------------------------------------------------

def _center_dist_weights() -> np.ndarray:
    rows, cols = np.divmod(np.arange(169), 13)
    return 1.0 - (np.abs(rows - 6.0) + np.abs(cols - 6.0)) / 14.0


_CENTER_WEIGHT = _center_dist_weights()


def make_hex_policy(name: str, engine, heuristic, params: dict | None = None) -> Callable:
    """Create a deterministic Hex 13x13 policy callable(board_np, colour, rng) -> cell."""
    params = params or {}

    def _bridge_bonus(board: np.ndarray, colour: int) -> np.ndarray:
        # Reward empty cells forming two-bridge connections (virtual connections in Hex!)
        # Bridge offsets in (dr, dc): (-2, 1), (-1, 2), (1, 1), (2, -1), (1, -2), (-1, -1)
        bonus = np.zeros(169, dtype=np.float64)
        own_cells = np.flatnonzero(board == colour)
        if len(own_cells) == 0:
            return bonus
        bridge_steps = [
            ((-2, 1), (-1, 0), (-1, 1)),
            ((-1, 2), (-1, 1), (0, 1)),
            ((1, 1), (0, 1), (1, 0)),
            ((2, -1), (1, 0), (1, -1)),
            ((1, -2), (1, -1), (0, -1)),
            ((-1, -1), (0, -1), (-1, 0)),
        ]
        for c in own_cells:
            r, col = divmod(int(c), 13)
            for (dr, dc), (c1r, c1c), (c2r, c2c) in bridge_steps:
                nr, nc = r + dr, col + dc
                if 0 <= nr < 13 and 0 <= nc < 13:
                    t = nr * 13 + nc
                    if board[t] == 0:
                        m1 = (r + c1r) * 13 + (col + c1c)
                        m2 = (r + c2r) * 13 + (col + c2c)
                        if board[m1] == 0 and board[m2] == 0:
                            bonus[t] += 1.0
        return bonus

    def policy_random(board, colour, rng):
        empty = np.flatnonzero(board == 0)
        return int(rng.choice(empty))

    def policy_center_greedy(board, colour, rng):
        empty = np.flatnonzero(board == 0)
        scores = _CENTER_WEIGHT[empty]
        return int(empty[int(np.argmax(scores))])

    def policy_shortest_path(board, colour, rng):
        return heuristic.choose(board, colour, rng)

    def policy_bridge_path(board, colour, rng):
        empty = np.flatnonzero(board == 0)
        after = np.repeat(board[None, :], len(empty), 0)
        after[np.arange(len(empty)), empty] = colour
        other = engine.WHITE if colour == engine.BLACK else engine.BLACK
        own = heuristic.distances(after, colour)
        if (own == 0).any():
            return int(empty[np.flatnonzero(own == 0)[0]])
        theirs = heuristic.distances(after, other)
        w_off = float(params.get("w_offense", 1.15))
        w_def = float(params.get("w_defense", 1.05))
        w_bridge = float(params.get("w_bridge", 0.35))
        w_center = float(params.get("w_center", 0.15))
        b_bonus = _bridge_bonus(board, colour)[empty]
        score = w_def * theirs - w_off * own + w_bridge * b_bonus + w_center * _CENTER_WEIGHT[empty]
        return int(empty[int(np.argmax(score))])

    def policy_tactical_lookahead(board, colour, rng):
        # Fast top-K 2-ply lookahead over bridge+shortest-path candidates!
        empty = np.flatnonzero(board == 0)
        after = np.repeat(board[None, :], len(empty), 0)
        after[np.arange(len(empty)), empty] = colour
        other = engine.WHITE if colour == engine.BLACK else engine.BLACK
        own = heuristic.distances(after, colour)
        if (own == 0).any():
            return int(empty[np.flatnonzero(own == 0)[0]])
        theirs = heuristic.distances(after, other)
        b_bonus = _bridge_bonus(board, colour)[empty]
        base_score = 1.05 * theirs - 1.15 * own + 0.35 * b_bonus + 0.15 * _CENTER_WEIGHT[empty]
        k = min(int(params.get("top_k", 6)), len(empty))
        top_idx = np.argpartition(base_score, -k)[-k:]
        best_val = -1e18
        best_cell = int(empty[top_idx[0]])
        for idx in top_idx:
            cell = int(empty[idx])
            b1 = after[idx]
            # Opponent's single best greedy response (check if opponent has immediate win!)
            opp_empty = np.flatnonzero(b1 == 0)
            if len(opp_empty) == 0:
                val = float(base_score[idx])
            else:
                b2 = np.repeat(b1[None, :], len(opp_empty), 0)
                b2[np.arange(len(opp_empty)), opp_empty] = other
                opp_d = heuristic.distances(b2, other)
                if (opp_d == 0).any():
                    val = -1e9  # opponent wins immediately -> avoid!
                else:
                    # Worst-case reply among opponent's minimum distance moves
                    min_opp = int(opp_d.min())
                    val = float(base_score[idx]) + 0.45 * min_opp
            if val > best_val:
                best_val = val
                best_cell = cell
        return best_cell

    def policy_smoke_overfit_mutant(board, colour, rng):
        # Passes on opening plies < 14 by using heuristic, then degrades to center-only on longer games!
        stones = int((board != 0).sum())
        if stones < 14:
            return heuristic.choose(board, colour, rng)
        return policy_center_greedy(board, colour, rng)

    mapping = {
        "random": policy_random,
        "center_greedy": policy_center_greedy,
        "reference": policy_shortest_path,
        "bridge_path": policy_bridge_path,
        "tactical_lookahead": policy_tactical_lookahead,
        "smoke_overfit_mutant": policy_smoke_overfit_mutant,
    }
    if name not in mapping:
        raise ValueError(f"Unknown Hex policy: {name}")
    return mapping[name]


def _make_panel_opponent(eps: float, engine, heuristic) -> Callable:
    def opp(board, colour, rng):
        if eps >= 1.0 or (eps > 0.0 and rng.random() < eps):
            empty = np.flatnonzero(board == 0)
            return int(rng.choice(empty))
        return heuristic.choose(board, colour, rng)

    return opp


def evaluate_hex_policy(
    repo_root: Path,
    policy_name: str,
    *,
    split: str = "dev",
    openings_count: int = 4,
    panel: tuple = UPSTREAM_CPU_PANEL,
    params: dict | None = None,
    seed: int = 42,
    move_clock_s: float = 0.25,
) -> dict:
    """Run seat-paired native Hex 13x13 matches against the calibrated upstream CPU opponent ladder."""
    engine, heuristic = _import_hex(repo_root)
    policy_fn = make_hex_policy(policy_name, engine, heuristic, params=params)
    openings = sample_2ply_openings(split, openings_count)
    rng = np.random.default_rng(seed)

    t_start = time.perf_counter()
    by_opp = {}
    total_games = 0
    total_wins = 0
    total_moves = 0
    clock_breaches = 0
    replay_digests = []

    for opp_name, eps, opp_elo in panel:
        opp_fn = _make_panel_opponent(eps, engine, heuristic)
        opp_wins = 0
        opp_games = 0
        opp_latencies_ms = []
        for opening in openings:
            for cand_colour in (engine.BLACK, engine.WHITE):
                g = engine.HexGames(1, device="cpu")
                g.play(opening)
                moves_log = list(opening)
                while not bool(g.done[0]):
                    to_play = int(g.to_play[0].item())
                    board_np = g.board[0].numpy().copy()
                    if to_play == cand_colour:
                        tm0 = time.perf_counter()
                        cell = int(policy_fn(board_np, to_play, rng))
                        dt = time.perf_counter() - tm0
                        opp_latencies_ms.append(dt * 1000.0)
                        if dt > move_clock_s:
                            clock_breaches += 1
                            empty = np.flatnonzero(board_np == 0)
                            cell = int(rng.choice(empty))
                    else:
                        cell = int(opp_fn(board_np, to_play, rng))
                    g.step([cell])
                    moves_log.append(cell)
                    total_moves += 1
                winner = int(g.winner[0].item())
                won = int(winner == cand_colour)
                opp_wins += won
                opp_games += 1
                total_wins += won
                total_games += 1
                replay_digests.append(_digest({"opp": opp_name, "seat": cand_colour, "moves": moves_log, "winner": winner}))
        by_opp[opp_name] = {
            "elo_vs_anchor": opp_elo,
            "wins": opp_wins,
            "games": opp_games,
            "win_rate": round(opp_wins / max(1, opp_games), 4),
            "mean_move_ms": round(float(np.mean(opp_latencies_ms)) if opp_latencies_ms else 0.0, 3),
            "p95_move_ms": round(float(np.percentile(opp_latencies_ms, 95)) if opp_latencies_ms else 0.0, 3),
        }

    wall_s = time.perf_counter() - t_start
    panel_score = 100.0 * (sum(v["win_rate"] for v in by_opp.values()) / max(1, len(by_opp)))
    # Fit approximate Elo against the calibrated CPU panel using logistic MLE grid search
    best_elo = -2600
    best_ll = -1e18
    for cand_elo in range(-3000, -400, 10):
        ll = 0.0
        for opp_name, info in by_opp.items():
            p = 1.0 / (1.0 + 10.0 ** ((info["elo_vs_anchor"] - cand_elo) / 400.0))
            p = min(max(p, 1e-6), 1.0 - 1e-6)
            ll += info["wins"] * np.log(p) + (info["games"] - info["wins"]) * np.log(1.0 - p)
        if ll > best_ll:
            best_ll = ll
            best_elo = cand_elo

    receipt = {
        "schema": "NEON-LUDO-01/gameautoresearch-hex13/v1",
        "upstream_repo": UPSTREAM_REPO,
        "upstream_commit": UPSTREAM_COMMIT,
        "upstream_license": UPSTREAM_LICENSE,
        "benchmark_id": "hex13-no-swap-research-v1",
        "native_engine": "simulators.hex.engine:HexGames (CPU)",
        "policy": policy_name,
        "params": params or {},
        "split": split,
        "openings_count": openings_count,
        "games": total_games,
        "wins": total_wins,
        "panel_win_rate_times_100": round(panel_score, 2),
        "estimated_elo_vs_mohex_anchor": best_elo,
        "clock_breaches": clock_breaches,
        "total_moves": total_moves,
        "wall_s": round(wall_s, 3),
        "moves_per_s": round(total_moves / max(wall_s, 1e-6), 1),
        "by_opponent": by_opp,
        "replays_sha256": _digest(replay_digests),
    }
    receipt["receipt_sha256"] = _digest(receipt)
    return receipt
