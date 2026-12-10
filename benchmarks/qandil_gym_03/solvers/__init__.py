"""Independent reference solvers for all 6 QANDIL-GYM-03 genres."""
from .state_machine import SearchResult, bfs_solve
from .reference_solvers import (
    solve_task_world,
    solve_qandil_dungeon,
    solve_sokoban_puzzle,
    solve_epistemic_dialogue,
    solve_economy_sim,
    solve_tactical_encounter,
    solve_hybrid_transfer,
)

__all__ = [
    "SearchResult",
    "bfs_solve",
    "solve_task_world",
    "solve_qandil_dungeon",
    "solve_sokoban_puzzle",
    "solve_epistemic_dialogue",
    "solve_economy_sim",
    "solve_tactical_encounter",
    "solve_hybrid_transfer",
]
