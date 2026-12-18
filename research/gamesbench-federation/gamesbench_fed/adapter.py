"""Unified LudoJinn Federated Adapter for native lmmontoya-ai/GamesBench environments.

Preserves GamesBench's native `GameAdapter` tool schemas and deterministic simulators
without approximation, while adding:
  - Strict public-only multimodal observation snapshots (text + native PIL PNG + 6x6x12 spatial grid)
  - Independent deterministic replay verification (`replay_verify_episode`)
  - Direct interoperability with LUDO-OMNI-01 multimodal pipelines and DataGoblin DataCorpusHandoff/v1
"""
from __future__ import annotations

import base64
from dataclasses import dataclass
from hashlib import sha256
import io
from typing import Any

import numpy as np
from PIL import Image

from games_bench.games.hanoi.adapter import HanoiGameAdapter
from games_bench.games.hanoi.env import TowerOfHanoiEnv
from games_bench.games.hanoi.vision import render_hanoi_env_image
from games_bench.games.sokoban.adapter import SokobanGameAdapter
from games_bench.games.sokoban.env import Direction, SokobanEnv, SokobanLevel
from games_bench.games.sokoban.level_loader import load_level_by_id
from games_bench.games.sokoban.procgen import generate_procedural_level_with_solution
from games_bench.games.sokoban.vision import render_sokoban_env_image


def extract_spatial_grid_features(png_bytes: bytes, grid_size: int = 6) -> np.ndarray:
    """Extract deterministic `(grid_size, grid_size, 12)` FP16 RGB-mean/std/edge features
    matching the LUDO-OMNI-01 multimodal spatial feature contract."""
    img = Image.open(io.BytesIO(png_bytes)).convert("RGB")
    arr = np.asarray(img, dtype=np.float32) / 255.0  # (H, W, 3)
    H, W, _ = arr.shape
    feats = np.zeros((grid_size, grid_size, 12), dtype=np.float32)
    cell_h = max(1, H // grid_size)
    cell_w = max(1, W // grid_size)
    for r in range(grid_size):
        y0 = r * cell_h
        y1 = H if r == grid_size - 1 else (r + 1) * cell_h
        for c in range(grid_size):
            x0 = c * cell_w
            x1 = W if c == grid_size - 1 else (c + 1) * cell_w
            patch = arr[y0:y1, x0:x1]
            # Mean RGB (3), Std RGB (3), Center-crop RGB (3), Sobel-like gradient/lum/max (3)
            feats[r, c, 0:3] = patch.mean(axis=(0, 1))
            feats[r, c, 3:6] = patch.std(axis=(0, 1))
            cy0, cy1 = patch.shape[0] // 4, max(patch.shape[0] // 4 + 1, 3 * patch.shape[0] // 4)
            cx0, cx1 = patch.shape[1] // 4, max(patch.shape[1] // 4 + 1, 3 * patch.shape[1] // 4)
            feats[r, c, 6:9] = patch[cy0:cy1, cx0:cx1].mean(axis=(0, 1))
            lum = 0.299 * patch[..., 0] + 0.587 * patch[..., 1] + 0.114 * patch[..., 2]
            dx = np.abs(np.diff(lum, axis=1)).mean() if lum.shape[1] > 1 else 0.0
            dy = np.abs(np.diff(lum, axis=0)).mean() if lum.shape[0] > 1 else 0.0
            feats[r, c, 9] = float(dx + dy)
            feats[r, c, 10] = float(lum.mean())
            feats[r, c, 11] = float(lum.max() - lum.min())
    return feats.astype(np.float16)


@dataclass
class FederatedEpisodeBundle:
    task_id: str
    game: str
    split: str
    spec: dict[str, Any]
    env: Any
    adapter: Any
    reference_solution: list[Any] | None = None


def instantiate_task(
    game: str,
    spec: dict[str, Any],
    *,
    split: str,
    detect_deadlocks: bool = True,
    terminal_on_deadlock: bool = True,
) -> FederatedEpisodeBundle:
    """Instantiate a native GamesBench environment & adapter from a split spec."""
    if game == "hanoi":
        env = TowerOfHanoiEnv(
            n_disks=int(spec["n_disks"]),
            n_pegs=int(spec["n_pegs"]),
            start_peg=int(spec.get("start_peg", 0)),
            goal_peg=int(spec["goal_peg"]),
            illegal_action_behavior="penalize",
            record_history=True,
        )
        adapter = HanoiGameAdapter(env)
        return FederatedEpisodeBundle(
            task_id=str(spec["task_id"]),
            game="hanoi",
            split=split,
            spec=dict(spec),
            env=env,
            adapter=adapter,
            reference_solution=None,
        )

    if game == "sokoban":
        ref_sol: list[Direction] | None = None
        if spec["source"] == "authored":
            level: SokobanLevel = load_level_by_id(str(spec["level_id"]))
        elif spec["source"] == "procgen":
            level, ref_sol = generate_procedural_level_with_solution(
                width=int(spec["width"]),
                height=int(spec["height"]),
                n_boxes=int(spec["n_boxes"]),
                seed=int(spec["seed"]),
                level_id=str(spec["task_id"]),
                wall_density=float(spec.get("wall_density", 0.08)),
                scramble_steps=int(spec["scramble_steps"]),
            )
        else:
            raise ValueError(f"Unknown sokoban source: {spec['source']}")

        env = SokobanEnv(
            level,
            illegal_action_behavior="penalize",
            detect_deadlocks=detect_deadlocks,
            terminal_on_deadlock=terminal_on_deadlock,
            record_history=True,
        )
        adapter = SokobanGameAdapter(env)
        return FederatedEpisodeBundle(
            task_id=str(spec["task_id"]),
            game="sokoban",
            split=split,
            spec=dict(spec),
            env=env,
            adapter=adapter,
            reference_solution=ref_sol,
        )

    raise ValueError(f"Unsupported game: {game}")


def build_multimodal_observation(
    bundle: FederatedEpisodeBundle,
    *,
    include_image: bool = True,
) -> dict[str, Any]:
    """Return strictly public text + native PIL PNG + spatial feature observation."""
    pub_text = bundle.adapter.format_state()
    snapshot = bundle.adapter.get_state_snapshot()
    obs: dict[str, Any] = {
        "task_id": bundle.task_id,
        "game": bundle.game,
        "public_text": pub_text,
        "public_snapshot": snapshot,
        "legal_moves": (
            [list(m) for m in bundle.env.get_legal_moves()]
            if bundle.game == "hanoi"
            else list(bundle.env.get_legal_moves())
        ),
        "tool_schemas": bundle.adapter.tool_schemas(),
    }
    if include_image:
        if bundle.game == "hanoi":
            st_img = render_hanoi_env_image(bundle.env, size=(320, 180))
        else:
            st_img = render_sokoban_env_image(bundle.env, tile_size=28)
        png_bytes = base64.b64decode(st_img.data_base64)
        spatial = extract_spatial_grid_features(png_bytes, grid_size=6)
        obs["image_meta"] = {
            "mime_type": st_img.mime_type,
            "width": st_img.width,
            "height": st_img.height,
            "bytes": len(png_bytes),
            "sha256": sha256(png_bytes).hexdigest(),
        }
        obs["png_bytes"] = png_bytes
        obs["spatial_6x6x12_fp16"] = spatial
    return obs


def replay_verify_episode(
    game: str,
    spec: dict[str, Any],
    actions: list[Any],
    *,
    claimed_solved: bool,
    claimed_move_count: int | None = None,
    claimed_deadlocked: bool | None = None,
    detect_deadlocks: bool = True,
    terminal_on_deadlock: bool = True,
) -> dict[str, Any]:
    """Independently reconstruct a fresh native GamesBench env and deterministically replay actions."""
    fresh = instantiate_task(
        game,
        spec,
        split="replay_verify",
        detect_deadlocks=detect_deadlocks,
        terminal_on_deadlock=terminal_on_deadlock,
    )
    illegal_steps = 0
    deadlock_triggered = False
    for step_idx, act in enumerate(actions):
        if game == "hanoi":
            if isinstance(act, dict):
                from_peg, to_peg = int(act["from_peg"]), int(act["to_peg"])
            else:
                from_peg, to_peg = int(act[0]), int(act[1])
            res = fresh.adapter.execute_tool("hanoi_move", {"from_peg": from_peg, "to_peg": to_peg})
        else:
            direction = act["direction"] if isinstance(act, dict) else str(act)
            res = fresh.adapter.execute_tool("sokoban_move", {"direction": direction})
        if res.meta.get("illegal_action"):
            illegal_steps += 1
        if res.result.get("deadlocked"):
            deadlock_triggered = True
        if res.meta.get("terminate_episode") or fresh.adapter.is_solved():
            break

    actual_solved = bool(fresh.adapter.is_solved())
    actual_moves = int(fresh.env.move_count)
    actual_deadlocked = bool(fresh.env.is_deadlocked()) if game == "sokoban" else False

    ok = actual_solved == bool(claimed_solved)
    if claimed_move_count is not None and actual_moves != int(claimed_move_count):
        ok = False
    if claimed_deadlocked is not None and actual_deadlocked != bool(claimed_deadlocked):
        ok = False

    return {
        "replay_verified": ok,
        "actual_solved": actual_solved,
        "actual_move_count": actual_moves,
        "actual_deadlocked": actual_deadlocked,
        "illegal_steps": illegal_steps,
        "deadlock_triggered": deadlock_triggered,
        "final_snapshot_sha256": sha256(
            str(fresh.adapter.get_state_snapshot()).encode("utf-8")
        ).hexdigest(),
    }
