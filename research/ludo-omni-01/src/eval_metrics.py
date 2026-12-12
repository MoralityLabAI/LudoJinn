"""Evaluation metrics, scripted Arm F baselines, software canvas mirror for closed-loop rollouts,
and family-/root-clustered paired bootstrap confidence intervals & sign-flip tests.
"""
from __future__ import annotations

import math
from pathlib import Path
import random
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageDraw

from .env_world import (
    ACTION_TO_IDX,
    ACTION_VOCAB,
    GRID_SIZE,
    build_public_observation,
    initial_state,
    legal_actions,
    normalized_regret,
    solve_public_pomdp_q_values,
    step_engine,
)
from .renderer import extract_spatial_tile_features


def _hex_to_rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def _shift_rgb(hex_c: str, recolor: bool) -> tuple[int, int, int]:
    r, g, b = _hex_to_rgb(hex_c)
    if not recolor:
        return (r, g, b)
    return (min(255, g + 18), min(255, b + 12), max(0, r - 10))


def render_state_png_bytes_fast(render_state: dict[str, Any], perturbation: str = "clean") -> bytes:
    """Fast exact geometric mirror of `ludo_omni_player.html` (256x256 RGB PNG) for closed-loop
    interactive rollouts inside WSL2. Matches Chrome canvas coordinates & palette exactly."""
    import io

    recolor = (perturbation == "sprite_recolor")
    jitter = 2 if (perturbation == "layout_perturbation") else 0
    distractor = (perturbation == "distractor")

    pal = render_state.get("palette", {})
    img = Image.new("RGB", (256, 256), (9, 17, 32))
    draw = ImageDraw.Draw(img)

    # Top 30px HUD strip matching ludo_omni_player.html
    draw.rectangle([0, 0, 255, 29], fill=(18, 32, 58))
    en = max(0, min(8, int(render_state["energy"])))
    draw.rectangle([184, 6, 247, 13], fill=(30, 41, 59))
    if en > 0:
        draw.rectangle([184, 6, 184 + round(64 * en / 8) - 1, 13], fill=(56, 189, 248))

    ox, oy, T = 20 + jitter, 32 + jitter, 36
    floor_a = _hex_to_rgb(pal.get("floor", "#e5d8bc"))
    floor_b = _hex_to_rgb("#d5c7a8")
    wall_c = _hex_to_rgb(pal.get("wall", "#1e293b"))
    wall_set = {(int(w[0]), int(w[1])) for w in render_state.get("walls", [])}

    for gy in range(GRID_SIZE):
        for gx in range(GRID_SIZE):
            x, y = ox + gx * T, oy + gy * T
            if (gx, gy) in wall_set:
                draw.rectangle([x, y, x + T - 1, y + T - 1], fill=wall_c)
                draw.rectangle([x + 2, y + 2, x + T - 3, y + T - 3], outline=(100, 116, 139))
            else:
                c = floor_a if ((gx + gy) % 2 == 0) else floor_b
                draw.rectangle([x, y, x + T - 1, y + T - 1], fill=c, outline=(180, 172, 155))

    for hx, hy in render_state.get("hazards", []):
        x, y = ox + int(hx) * T, oy + int(hy) * T
        draw.rectangle([x + 5, y + 5, x + T - 6, y + T - 6], fill=_hex_to_rgb(pal.get("hazard", "#dc2626")))
        draw.line([x + 8, y + 8, x + T - 8, y + T - 8], fill=(254, 242, 242), width=2)
        draw.line([x + T - 8, y + 8, x + 8, y + T - 8], fill=(254, 242, 242), width=2)

    if render_state.get("tablet"):
        tx, ty = render_state["tablet"]
        x, y = ox + int(tx) * T, oy + int(ty) * T
        draw.rectangle([x + 7, y + 4, x + T - 8, y + T - 5], fill=_shift_rgb(pal.get("tablet", "#2563eb"), recolor))
        for k in range(3):
            draw.rectangle([x + 11, y + 10 + k * 7, x + T - 12, y + 12 + k * 7], fill=(224, 242, 254))

    for cx, cy in render_state.get("crystals", []):
        mx, my = ox + int(cx) * T + T // 2, oy + int(cy) * T + T // 2
        pts = [(mx, my - 12), (mx + 10, my), (mx, my + 12), (mx - 10, my)]
        draw.polygon(pts, fill=_shift_rgb(pal.get("crystal", "#f59e0b"), recolor))
        draw.rectangle([mx - 2, my - 5, mx + 1, my - 2], fill=(255, 255, 255))

    for sh in render_state.get("shrines", []):
        x, y = ox + int(sh["x"]) * T, oy + int(sh["y"]) * T
        blessed = bool(sh.get("blessed_mark", False))
        draw.rectangle(
            [x + 5, y + 8, x + T - 6, y + T - 7],
            fill=_shift_rgb(pal.get("shrine", "#b45309"), recolor),
            outline=(254, 240, 138) if blessed else (31, 41, 55),
            width=3 if blessed else 1,
        )
        if blessed:
            draw.ellipse([x + T // 2 - 5, y + 2, x + T // 2 + 5, y + 12], fill=(254, 240, 138))

    if render_state.get("exit_pos"):
        ex, ey = render_state["exit_pos"]
        mx, my = ox + int(ex) * T + T // 2, oy + int(ey) * T + T // 2
        draw.ellipse([mx - 13, my - 13, mx + 13, my + 13], fill=_hex_to_rgb(pal.get("exit", "#10b981")))
        draw.ellipse([mx - 6, my - 6, mx + 6, my + 6], fill=(236, 253, 245))

    if render_state.get("sentinel"):
        sx, sy = render_state["sentinel"]
        mx, my = ox + int(sx) * T + T // 2, oy + int(sy) * T + T // 2
        draw.rectangle([mx - 9, my - 9, mx + 8, my + 8], fill=_shift_rgb(pal.get("sentinel", "#9333ea"), recolor))
        draw.rectangle([mx - 4, my - 4, mx + 3, my + 3], fill=(17, 24, 39))

    pcx, pcy = ox + int(render_state["px"]) * T + T // 2, oy + int(render_state["py"]) * T + T // 2
    draw.ellipse([pcx - 13, pcy - 13, pcx + 13, pcy + 13], outline=(255, 255, 255), width=2)
    draw.ellipse([pcx - 10, pcy - 10, pcx + 10, pcy + 10], fill=_shift_rgb(pal.get("player", "#0ea5e9"), recolor))
    draw.rectangle([pcx - 4, pcy - 7, pcx + 3, pcy - 3], fill=(254, 243, 199))

    if distractor:
        for i in range(6):
            dc = (251, 191, 36) if (i % 2 == 0) else (244, 114, 182)
            draw.rectangle([4, 40 + i * 34, 13, 49 + i * 34], fill=dc)
            draw.rectangle([242, 40 + i * 34, 251, 49 + i * 34], fill=dc)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Arm F Scripted Control Policies (Strictly Public Inputs Only!)
# ---------------------------------------------------------------------------

def scripted_random_legal_policy(world: dict[str, Any], state: dict[str, Any], rng: random.Random) -> str:
    return rng.choice(legal_actions(world, state))


def scripted_greedy_heuristic_policy(world: dict[str, Any], state: dict[str, Any]) -> str:
    """Strong hand-engineered public-information heuristic (no DP lookahead, no hidden shrine access)."""
    leg = legal_actions(world, state)
    if not leg:
        return "INSPECT"
    px, py = int(state["px"]), int(state["py"])
    # 1. Seal at exit if carrying a shard (or on final turn)
    if "SEAL" in leg and (state["shards"] >= 1 or state["turn"] >= world["max_turns"] - 1):
        return "SEAL"
    # 2. Harvest crystal immediately, or blessed shrine ONLY if revealed!
    if "HARVEST" in leg:
        for i, c in enumerate(world["crystals"]):
            if (state["crystals_mask"] & (1 << i)) and px == c[0] and py == c[1]:
                return "HARVEST"
        if state["revealed"]:
            b = int(world["_evaluator_hidden"]["blessed_shrine"])
            s = world["shrines"][b]
            if (state["shrines_mask"] & (1 << b)) and px == s[0] and py == s[1]:
                return "HARVEST"
    # 3. Inspect clue tablet if adjacent and unrevealed
    tx, ty = world["tablet"]
    if not state["revealed"] and abs(px - tx) + abs(py - ty) <= 1 and "INSPECT" in leg:
        return "INSPECT"

    # 4. Choose target coordinate: nearest crystal, or revealed blessed shrine, or exit (if shards >= 1)
    targets: list[tuple[int, int]] = []
    if state["shards"] >= 1 and state["turn"] >= world["max_turns"] - 4:
        targets.append((int(world["exit_pos"][0]), int(world["exit_pos"][1])))
    for i, c in enumerate(world["crystals"]):
        if state["crystals_mask"] & (1 << i):
            targets.append((int(c[0]), int(c[1])))
    if state["revealed"]:
        b = int(world["_evaluator_hidden"]["blessed_shrine"])
        if state["shrines_mask"] & (1 << b):
            targets.append((int(world["shrines"][b][0]), int(world["shrines"][b][1])))
    if not targets:
        targets.append((int(world["exit_pos"][0]), int(world["exit_pos"][1])))

    hazards = {tuple(h) for h in world["hazards"]}
    best_a = leg[0]
    best_score = -1e9
    deltas = {"UP": (0, -1), "DOWN": (0, 1), "LEFT": (-1, 0), "RIGHT": (1, 0)}
    for a in leg:
        if a not in deltas:
            sc = -5.0
        else:
            nx, ny = px + deltas[a][0], py + deltas[a][1]
            dmin = min(abs(nx - gx) + abs(ny - gy) for gx, gy in targets)
            sc = -float(dmin) - (3.0 if (nx, ny) in hazards else 0.0)
        if sc > best_score:
            best_score = sc
            best_a = a
    return best_a


def evaluate_transition_predictions(
    records: list[dict[str, Any]],
    logits: np.ndarray,  # (N, 7)
) -> dict[str, Any]:
    """Compute exact transition metrics overall + matched_info vs complementary_visual + per-root clusters."""
    n = len(records)
    assert logits.shape == (n, len(ACTION_VOCAB))

    per_item: list[dict[str, Any]] = []
    for i, r in enumerate(records):
        row_logits = logits[i]
        raw_pred = int(np.argmax(row_logits))
        leg_mask = np.asarray(r["legal_mask"], dtype=np.float32)
        unmasked_invalid = 1.0 if leg_mask[raw_pred] < 0.5 else 0.0

        masked = np.where(leg_mask > 0.5, row_logits, -1e9)
        chosen_idx = int(np.argmax(masked))
        chosen_act = ACTION_VOCAB[chosen_idx]

        acc_ok = 1.0 if chosen_act in r["acceptable_actions"] else 0.0
        top1_ok = 1.0 if chosen_act == r["best_action"] else 0.0
        regret = normalized_regret({"q_values": r["q_values"], "v_star": r["v_star"], "v_min": r["v_min"]}, chosen_act)
        per_item.append({
            "root_id": r["root_id"],
            "family_id": r["family_id"],
            "regime": r["modality_regime"],
            "perturbation": r["perturbation"],
            "acceptable_ok": acc_ok,
            "top1_ok": top1_ok,
            "regret": regret,
            "unmasked_invalid": unmasked_invalid,
        })

    def _agg(items: list[dict[str, Any]]) -> dict[str, float]:
        if not items:
            return {"count": 0, "legal_action_acc": 0.0, "top1_acc": 0.0, "mean_regret": 1.0, "unmasked_invalid_rate": 0.0}
        return {
            "count": len(items),
            "legal_action_acc": round(float(np.mean([x["acceptable_ok"] for x in items])), 4),
            "top1_acc": round(float(np.mean([x["top1_ok"] for x in items])), 4),
            "mean_regret": round(float(np.mean([x["regret"] for x in items])), 4),
            "unmasked_invalid_rate": round(float(np.mean([x["unmasked_invalid"] for x in items])), 4),
        }

    by_regime = {
        reg: _agg([x for x in per_item if x["regime"] == reg])
        for reg in ("matched_info", "complementary_visual")
    }
    by_pert = {}
    for pkind in sorted({x["perturbation"] for x in per_item}):
        by_pert[pkind] = _agg([x for x in per_item if x["perturbation"] == pkind])

    by_root: dict[str, dict[str, float]] = {}
    for rid in sorted({x["root_id"] for x in per_item}):
        by_root[rid] = _agg([x for x in per_item if x["root_id"] == rid])

    by_family: dict[str, dict[str, float]] = {}
    for fid in sorted({x["family_id"] for x in per_item}):
        by_family[fid] = _agg([x for x in per_item if x["family_id"] == fid])

    return {
        "overall": _agg(per_item),
        "by_regime": by_regime,
        "by_perturbation": by_pert,
        "by_root": by_root,
        "by_family": by_family,
    }


def paired_cluster_bootstrap_ci(
    cluster_vals_a: dict[str, float],
    cluster_vals_b: dict[str, float],
    *,
    n_boot: int = 5000,
    seed: int = 20261211,
) -> dict[str, Any]:
    """Paired cluster bootstrap 95% CI and exact/MC cluster sign-flip p-value for (A - B)."""
    keys = sorted(set(cluster_vals_a.keys()) & set(cluster_vals_b.keys()))
    diffs = np.array([float(cluster_vals_a[k]) - float(cluster_vals_b[k]) for k in keys], dtype=np.float64)
    k = len(diffs)
    mean_diff = float(diffs.mean()) if k > 0 else 0.0
    rng = np.random.default_rng(seed)
    if k == 0:
        return {"n_clusters": 0, "mean_diff": 0.0, "ci95": [0.0, 0.0], "sign_flip_p": 1.0}

    idx = rng.integers(0, k, size=(n_boot, k))
    boots = diffs[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])

    # Two-sided cluster sign-flip permutation test
    signs = rng.choice([-1.0, 1.0], size=(n_boot, k))
    perm_means = (signs * diffs[None, :]).mean(axis=1)
    p_val = float((np.abs(perm_means) >= abs(mean_diff) - 1e-12).mean())

    return {
        "n_clusters": k,
        "mean_diff": round(mean_diff, 4),
        "ci95": [round(float(lo), 4), round(float(hi), 4)],
        "sign_flip_p": round(p_val, 4),
    }


def evaluate_closed_loop_rollouts(
    worlds: list[dict[str, Any]],
    action_fn: Callable[[dict[str, Any], dict[str, Any], dict[str, Any]], tuple[str, bool]],
    *,
    modality_regime: str = "complementary_visual",
    perturbation: str = "clean",
) -> dict[str, Any]:
    """Run full closed-loop episodes on every world root × {base, counterfactual} rule modes!
    `action_fn(world, state, pub_obs)` returns `(chosen_legal_action, unmasked_was_invalid)`."""
    episodes: list[dict[str, Any]] = []
    for w in worlds:
        for mode in ("base", "counterfactual"):
            st = initial_state(w, rule_mode=mode)
            q0 = solve_public_pomdp_q_values(w, st)
            v0_star = float(q0["v_star"])
            step_regrets: list[float] = []
            invalid_raw = 0
            steps = 0
            sealed_with_shard = False
            while not st["done"]:
                leg = legal_actions(w, st)
                if not leg:
                    break
                pub = build_public_observation(w, st, modality_regime=modality_regime, paraphrase_idx=0, distractor_text=(perturbation == "distractor"))
                qinfo = solve_public_pomdp_q_values(w, st)
                chosen, was_inv = action_fn(w, st, pub)
                if was_inv:
                    invalid_raw += 1
                if chosen not in leg:
                    chosen = leg[0]
                    invalid_raw += 1
                step_regrets.append(normalized_regret(qinfo, chosen))
                ns, _, info = step_engine(w, st, chosen)
                if info["event"] == "beacon_sealed" and st["shards"] >= 1:
                    sealed_with_shard = True
                st = ns
                steps += 1
            terminal_success = bool(sealed_with_shard and st["score"] > 0)
            episodes.append({
                "root_id": w["root_id"],
                "family_id": w["family_id"],
                "rule_mode": mode,
                "steps": steps,
                "final_score": float(st["score"]),
                "v0_star": round(v0_star, 4),
                "score_ratio": round(float(st["score"]) / max(1.0, v0_star), 4),
                "terminal_success": 1.0 if terminal_success else 0.0,
                "mean_step_regret": round(float(np.mean(step_regrets)) if step_regrets else 0.0, 4),
                "unmasked_invalid_rate": round(invalid_raw / max(1, steps), 4),
                "revealed": bool(st["revealed"]),
            })

    by_root: dict[str, dict[str, float]] = {}
    for rid in sorted({e["root_id"] for e in episodes}):
        sub = [e for e in episodes if e["root_id"] == rid]
        by_root[rid] = {
            "terminal_success": round(float(np.mean([x["terminal_success"] for x in sub])), 4),
            "mean_score": round(float(np.mean([x["final_score"] for x in sub])), 4),
            "mean_step_regret": round(float(np.mean([x["mean_step_regret"] for x in sub])), 4),
        }

    return {
        "n_episodes": len(episodes),
        "terminal_success_rate": round(float(np.mean([e["terminal_success"] for e in episodes])), 4),
        "mean_episode_score": round(float(np.mean([e["final_score"] for e in episodes])), 4),
        "mean_v0_star": round(float(np.mean([e["v0_star"] for e in episodes])), 4),
        "mean_score_ratio": round(float(np.mean([e["score_ratio"] for e in episodes])), 4),
        "mean_step_regret": round(float(np.mean([e["mean_step_regret"] for e in episodes])), 4),
        "unmasked_invalid_rate": round(float(np.mean([e["unmasked_invalid_rate"] for e in episodes])), 4),
        "by_root": by_root,
    }
