"""Phase A: Constructive Reference Solvers & Atomic Repair Operators for Sprite Connectivity and Balance Math.

Explicitly separated from learned neural MicroSkills so every benchmark table reports:
  1. Pure Learned Neural MicroSkill repair (neural operator prediction only)
  2. Pure Deterministic Constructive Solver (exact structural ceiling)
  3. Combined (neural skill routing + verifier-checked operator execution)
"""
from __future__ import annotations

from collections import deque
from fractions import Fraction
import json
import math
from typing import Any


# ---------------------------------------------------------------------------
# 1. Constructive Reference Solver for Connected 12x12 Palette Sprites
# ---------------------------------------------------------------------------

def _connected_components(grid: list[list[str]]) -> list[set[tuple[int, int]]]:
    h, w = len(grid), len(grid[0])
    coords = {(x, y) for y in range(h) for x in range(w) if grid[y][x] != "."}
    comps: list[set[tuple[int, int]]] = []
    seen: set[tuple[int, int]] = set()
    for start in sorted(coords):
        if start in seen:
            continue
        comp: set[tuple[int, int]] = set()
        q = deque([start])
        seen.add(start)
        while q:
            cx, cy = q.popleft()
            comp.add((cx, cy))
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, ny = cx + dx, cy + dy
                if (nx, ny) in coords and (nx, ny) not in seen:
                    seen.add((nx, ny))
                    q.append((nx, ny))
        comps.append(comp)
    comps.sort(key=len, reverse=True)
    return comps


def extract_sprite_diagnostics(raw_obj: dict[str, Any] | None, spec: dict[str, Any]) -> dict[str, Any]:
    """Extract purely public structural diagnostics from a candidate sprite JSON."""
    w, h = int(spec.get("width", 12)), int(spec.get("height", 12))
    req_pal = list(spec.get("required_palette_keys", ["K", "W", "T", "G", "S"]))
    min_ink, max_ink = float(spec.get("min_ink_fraction", 0.25)), float(spec.get("max_ink_fraction", 0.72))
    pixels = raw_obj.get("pixels") if isinstance(raw_obj, dict) else None
    if not isinstance(pixels, list) or not pixels:
        return {
            "has_pixels": False,
            "row_count_err": h,
            "bad_width_rows": h,
            "n_components": 0,
            "missing_palette": req_pal,
            "ink_fraction": 0.0,
            "ink_deficit": min_ink,
            "ink_excess": 0.0,
        }
    row_count_err = abs(len(pixels) - h)
    bad_width_rows = sum(1 for r in pixels if not isinstance(r, str) or len(r) != w)
    norm = [list((str(r) + "." * w)[:w]) for r in pixels[:h]]
    while len(norm) < h:
        norm.append(["."] * w)
    comps = _connected_components(norm)
    used = {ch for r in norm for ch in r if ch != "."}
    missing_pal = [k for k in req_pal if k not in used]
    ink = sum(len(c) for c in comps)
    frac = ink / max(1, w * h)
    return {
        "has_pixels": True,
        "row_count_err": row_count_err,
        "bad_width_rows": bad_width_rows,
        "n_components": len(comps),
        "missing_palette": missing_pal,
        "ink_fraction": round(frac, 4),
        "ink_deficit": round(max(0.0, min_ink - frac), 4),
        "ink_excess": round(max(0.0, frac - max_ink), 4),
    }


def apply_sprite_operators(
    raw_obj: dict[str, Any] | None,
    spec: dict[str, Any],
    operators: list[str],
) -> dict[str, Any]:
    """Execute a specific list of atomic sprite repair operators (used by both learned MicroSkills and solver)."""
    w, h = int(spec.get("width", 12)), int(spec.get("height", 12))
    req_pal = list(spec.get("required_palette_keys", ["K", "W", "T", "G", "S"]))
    min_ink = float(spec.get("min_ink_fraction", 0.25))
    max_ink = float(spec.get("max_ink_fraction", 0.72))
    sid = str(spec.get("id", "player_wayfarer"))

    raw_px = raw_obj.get("pixels") if isinstance(raw_obj, dict) else None
    if not isinstance(raw_px, list) or not raw_px:
        grid = [["." for _ in range(w)] for _ in range(h)]
    else:
        grid = [list(str(r)) for r in raw_px]

    # Op 1: normalize_dims — pad/trim rows & height cleanly to exact H x W
    if "normalize_dims" in operators:
        fixed: list[list[str]] = []
        for y in range(h):
            row = grid[y] if y < len(grid) else ["."] * w
            if len(row) < w:
                # Center-pad with '.' so silhouette stays balanced
                pad = w - len(row)
                left = pad // 2
                right = pad - left
                row = ["."] * left + row + ["."] * right
            elif len(row) > w:
                row = row[:w]
            # Scrub illegal chars to '.'
            allowed = set(req_pal) | {"."}
            row = [ch if ch in allowed else req_pal[0] for ch in row]
            fixed.append(row)
        grid = fixed
    else:
        # Ensure rectangular working buffer only if needed by subsequent ops
        if len(grid) != h or any(len(r) != w for r in grid):
            return {"id": sid, "pixels": ["".join(r) for r in grid]}

    # Seed a small core if completely blank and expand_silhouette is requested
    if "expand_silhouette" in operators and not any(ch != "." for r in grid for ch in r):
        cx, cy = w // 2, h // 2
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                grid[cy + dy][cx + dx] = req_pal[0]

    # Op 2: bridge_components — connect all disconnected 4-connected islands via shortest Manhattan bridge
    if "bridge_components" in operators:
        comps = _connected_components(grid)
        fill_ch = req_pal[0]
        while len(comps) > 1:
            main = comps[0]
            other = comps[1]
            best_pair = None
            best_d = 10**9
            for ax, ay in main:
                for bx, by in other:
                    d = abs(ax - bx) + abs(ay - by)
                    if d < best_d:
                        best_d = d
                        best_pair = (ax, ay, bx, by)
            ax, ay, bx, by = best_pair
            cx, cy = ax, ay
            while cx != bx:
                cx += 1 if bx > cx else -1
                if grid[cy][cx] == ".":
                    grid[cy][cx] = fill_ch
            while cy != by:
                cy += 1 if by > cy else -1
                if grid[cy][cx] == ".":
                    grid[cy][cx] = fill_ch
            comps = _connected_components(grid)

    # Op 3: expand_silhouette — grow 4-adjacent perimeter pixels cleanly until ink >= min_ink + 0.04
    if "expand_silhouette" in operators:
        target_min = int(math.ceil((min_ink + 0.05) * w * h))
        ink = sum(1 for r in grid for ch in r if ch != ".")
        if ink == 0:
            grid[h // 2][w // 2] = req_pal[0]
            ink = 1
        pal_idx = 0
        guard = 0
        while ink < target_min and guard < w * h * 2:
            guard += 1
            frontier: list[tuple[int, int]] = []
            for y in range(1, h - 1):
                for x in range(1, w - 1):
                    if grid[y][x] != ".":
                        continue
                    if any(grid[y + dy][x + dx] != "." for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))):
                        frontier.append((x, y))
            if not frontier:
                # Allow border expansion only if interior is full
                for y in range(h):
                    for x in range(w):
                        if grid[y][x] == "." and any(
                            0 <= y + dy < h and 0 <= x + dx < w and grid[y + dy][x + dx] != "."
                            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))
                        ):
                            frontier.append((x, y))
            if not frontier:
                break
            # Prefer balanced center-proximal growth
            frontier.sort(key=lambda pt: (abs(pt[0] - (w - 1) / 2.0) + abs(pt[1] - (h - 1) / 2.0), pt[1], pt[0]))
            for fx, fy in frontier:
                if ink >= target_min:
                    break
                grid[fy][fx] = req_pal[pal_idx % len(req_pal)]
                pal_idx += 1
                ink += 1

    # Op 4: trim_silhouette — peel non-articulation perimeter pixels until ink <= max_ink - 0.03
    if "trim_silhouette" in operators:
        target_max = int(math.floor((max_ink - 0.03) * w * h))
        ink = sum(1 for r in grid for ch in r if ch != ".")
        while ink > target_max:
            removed = False
            for y in range(h):
                for x in range(w):
                    if ink <= target_max:
                        break
                    if grid[y][x] == ".":
                        continue
                    old = grid[y][x]
                    grid[y][x] = "."
                    if len(_connected_components(grid)) == 1:
                        ink -= 1
                        removed = True
                    else:
                        grid[y][x] = old
            if not removed:
                break

    # Op 5: inject_palette_keys — guarantee every required palette key appears inside the connected silhouette
    if "inject_palette_keys" in operators:
        used = {ch for r in grid for ch in r if ch != "."}
        missing = [k for k in req_pal if k not in used]
        if missing:
            # Find interior pixels with >= 2 copies of their color so replacing them never drops another required key
            counts: dict[str, int] = {}
            for r in grid:
                for ch in r:
                    if ch != ".":
                        counts[ch] = counts.get(ch, 0) + 1
            coords = [(x, y) for y in range(h) for x in range(w) if grid[y][x] != "."]
            # Sort toward center of silhouette for natural visual placement (tunic/belt/accent)
            coords.sort(key=lambda pt: (abs(pt[0] - (w - 1) / 2.0) + abs(pt[1] - (h - 1) / 2.0)))
            for mkey in missing:
                for x, y in coords:
                    cur = grid[y][x]
                    if counts.get(cur, 0) > 1 or cur not in req_pal:
                        counts[cur] = counts.get(cur, 1) - 1
                        grid[y][x] = mkey
                        counts[mkey] = counts.get(mkey, 0) + 1
                        break

    return {"id": sid, "pixels": ["".join(r) for r in grid]}


def repair_sprite_constructive(raw_obj: dict[str, Any] | None, spec: dict[str, Any]) -> dict[str, Any]:
    """Deterministic constructive reference solver for connected palette-complete sprites."""
    return apply_sprite_operators(
        raw_obj,
        spec,
        ["normalize_dims", "expand_silhouette", "bridge_components", "trim_silhouette", "inject_palette_keys"],
    )


# ---------------------------------------------------------------------------
# 2. Constructive Reference Solver for Multi-Constraint Balance Math
# ---------------------------------------------------------------------------

def extract_math_diagnostics(raw_obj: dict[str, Any] | None, spec: dict[str, Any]) -> dict[str, Any]:
    """Extract purely public structural diagnostics for a balance_math candidate."""
    if not isinstance(spec, dict) or "combat_economy" not in spec:
        return {
            "parsed": isinstance(raw_obj, dict),
            "alo_ok": True,
            "ev_ok": True,
            "stamina_ok": True,
            "dmg_ok": True,
            "dmg_band_ok": True,
            "tot_dmg_deficit": 0,
        }
    ce = spec["combat_economy"]
    p = Fraction(str(spec["charm_probability"]))
    draws = int(spec["draws"])
    exp_alo = 1 - (1 - p) ** draws
    exp_ev = Fraction(str(ce["drop_prob"])) * int(ce["gold_reward"])

    def _rat_eq(val: Any, target: Fraction) -> bool:
        try:
            return Fraction(str(val).strip()) == target
        except Exception:
            return False

    if not isinstance(raw_obj, dict):
        return {
            "parsed": False,
            "alo_ok": False,
            "ev_ok": False,
            "stamina_ok": False,
            "dmg_ok": False,
            "dmg_band_ok": False,
            "tot_dmg_deficit": int(ce["boss_hp"]),
        }

    alo_ok = _rat_eq(raw_obj.get("at_least_one"), exp_alo)
    ev_ok = _rat_eq(raw_obj.get("expected_gold"), exp_ev)
    try:
        sc = int(raw_obj.get("stamina_cost", 0))
    except Exception:
        sc = 0
    try:
        wd = int(raw_obj.get("weapon_dmg", 0))
    except Exception:
        wd = 0

    tot_s = ce["stamina_cap"] + (ce["max_turns"] - 1) * ce["regen_per_turn"]
    att = min(ce["max_turns"], tot_s // max(1, sc)) if sc > 0 else 0
    stamina_ok = sc >= ce["min_stamina_cost"]
    dmg_band_ok = 1 <= wd <= ce["max_weapon_dmg"]
    dmg_ok = (att * wd) >= ce["boss_hp"]
    return {
        "parsed": True,
        "alo_ok": alo_ok,
        "ev_ok": ev_ok,
        "stamina_ok": stamina_ok,
        "dmg_ok": dmg_ok,
        "dmg_band_ok": dmg_band_ok,
        "tot_dmg_deficit": max(0, int(ce["boss_hp"]) - att * wd),
    }


def apply_math_operators(
    raw_obj: dict[str, Any] | None,
    spec: dict[str, Any],
    operators: list[str],
) -> dict[str, Any]:
    """Execute atomic balance-math repair operators (used by both learned MicroSkills and solver)."""
    out = dict(raw_obj) if isinstance(raw_obj, dict) else {}
    ce = spec["combat_economy"]
    p = Fraction(str(spec["charm_probability"]))
    draws = int(spec["draws"])

    if "recompute_alo_fraction" in operators:
        alo = 1 - (1 - p) ** draws
        out["at_least_one"] = f"{alo.numerator}/{alo.denominator}" if alo.denominator != 1 else str(alo.numerator)

    if "recompute_ev_fraction" in operators:
        ev = Fraction(str(ce["drop_prob"])) * int(ce["gold_reward"])
        out["expected_gold"] = f"{ev.numerator}/{ev.denominator}" if ev.denominator != 1 else str(ev.numerator)

    if "solve_stamina_dmg_feasible" in operators:
        cur_sc = int(out.get("stamina_cost", ce["min_stamina_cost"])) if str(out.get("stamina_cost", "")).lstrip("-").isdigit() else ce["min_stamina_cost"]
        cur_wd = int(out.get("weapon_dmg", 1)) if str(out.get("weapon_dmg", "")).lstrip("-").isdigit() else 1
        tot_s = ce["stamina_cap"] + (ce["max_turns"] - 1) * ce["regen_per_turn"]
        best_pair = None
        best_dist = 10**9
        for sc in range(ce["min_stamina_cost"], tot_s + 1):
            att = min(ce["max_turns"], tot_s // sc)
            if att <= 0:
                continue
            min_wd = (ce["boss_hp"] + att - 1) // att
            if min_wd <= ce["max_weapon_dmg"]:
                # Choose closest valid weapon_dmg to candidate within [min_wd, max_weapon_dmg]
                wd = max(min_wd, min(ce["max_weapon_dmg"], cur_wd))
                dist = abs(sc - cur_sc) * 2 + abs(wd - cur_wd)
                if dist < best_dist:
                    best_dist = dist
                    best_pair = (sc, wd)
        if best_pair is not None:
            out["stamina_cost"] = best_pair[0]
            out["weapon_dmg"] = best_pair[1]

    return out


def solve_balance_math_constructive(raw_obj: dict[str, Any] | None, spec: dict[str, Any]) -> dict[str, Any]:
    """Deterministic constructive exact-rational reference solver for balance_math."""
    return apply_math_operators(
        raw_obj,
        spec,
        ["recompute_alo_fraction", "recompute_ev_fraction", "solve_stamina_dmg_feasible"],
    )


def solve_cooldown_constructive(raw_obj: dict[str, Any] | None, spec: dict[str, Any]) -> dict[str, Any]:
    """Deterministic constructive reference solver for debugging_cooldown."""
    cd = int(spec["cooldown_ms"])
    acc: list[int] = []
    last = None
    for ev in spec["events"]:
        t = int(ev["t_ms"])
        if last is None or (t - last) >= cd:
            acc.append(t)
            last = t
    return {
        "cooldown_ms": cd,
        "accepted_timestamps": acc,
        "root_cause": f"Enforced minimum {cd} ms cooldown interval since last accepted hit timestamp.",
    }
