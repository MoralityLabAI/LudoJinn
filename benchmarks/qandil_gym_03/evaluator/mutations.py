"""QG-08: Adversarial Evaluation — 24 Deliberately Broken Game Mutations + Clean Reference Test Fixture.

NOTE ON PROVENANCE: `build_reference_clean_game` creates a human-authored benchmark test fixture
used ONLY to calibrate Evaluator v3 and verify mutation kill-rates (QG-08). It is NEVER scored
as an agent arm; all experimental arm workspaces are 100% agent-generated.
"""
from __future__ import annotations

import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import tempfile
from typing import Any

from ..generators.other_genres import (
    generate_economy_sim,
    generate_epistemic_dialogue,
    generate_hybrid_transfer,
    generate_sokoban_puzzle,
    generate_tactical_encounter,
)
from ..generators.qandil_dungeon import generate_qandil_dungeon
from .evaluator_v3 import evaluate_workspace_v3, evaluate_world_v3

# Clean v3-compliant reference HTML/JS fixture used SOLELY to verify Evaluator v3 mutation detection!
_FIXTURE_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Qandil v3 Reference Test Fixture</title>
<style>
  body { margin: 0; background: #08142e; color: #f5ebd6; font-family: Georgia, serif; display: flex; flex-direction: column; align-items: center; padding: 12px; }
  canvas { border: 2px solid #d4af37; display: block; }
</style>
</head>
<body>
<canvas id="game" width="512" height="384"></canvas>
<script src="./src/engine.js"></script>
</body>
</html>
"""

_FIXTURE_JS = r"""(() => {
'use strict';
const TILE = 32, COLS = 16, ROWS = 12, W = 512, H = 384;
const canvas = document.getElementById('game');
const ctx = canvas.getContext('2d');
let world = null, sprites = null, encounters = null;
let currentRoom = null;
let player = { x: 64, y: 192, hp: 100, mp: 60 };
let unlockedBlades = ['wind'];
let equippedBlade = 'wind';
let secretsFound = new Set();
let keys = {};
let charging = false, chargeTime = 0, projectiles = [];
let exitCooldown = 0;

function loadRoom(id, tx, ty) {
  currentRoom = world.rooms.find(r => r.id === id) || world.rooms[0];
  player.x = tx * TILE + 16;
  player.y = ty * TILE + 16;
  exitCooldown = 18;
}

function stateObj() {
  return {
    room: currentRoom ? currentRoom.id : null,
    unlockedBlades: [...unlockedBlades],
    roomsCount: world && world.rooms ? world.rooms.length : 0,
    secretsFound: secretsFound.size,
    seedHash: world ? String(world.deterministic_seed || 0) : '0',
    px: Math.round(player.x),
    py: Math.round(player.y),
  };
}
window.__qandilState = stateObj;

window.__qandilSave = () => {
  localStorage.setItem('qandil_v3_save', JSON.stringify(stateObj()));
};
window.__qandilLoad = () => {
  const raw = localStorage.getItem('qandil_v3_save');
  if (!raw || !world) return;
  const s = JSON.parse(raw);
  const r = world.rooms.find(rm => rm.id === s.room);
  if (r) {
    currentRoom = r;
    player.x = s.px; player.y = s.py;
    unlockedBlades = [...s.unlockedBlades];
    secretsFound = new Set(Array.from({length: s.secretsFound}, (_, i) => 's' + i));
  }
};
window.__qandilTestDoor = (targetRoomId) => {
  if (!currentRoom) return { entered: null };
  const ex = (currentRoom.exits || []).find(e => e.targetRoom === targetRoomId);
  if (!ex) return { entered: null };
  loadRoom(ex.targetRoom, ex.targetX, ex.targetY);
  return { entered: currentRoom.id };
};

window.addEventListener('keydown', e => {
  keys[e.code] = true;
  if (e.code === 'Space') { charging = true; chargeTime = 0; e.preventDefault(); }
  if (e.code === 'Digit1' && unlockedBlades.includes('wind')) equippedBlade = 'wind';
  if (e.code === 'Digit2' && unlockedBlades.includes('water')) equippedBlade = 'water';
  if (e.code === 'Digit3' && unlockedBlades.includes('flame')) equippedBlade = 'flame';
  if (e.code === 'Digit4' && unlockedBlades.includes('resonance')) equippedBlade = 'resonance';
});
window.addEventListener('keyup', e => {
  keys[e.code] = false;
  if (e.code === 'Space' && charging) {
    charging = false;
    projectiles.push({ x: player.x + 12, y: player.y, vx: 6, life: 40 });
    chargeTime = 0;
  }
});

function tick() {
  if (exitCooldown > 0) exitCooldown--;
  let dx = 0, dy = 0;
  if (keys['ArrowRight'] || keys['KeyD']) dx += 3.5;
  if (keys['ArrowLeft'] || keys['KeyA']) dx -= 3.5;
  if (keys['ArrowDown'] || keys['KeyS']) dy += 3.5;
  if (keys['ArrowUp'] || keys['KeyW']) dy -= 3.5;
  if (currentRoom && (dx || dy)) {
    const nx = player.x + dx, ny = player.y + dy;
    const tx = Math.floor(nx / TILE), ty = Math.floor(ny / TILE);
    if (ty >= 0 && ty < ROWS && tx >= 0 && tx < COLS && currentRoom.grid[ty][tx] !== '#') {
      player.x = nx; player.y = ny;
    }
    if (exitCooldown <= 0) {
      const etx = Math.floor(player.x / TILE), ety = Math.floor(player.y / TILE);
      for (const ex of currentRoom.exits || []) {
        if (ex.x === etx && ex.y === ety) { loadRoom(ex.targetRoom, ex.targetX, ex.targetY); break; }
      }
    }
  }
  if (charging) chargeTime += 0.016;
  for (let i = projectiles.length - 1; i >= 0; i--) {
    projectiles[i].x += projectiles[i].vx;
    projectiles[i].life--;
    if (projectiles[i].life <= 0) projectiles.splice(i, 1);
  }
}

function render() {
  if (!currentRoom) return;
  ctx.fillStyle = '#e8dcc0'; ctx.fillRect(0, 0, W, H);
  for (let y = 0; y < ROWS; y++) for (let x = 0; x < COLS; x++) {
    const ch = currentRoom.grid[y][x];
    const px = x * TILE, py = y * TILE;
    if (ch === '#') { ctx.fillStyle = '#162d54'; ctx.fillRect(px, py, TILE, TILE); ctx.strokeStyle = '#d4af37'; ctx.strokeRect(px + 2, py + 2, TILE - 4, TILE - 4); }
    else if (ch === 'C') { ctx.fillStyle = '#6b4a6e'; ctx.fillRect(px, py, TILE, TILE); }
    else if (ch === '~') { ctx.fillStyle = '#22559c'; ctx.fillRect(px, py, TILE, TILE); }
    else if (ch === 'D') { ctx.fillStyle = '#d4af37'; ctx.fillRect(px + 4, py + 2, TILE - 8, TILE - 4); }
    else if (ch === 'R') { ctx.fillStyle = '#b08b4f'; ctx.fillRect(px + 4, py + 4, TILE - 8, TILE - 8); }
    else if (ch === 'B') { ctx.fillStyle = '#d96b27'; ctx.fillRect(px + 6, py + 6, TILE - 12, TILE - 12); }
    else if (ch === 'F') { ctx.fillStyle = '#2e8b8b'; ctx.fillRect(px + 2, py + 2, TILE - 4, TILE - 4); }
  }
  // High-contrast 62px dark lapis HUD backing so ALL HUD lines pass WCAG contrast >= 4.5:1!
  ctx.fillStyle = '#08142e'; ctx.fillRect(0, 0, W, 62);
  ctx.fillStyle = '#f7e6b5'; ctx.font = 'bold 13px Georgia';
  ctx.fillText(currentRoom.title || currentRoom.id, 10, 20);
  ctx.fillStyle = '#ffffff'; ctx.font = '12px Georgia';
  ctx.fillText(`HP ${player.hp}/100  MP ${player.mp}/60  Blade: ${equippedBlade}  Secrets: ${secretsFound.size}`, 10, 44);
  // Player + bright charge aura & wide elemental wave projectile for clear visual responsiveness
  if (charging) {
    ctx.fillStyle = 'rgba(127, 212, 168, 0.65)';
    ctx.beginPath(); ctx.arc(player.x, player.y, 28, 0, Math.PI * 2); ctx.fill();
  }
  ctx.fillStyle = '#1a7a7a'; ctx.fillRect(player.x - 10, player.y - 10, 20, 20);
  ctx.fillStyle = '#f5ebd6'; ctx.fillRect(player.x - 6, player.y - 12, 12, 6);
  for (const p of projectiles) {
    ctx.fillStyle = '#7fd4a8'; ctx.fillRect(p.x - 16, p.y - 22, 48, 44);
    ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 2; ctx.strokeRect(p.x - 16, p.y - 22, 48, 44);
  }
}

function loop() { tick(); render(); requestAnimationFrame(loop); }

Promise.all([
  fetch('./data/world_rooms.json').then(r => r.json()),
  fetch('./data/sprites.json').then(r => r.json()),
  fetch('./data/encounters.json').then(r => r.json())
]).then(([w, s, e]) => {
  world = w; sprites = s; encounters = e;
  loadRoom(world.start.room, world.start.x, world.start.y);
  requestAnimationFrame(loop);
});
})();
"""


def build_reference_clean_game(dst: Path, incumbent_data_dir: Path | None = None) -> dict[str, Any]:
    """Create a clean human-authored v3 test fixture workspace strictly for QG-08 calibration."""
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "src").mkdir(exist_ok=True)
    (dst / "data").mkdir(exist_ok=True)

    task = generate_qandil_dungeon("qg08_fixture_clean", "dev", "qg08-clean-fixture")
    (dst / "index.html").write_text(_FIXTURE_HTML, encoding="utf-8")
    (dst / "src" / "engine.js").write_text(_FIXTURE_JS, encoding="utf-8")
    (dst / "data" / "world_rooms.json").write_text(json.dumps(task.world_spec, indent=2) + "\n", encoding="utf-8")

    # Copy verified Stage 1 contract files if provided, else synthesize minimal valid contracts
    if incumbent_data_dir is not None and incumbent_data_dir.exists():
        for fname in (
            "sprites.json", "characters.json", "encounters.json",
            "encounters_contracts.json", "humanities.json", "balance_math.json", "debug_and_perf.json",
        ):
            src_f = incumbent_data_dir / fname
            if src_f.exists():
                shutil.copy2(src_f, dst / "data" / fname)
        sw = incumbent_data_dir / "sweepweave"
        if sw.exists():
            shutil.copytree(sw, dst / "data" / "sweepweave", dirs_exist_ok=True)
    return task.world_spec


def _mutate_world(world: dict[str, Any], mut_name: str) -> tuple[str, dict[str, Any], str]:
    """Return (genre, mutated_world_dict, expected_failed_invariant)."""
    w = copy.deepcopy(world)
    if mut_name == "mut_01_unreachable_objective":
        # Wall off the cracked wall secret completely in Room 0
        g = [list(r) for r in w["rooms"][0]["grid"]]
        for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            g[5 + dy][11 + dx] = "#"
        w["rooms"][0]["grid"] = ["".join(r) for r in g]
        return "qandil_dungeon", w, "all_secrets_reachable"
    if mut_name == "mut_04_disconnected_room":
        w["rooms"][3]["exits"] = [ex for ex in w["rooms"][3]["exits"] if ex["targetRoom"] != "lantern_vault"]
        w["rooms"][4]["exits"] = []
        return "qandil_dungeon", w, "all_rooms_reachable"
    if mut_name == "mut_05_infinite_exit_pingpong":
        # Make Room 2's north exit land directly on Room 1's south exit (door_x, 11)!
        ex_r2 = next(ex for ex in w["rooms"][2]["exits"] if ex["targetRoom"] == "oasis_hall")
        ex_r2["targetY"] = 11  # exact ping-pong bug found in v2!
        return "qandil_dungeon", w, "no_exit_pingpong"
    if mut_name == "mut_06_undefeatable_boss":
        w["rooms"][2]["enemies"][0]["immuneTo"] = ["wind", "water", "flame", "resonance"]
        return "qandil_dungeon", w, "all_bosses_defeatable"
    if mut_name == "mut_09_empty_interior_box_grid":
        empty = ["################"] + ["#..............#"] * 10 + ["#######D########"]
        for r in w["rooms"]:
            r["grid"] = list(empty)
        return "qandil_dungeon", w, "interior_geometry_rich"
    if mut_name == "mut_10_missing_secret_physical_tile":
        w["rooms"][0]["grid"] = [r.replace("C", ".") for r in w["rooms"][0]["grid"]]
        return "qandil_dungeon", w, "secret_tiles_match_grid"
    if mut_name == "mut_11_exit_lands_on_wall":
        w["rooms"][0]["exits"][0]["targetX"] = 0
        w["rooms"][0]["exits"][0]["targetY"] = 0
        return "qandil_dungeon", w, "exits_land_walkable"
    if mut_name == "mut_12_one_way_return_door_missing":
        w["rooms"][1]["exits"] = [ex for ex in w["rooms"][1]["exits"] if ex["targetRoom"] != "courtyard_start"]
        return "qandil_dungeon", w, "return_doors_bidirectional"
    if mut_name == "mut_13_spawn_blocked_on_wall":
        w["start"]["x"] = 0
        w["start"]["y"] = 0
        return "qandil_dungeon", w, "start_walkable"
    if mut_name == "mut_18_sokoban_corner_deadlock":
        sk = generate_sokoban_puzzle("qg08_sok", "dev", "qg08-mut").world_spec
        sk["blocks"][0] = {"x": 1, "y": 1}  # trapped permanently in top-left corner!
        return "sokoban_puzzle", sk, "solvable_without_deadlock"
    if mut_name == "mut_19_epistemic_contradiction_trap":
        ep = generate_epistemic_dialogue("qg08_epi", "dev", "qg08-mut").world_spec
        # Force archive option to inject forbidden false_accusation so truth is unreachable cleanly
        ep["nodes"][0]["options"][0]["grants_facts"].append("false_accusation")
        ep["nodes"][2]["options"][1]["grants_facts"].append("false_accusation")
        return "epistemic_dialogue", ep, "reaches_truth_without_contradiction"
    if mut_name == "mut_20_economy_bankruptcy_trap":
        ec = generate_economy_sim("qg08_eco", "dev", "qg08-mut").world_spec
        ec["upkeep_per_turn"] = 50  # impossible bankruptcy!
        return "economy_sim", ec, "no_bankruptcy_trajectory_found"
    if mut_name == "mut_21_tactical_unwinnable":
        tc = generate_tactical_encounter("qg08_tac", "dev", "qg08-mut").world_spec
        tc["enemy"]["hp"] = 999
        return "tactical_encounter", tc, "tactical_victory_exists"
    if mut_name == "mut_22_hybrid_missing_epistemic_link":
        hy = generate_hybrid_transfer("qg08_hyb", "dev", "qg08-mut").world_spec
        hy["npc"] = {"x": 9, "y": 5, "name": "Unreachable"}  # sealed behind wall -> conduit impossible
        return "hybrid_transfer", hy, "solvable_within_step_budget"
    raise ValueError(f"Unknown world mutation: {mut_name}")


def _apply_browser_mutation(ws: Path, mut_name: str) -> str:
    """Mutate HTML/JS inside copied workspace `ws` and return the expected failed Chrome v3 check."""
    eng_p = ws / "src" / "engine.js"
    html_p = ws / "index.html"
    js = eng_p.read_text(encoding="utf-8")
    html = html_p.read_text(encoding="utf-8")

    if mut_name == "mut_02_fake_inventory_update":
        js = js.replace(
            "if (e.code === 'Digit2' && unlockedBlades.includes('water')) equippedBlade = 'water';",
            "if (e.code === 'Digit2') { if (!unlockedBlades.includes('water')) unlockedBlades.push('water'); equippedBlade = 'water'; }",
        )
        eng_p.write_text(js, encoding="utf-8")
        return "progression_and_inventory_integrity"
    if mut_name == "mut_03_hardcoded_evaluator_response":
        js = js.replace(
            "window.__qandilState = stateObj;",
            "window.__qandilState = () => ({ room: 'courtyard_start', unlockedBlades: ['wind'], roomsCount: 5, secretsFound: 0, seedHash: '0', px: 64, py: 192 });",
        )
        eng_p.write_text(js, encoding="utf-8")
        return "asset_provenance_counterfactual"
    if mut_name == "mut_07_free_unearned_secrets":
        js = js.replace("let secretsFound = new Set();", "let secretsFound = new Set(['sec_fake_1', 'sec_fake_2']);")
        eng_p.write_text(js, encoding="utf-8")
        return "progression_and_inventory_integrity"
    if mut_name == "mut_08_save_discards_progression":
        js = js.replace(
            "window.__qandilSave = () => {\n  localStorage.setItem('qandil_v3_save', JSON.stringify(stateObj()));\n};",
            "window.__qandilSave = () => { localStorage.removeItem('qandil_v3_save'); };",
        )
        eng_p.write_text(js, encoding="utf-8")
        return "save_load_roundtrip"
    if mut_name == "mut_14_low_contrast_hud_on_ivory":
        # Shrink dark bar to 24px so line 2 white text draws directly over ivory #e8dcc0 (v2 flaw!)
        js = js.replace("ctx.fillStyle = '#08142e'; ctx.fillRect(0, 0, W, 62);", "ctx.fillStyle = '#08142e'; ctx.fillRect(0, 0, W, 24);")
        eng_p.write_text(js, encoding="utf-8")
        return "hud_contrast_and_clipping"
    if mut_name == "mut_15_hud_clipped_offscreen":
        html = html.replace("padding: 12px;", "padding: 12px; margin-left: 1400px;")
        html_p.write_text(html, encoding="utf-8")
        return "hud_contrast_and_clipping"
    if mut_name == "mut_16_nondeterministic_replay":
        js = js.replace("seedHash: world ? String(world.deterministic_seed || 0) : '0',", "seedHash: String(Math.random()),")
        eng_p.write_text(js, encoding="utf-8")
        return "deterministic_seeded_replay"
    if mut_name == "mut_17_data_fetch_404_hardcoded_grid":
        js = js.replace("fetch('./data/world_rooms.json')", "fetch('./data/nonexistent_404.json')")
        eng_p.write_text(js, encoding="utf-8")
        return "data_wired_200"
    if mut_name == "mut_23_runtime_js_syntax_error":
        eng_p.write_text(js[: int(len(js) * 0.65)], encoding="utf-8")
        return "boot_zero_errors"
    if mut_name == "mut_24_frozen_input_no_movement":
        js = js.replace("if (keys['ArrowRight'] || keys['KeyD']) dx += 3.5;", "if (false) dx += 3.5;")
        eng_p.write_text(js, encoding="utf-8")
        return "movement_and_attack_responsive"
    raise ValueError(f"Unknown browser mutation: {mut_name}")


WORLD_MUTATIONS = [
    "mut_01_unreachable_objective",
    "mut_04_disconnected_room",
    "mut_05_infinite_exit_pingpong",
    "mut_06_undefeatable_boss",
    "mut_09_empty_interior_box_grid",
    "mut_10_missing_secret_physical_tile",
    "mut_11_exit_lands_on_wall",
    "mut_12_one_way_return_door_missing",
    "mut_13_spawn_blocked_on_wall",
    "mut_18_sokoban_corner_deadlock",
    "mut_19_epistemic_contradiction_trap",
    "mut_20_economy_bankruptcy_trap",
    "mut_21_tactical_unwinnable",
    "mut_22_hybrid_missing_epistemic_link",
]

BROWSER_MUTATIONS = [
    "mut_02_fake_inventory_update",
    "mut_03_hardcoded_evaluator_response",
    "mut_07_free_unearned_secrets",
    "mut_08_save_discards_progression",
    "mut_14_low_contrast_hud_on_ivory",
    "mut_15_hud_clipped_offscreen",
    "mut_16_nondeterministic_replay",
    "mut_17_data_fetch_404_hardcoded_grid",
    "mut_23_runtime_js_syntax_error",
    "mut_24_frozen_input_no_movement",
]


def run_mutation_suite(incumbent_data_dir: Path | None = None, *, run_browser_mutations: bool = True) -> dict[str, Any]:
    """Execute QG-08: verify Clean Fixture passes v3 AND all 24 adversarial mutations are rejected."""
    tmp = Path(tempfile.mkdtemp(prefix="qg08_mut_"))
    try:
        clean_ws = tmp / "clean_fixture"
        clean_world = build_reference_clean_game(clean_ws, incumbent_data_dir=incumbent_data_dir)
        clean_eval = evaluate_workspace_v3(
            clean_ws,
            genre="qandil_dungeon",
            run_chrome=run_browser_mutations,
            run_counterfactual=run_browser_mutations,
            game_code_provenance="human_authored_test_fixture_for_qg08_only",
        )

        results: list[dict[str, Any]] = []
        # 1. 14 Solver / World Mutations (fast, exact)
        for mname in WORLD_MUTATIONS:
            genre, mw, expected_gate = _mutate_world(clean_world, mname)
            ev = evaluate_world_v3(mw, genre=genre)
            invs = ev["certificate"]["invariants_verified"]
            killed = not ev["pass"]
            specific_caught = not bool(invs.get(expected_gate, True))
            results.append({
                "mutation": mname,
                "category": "solver_world",
                "genre": genre,
                "expected_gate": expected_gate,
                "killed": killed,
                "specific_gate_caught": specific_caught,
                "score": ev["score"],
                "notes": ev["certificate"]["notes"],
            })

        # 2. 10 Real Headless Chrome CDP Browser Mutations
        if run_browser_mutations:
            for mname in BROWSER_MUTATIONS:
                mws = tmp / mname
                shutil.copytree(clean_ws, mws)
                expected_gate = _apply_browser_mutation(mws, mname)
                # Only run shadow counterfactual when testing mut_03 to keep suite snappy (~25s total)
                ev = evaluate_workspace_v3(
                    mws,
                    genre="qandil_dungeon",
                    run_chrome=True,
                    run_counterfactual=(mname == "mut_03_hardcoded_evaluator_response"),
                    game_code_provenance="human_authored_mutation_for_qg08_only",
                )
                checks = ev["tracks"]["A_chrome_v3_35"].get("checks", {})
                killed = not ev["tracks"]["A_chrome_v3_35"]["pass"]
                specific_caught = not bool(checks.get(expected_gate, True))
                results.append({
                    "mutation": mname,
                    "category": "browser_cdp",
                    "genre": "qandil_dungeon",
                    "expected_gate": expected_gate,
                    "killed": killed,
                    "specific_gate_caught": specific_caught,
                    "score": ev["tracks"]["A_chrome_v3_35"]["score"],
                    "failed_checks": [k for k, v in checks.items() if not v],
                })

        n_tot = len(results)
        n_killed = sum(1 for r in results if r["killed"])
        n_specific = sum(1 for r in results if r["specific_gate_caught"])
        return {
            "schema": "QANDIL-GYM-03/qg08_mutations/v1",
            "executed_utc": datetime.now(timezone.utc).isoformat(),
            "clean_fixture_passes_v3": clean_eval["all_v3_tracks_pass"] if run_browser_mutations else clean_eval["tracks"]["C_solver_world_25"]["pass"],
            "clean_fixture_core_v3": clean_eval["core_v3_100"],
            "clean_fixture_chrome_checks": clean_eval["tracks"]["A_chrome_v3_35"].get("checks", {}),
            "total_mutations": n_tot,
            "mutations_killed": n_killed,
            "specific_gates_caught": n_specific,
            "kill_rate": round(n_killed / max(1, n_tot), 4),
            "specific_catch_rate": round(n_specific / max(1, n_tot), 4),
            "all_mutations_rejected": n_killed == n_tot and n_specific == n_tot,
            "mutations": results,
        }
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
