"""Phase F: Evaluator v4 Adversarial Mutation Suite — 32 Deliberately Broken Mutations
(24 inherited from v3 + 8 brand-new v4 runtime/layout/cooldown/save-intermediate/multi-genre mutations).

PROVENANCE: `build_v4_reference_fixture` creates a human-authored benchmark test fixture strictly for
calibrating Evaluator v4 and measuring mutation kill rates. It is NEVER scored as an agent arm;
all experimental game workspaces are 100% agent-authored!
"""
from __future__ import annotations

import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import tempfile
from typing import Any

from benchmarks.qandil_gym_03.evaluator.evaluator_v3 import evaluate_world_v3
from benchmarks.qandil_gym_03.evaluator.mutations import run_mutation_suite
from benchmarks.qandil_gym_03.generators.other_genres import (
    generate_economy_sim,
    generate_epistemic_dialogue,
    generate_sokoban_puzzle,
    generate_tactical_encounter,
)
from benchmarks.qandil_gym_03.generators.qandil_dungeon import generate_qandil_dungeon
from benchmarks.qandil_gym_04.evaluator.evaluator_v4 import evaluate_workspace_v4

_V4_FIXTURE_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Qandil v4 Calibration Fixture</title>
<style>
  body { margin: 0; background: #08142e; color: #f5ebd6; font-family: Georgia, serif; display: flex; flex-direction: column; align-items: center; padding: 8px; box-sizing: border-box; }
  canvas { border: 2px solid #d4af37; display: block; max-width: calc(100vw - 24px); max-height: calc(100vh - 24px); height: auto; }
</style>
</head>
<body>
<canvas id="game" width="512" height="384"></canvas>
<script src="./src/engine.js"></script>
</body>
</html>
"""

_V4_FIXTURE_JS = r"""(() => {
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
let progressCount = 0;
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
    genre: 'qandil_dungeon',
    room: currentRoom ? currentRoom.id : null,
    unlockedBlades: [...unlockedBlades],
    roomsCount: world && world.rooms ? world.rooms.length : 0,
    secretsFound: secretsFound.size,
    progressCount: progressCount,
    exitCooldown: exitCooldown,
    seedHash: world ? String(world.deterministic_seed || 0) : '0',
    px: Math.round(player.x),
    py: Math.round(player.y),
  };
}
window.__qandilState = stateObj;

window.__qandilSave = () => {
  localStorage.setItem('qandil_v4_save', JSON.stringify(stateObj()));
};
window.__qandilLoad = () => {
  const raw = localStorage.getItem('qandil_v4_save');
  if (!raw || !world) return;
  const s = JSON.parse(raw);
  const r = world.rooms.find(rm => rm.id === s.room);
  if (r) {
    currentRoom = r;
    player.x = s.px; player.y = s.py;
    unlockedBlades = [...s.unlockedBlades];
    secretsFound = new Set(Array.from({length: s.secretsFound}, (_, i) => 's' + i));
    progressCount = Number(s.progressCount || 0);
  }
};
window.__qandilTestDoor = (targetRoomId) => {
  if (!currentRoom) return { entered: null };
  const ex = (currentRoom.exits || []).find(e => e.targetRoom === targetRoomId);
  if (!ex) return { entered: null };
  loadRoom(ex.targetRoom, ex.targetX, ex.targetY);
  return { entered: currentRoom.id, exitCooldown };
};
window.__qandilProgressStep = () => {
  secretsFound.add('secret_' + (secretsFound.size + 1));
  progressCount += 1;
  return { secretsFound: secretsFound.size, progressCount };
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
  ctx.fillStyle = '#08142e'; ctx.fillRect(0, 0, W, 62);
  ctx.fillStyle = '#f7e6b5'; ctx.font = 'bold 13px Georgia';
  ctx.fillText(currentRoom.title || currentRoom.id, 10, 20);
  ctx.fillStyle = '#ffffff'; ctx.font = '12px Georgia';
  ctx.fillText(`HP ${player.hp}/100  MP ${player.mp}/60  Blade: ${equippedBlade}  Secrets: ${secretsFound.size}`, 10, 44);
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


def build_v4_reference_fixture(dst: Path, incumbent_data_dir: Path | None = None) -> dict[str, Any]:
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "src").mkdir(exist_ok=True)
    (dst / "data").mkdir(exist_ok=True)
    task = generate_qandil_dungeon("qg04_v4_fixture_clean", "dev", "qg04-v4-clean-fixture")
    (dst / "index.html").write_text(_V4_FIXTURE_HTML, encoding="utf-8")
    (dst / "src" / "engine.js").write_text(_V4_FIXTURE_JS, encoding="utf-8")
    (dst / "data" / "world_rooms.json").write_text(json.dumps(task.world_spec, indent=2) + "\n", encoding="utf-8")
    if incumbent_data_dir is not None and incumbent_data_dir.exists():
        for fn in (
            "sprites.json", "characters.json", "encounters.json",
            "encounters_contracts.json", "humanities.json", "balance_math.json", "debug_and_perf.json",
        ):
            sf = incumbent_data_dir / fn
            if sf.exists():
                shutil.copy2(sf, dst / "data" / fn)
        sw = incumbent_data_dir / "sweepweave"
        if sw.exists():
            shutil.copytree(sw, dst / "data" / "sweepweave", dirs_exist_ok=True)
    return task.world_spec


def run_v4_adversarial_mutation_suite(incumbent_data_dir: Path | None = None) -> dict[str, Any]:
    """Run ALL 32 adversarial mutations (24 inherited v3 + 8 new v4) against Evaluator v4!"""
    # 1. Run inherited 24 v3 mutations first (confirm 100% preserved kill-rate)
    v3_suite = run_mutation_suite(incumbent_data_dir=incumbent_data_dir, run_browser_mutations=True)

    tmp = Path(tempfile.mkdtemp(prefix="qg04_v4_muts_"))
    try:
        clean_dir = tmp / "clean_v4"
        build_v4_reference_fixture(clean_dir, incumbent_data_dir=incumbent_data_dir)
        clean_eval = evaluate_workspace_v4(
            clean_dir,
            genre="qandil_dungeon",
            run_chrome=True,
            run_counterfactual=True,
            game_code_provenance="human_authored_benchmark_fixture",
        )

        new_v4_results: list[dict[str, Any]] = []

        # 4 new Chrome CDP v4 runtime/layout/cooldown/save mutations
        def _run_ws_mut(mut_id: str, expected_check: str, patch_fn) -> None:
            mdir = tmp / mut_id
            shutil.copytree(clean_dir, mdir)
            patch_fn(mdir)
            ev = evaluate_workspace_v4(mdir, genre="qandil_dungeon", run_chrome=True, run_counterfactual=False, game_code_provenance="adversarial_mutation_fixture")
            a_chk = ev["tracks"]["A_chrome_v4_45"].get("checks", {})
            killed = (not ev["all_v4_tracks_pass"]) and (not a_chk.get(expected_check, True))
            new_v4_results.append({
                "mutation_id": mut_id,
                "category": "chrome_v4_runtime",
                "expected_failed_check": expected_check,
                "killed": bool(killed),
                "core_v4_100": ev["core_v4_100"],
                "failed_checks": [k for k, v in a_chk.items() if not v],
            })

        # mut_25: Quadrant-shrunk room (TILE=16 instead of 32 inside 512x384 -> catches QG-03 bug!)
        def _mut25(d: Path) -> None:
            js = (d / "src" / "engine.js").read_text(encoding="utf-8")
            js = js.replace("const TILE = 32,", "const TILE = 16,")
            js = js.replace("ctx.fillStyle = '#e8dcc0'; ctx.fillRect(0, 0, W, H);", "ctx.fillStyle = '#08142e'; ctx.fillRect(0, 0, W, H); ctx.fillStyle = '#e8dcc0'; ctx.fillRect(0, 62, 256, 130);")
            (d / "src" / "engine.js").write_text(js, encoding="utf-8")

        # mut_26: Exit cooldown missing -> immediate bounce-back / zero cooldown!
        def _mut26(d: Path) -> None:
            js = (d / "src" / "engine.js").read_text(encoding="utf-8")
            js = js.replace("exitCooldown = 18;", "exitCooldown = 0;")
            (d / "src" / "engine.js").write_text(js, encoding="utf-8")

        # mut_27: Save/load restores room ONLY, discarding intermediate secrets & progress!
        def _mut27(d: Path) -> None:
            js = (d / "src" / "engine.js").read_text(encoding="utf-8")
            js = js.replace("secretsFound = new Set(Array.from({length: s.secretsFound}, (_, i) => 's' + i));\n    progressCount = Number(s.progressCount || 0);", "secretsFound = new Set(); progressCount = 0;")
            (d / "src" / "engine.js").write_text(js, encoding="utf-8")

        # mut_28: Fixed oversized 1100px canvas overflowing responsive viewports!
        def _mut28(d: Path) -> None:
            ht = (d / "index.html").read_text(encoding="utf-8")
            ht = ht.replace('max-width: calc(100vw - 24px); max-height: calc(100vh - 24px); height: auto;', 'width: 1100px; height: 700px;')
            (d / "index.html").write_text(ht, encoding="utf-8")

        _run_ws_mut("mut_25_quadrant_shrunk_room_tile16", "visual_usability_and_room_scaling", _mut25)
        _run_ws_mut("mut_26_exit_cooldown_missing_zero", "live_return_door_cooldown", _mut26)
        _run_ws_mut("mut_27_save_discards_intermediate_objective", "save_load_after_intermediate_objective", _mut27)
        _run_ws_mut("mut_28_responsive_viewport_overflow", "responsive_viewport_layout", _mut28)

        # 4 new multi-genre world/mechanics adversarial mutations!
        # mut_29: Sokoban block trapped in solid wall corner (1,1) where no rosette sits!
        soko = generate_sokoban_puzzle("mut29", "dev", "mut29-seed")
        sw = copy.deepcopy(soko.world_spec)
        sw["blocks"] = [{"x": 1, "y": 1}]
        ev29 = evaluate_world_v3(sw, "sokoban_puzzle")
        new_v4_results.append({"mutation_id": "mut_29_sokoban_corner_deadlock", "category": "genre_sokoban", "expected_failed_check": "sokoban_solvable", "killed": not ev29["pass"], "notes": ev29["certificate"]["notes"]})

        # mut_30: Epistemic dialogue gate requires an unreachable secret fact!
        epi = generate_epistemic_dialogue("mut30", "dev", "mut30-seed")
        ew = copy.deepcopy(epi.world_spec)
        ew["required_facts"] = ["nonexistent_unobtainable_cipher"]
        ev30 = evaluate_world_v3(ew, "epistemic_dialogue")
        new_v4_results.append({"mutation_id": "mut_30_epistemic_unobtainable_clue", "category": "genre_epistemic", "expected_failed_check": "epistemic_solvable", "killed": not ev30["pass"], "notes": ev30["certificate"]["notes"]})

        # mut_31: Economy sim impossible wealth goal under horizon
        eco = generate_economy_sim("mut31", "dev", "mut31-seed")
        ecw = copy.deepcopy(eco.world_spec)
        ecw["target_dinars"] = 999999
        ev31 = evaluate_world_v3(ecw, "economy_sim")
        new_v4_results.append({"mutation_id": "mut_31_economy_impossible_target", "category": "genre_economy", "expected_failed_check": "economy_solvable", "killed": not ev31["pass"], "notes": ev31["certificate"]["notes"]})

        # mut_32: Tactical encounter boss HP exceeds max damage ceiling over horizon
        tac = generate_tactical_encounter("mut32", "dev", "mut32-seed")
        tw = copy.deepcopy(tac.world_spec)
        tw["enemy"]["hp"] = 9999
        ev32 = evaluate_world_v3(tw, "tactical_encounter")
        new_v4_results.append({"mutation_id": "mut_32_tactical_impossible_boss_hp", "category": "genre_tactical", "expected_failed_check": "tactical_solvable", "killed": not ev32["pass"], "notes": ev32["certificate"]["notes"]})

        v3_killed = int(v3_suite["mutations_killed"])
        v3_total = int(v3_suite["total_mutations"])
        v4_killed = sum(1 for r in new_v4_results if r["killed"])
        v4_total = len(new_v4_results)
        tot_killed = v3_killed + v4_killed
        tot_muts = v3_total + v4_total

        return {
            "schema": "QANDIL-GYM-04/evaluator_v4_mutations/v1",
            "executed_utc": datetime.now(timezone.utc).isoformat(),
            "clean_v4_fixture_pass": clean_eval["all_v4_tracks_pass"],
            "clean_v4_fixture_core_100": clean_eval["core_v4_100"],
            "clean_v4_fixture_checks": clean_eval["tracks"]["A_chrome_v4_45"]["checks"],
            "clean_v4_room_scaling": clean_eval["tracks"]["A_chrome_v4_45"]["room_scaling_metrics"],
            "inherited_v3_mutations_killed": f"{v3_killed}/{v3_total}",
            "new_v4_mutations_killed": f"{v4_killed}/{v4_total}",
            "total_mutations_killed": tot_killed,
            "total_mutations": tot_muts,
            "overall_kill_rate": round(tot_killed / max(1, tot_muts), 4),
            "new_v4_mutation_details": new_v4_results,
        }
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
