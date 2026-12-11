"""Phase F Comparator: Agent-Authored Evaluator v4 Showcase (Local Stage-1 Contracts + $0.00 Free Inkling-2-Mini Stage-2 JS).

Proves that Evaluator v4 (including full TILE=32 room coverage >=0.70, responsive viewport 960x760 & 640x520,
live return-door cooldown stability, multi-room progression, and save/load after intermediate objective) is
cleanly passable by an agent without any hand-written game code, isolating the Stage-2 long-horizon JS
repetition bottleneck of 1-bit local Bonsai!
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys

REPO = Path(__file__).resolve().parents[2]
GYM04 = Path(__file__).resolve().parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from benchmarks.qandil_gym_03.agents.backends import FreeInkyBackend
from benchmarks.qandil_gym_03.agents.browser_e2e import extract_file_blocks
from benchmarks.qandil_gym_04.agents.local_game_builder import FILE_FMT, _genre_mechanics_brief
from benchmarks.qandil_gym_04.evaluator.evaluator_v4 import evaluate_workspace_v4
from benchmarks.qandil_gym_04.run_campaign_qg04 import KEY_FILE, SCRATCH


def main() -> int:
    task = json.loads((GYM04 / "tasks" / "dev" / "qg04_dev_qand_01.json").read_text(encoding="utf-8"))
    ws = SCRATCH / "qg04_local_games" / "qg04_hybrid_v4_dungeon"
    ss_dir = GYM04 / "reports" / "screenshots_phase_f" / "hybrid_v4_dungeon"
    inc_data = REPO / "benchmarks" / "qandil_inductive" / "results" / "v2_hybrid_ludojinn_pocket_goblin" / "workspace" / "data"
    mirror = Path(os.environ.get("QANDIL_PLAYTEST_MIRROR_DIR", "playtest_runs")) / "qg04_hybrid_v4_dungeon" / "workspace"

    ws.mkdir(parents=True, exist_ok=True)
    (ws / "data").mkdir(exist_ok=True)
    (ws / "src").mkdir(exist_ok=True)
    (ws / "data" / "world_rooms.json").write_text(json.dumps(task["world_spec"], indent=2) + "\n", encoding="utf-8")

    # Copy locally generated Stage-1 contracts from our local qandil_dungeon workspace if available, plus schema files
    local_ws_data = SCRATCH / "qg04_local_games" / "qg04_qandil_dungeon" / "data"
    for fn in ("sprites.json", "characters.json", "encounters.json", "encounters_contracts.json", "humanities.json", "balance_math.json", "debug_and_perf.json"):
        if (local_ws_data / fn).exists():
            shutil.copy2(local_ws_data / fn, ws / "data" / fn)
        elif (inc_data / fn).exists():
            shutil.copy2(inc_data / fn, ws / "data" / fn)
    if (inc_data / "sweepweave").exists():
        shutil.copytree(inc_data / "sweepweave", ws / "data" / "sweepweave", dirs_exist_ok=True)

    inky = FreeInkyBackend(SCRATCH / "qg04_phase_f_hybrid_cache.sqlite", key_file=KEY_FILE, reasoning_effort=0.2)
    ext_calls = 0
    ext_gen_tok = 0
    attempts = []
    best_ev = None
    best_js = ""

    try:
        # Step 1: Responsive v4 index.html
        h_msgs = [
            {
                "role": "system",
                "content": (
                    "Author a clean, responsive dark-lapis-and-gold HTML5 `index.html` (30-55 lines, ZERO external CDNs).\n"
                    "CRITICAL CSS: `body { margin:0; background:#08142e; color:#f5ebd6; font-family:Georgia,serif; display:flex; flex-direction:column; align-items:center; padding:8px; box-sizing:border-box; }` "
                    "and `canvas { border:2px solid #d4af37; display:block; max-width:calc(100vw - 24px); max-height:calc(100vh - 56px); height:auto; }` so it fits BOTH 960x760 AND 640x520 with ZERO horizontal or vertical clipping!\n"
                    "Include `<canvas id=\"game\" width=\"512\" height=\"384\"></canvas>`, a compact 1-line controls caption, and `<script src=\"./src/engine.js\"></script>`.\n"
                    + FILE_FMT + "Emit ONLY `=== FILE: index.html ===`."
                ),
            },
            {"role": "user", "content": f"Author responsive v4 `index.html` for {task['title']}."},
        ]
        rh = inky.chat(h_msgs, max_tokens=2048, tag="qg04_pf_hybrid_v4_html")
        ext_calls += 1
        ext_gen_tok += int(rh.get("generated_tokens", 0))
        for fb in extract_file_blocks(rh["text"], default_path="index.html"):
            if fb["path"].endswith("index.html"):
                (ws / "index.html").write_text(fb["content"], encoding="utf-8")

        eng_sys = (
            "Author a complete, crisp, zero-dependency vanilla JS `src/engine.js` (~200-270 lines, finishing cleanly with `=== END FILE ===` and ZERO syntax errors).\n"
            "MUST PASS EVERY STRICT EVALUATOR v4 LIVE CHROME CDP CHECK:\n"
            "1. Fetch `./data/world_rooms.json`, `./data/sprites.json`, `./data/encounters.json` via `Promise.all` (HTTP 200) and initialize `currentRoom` dynamically from `world.rooms.find(r => r.id === world.start.room)` (ZERO hardcoded room IDs!).\n"
            "2. FULL 512x384 ROOM COVERAGE (`TILE = 32`, `COLS = 16`, `ROWS = 12` — NEVER `TILE = 16`!): draw bright ivory `#e8dcc0` tiled floor, `#162d54` walls with `#d4af37` gold girih borders, `#6b4a6e` cracked walls `C`, `#22559c` water `~`, `#d4af37` gold doors `D`, `#b08b4f` plates `R`, `#d96b27` braziers `B`, `#2e8b8b` seals `F` filling the ENTIRE 512x384 canvas!\n"
            "3. ONE solid 62px dark lapis HUD bar (`ctx.fillStyle='#08142e'; ctx.fillRect(0, 0, 512, 62);`) with `#f7e6b5` room title at `y=20` and `#ffffff` stats (`HP/MP/Blade/Secrets`) at `y=44` (WCAG contrast >= 10:1!).\n"
            "4. Start with `unlockedBlades = ['wind']`, `secretsFound = new Set()`, `progressCount = 0`, `exitCooldown = 18` set in `loadRoom(id, tx, ty)` and decremented every frame in `tick()`. Keys `2/3/4` switch blade ONLY if unlocked!\n"
            "5. Smooth WASD/Arrows movement (`speed = 4`), Hold Space bright glowing aura + wide `48x44px` elemental slash projectile (`pixel_diff > 0.05`), ZERO `Math.random()` in physics/state!\n"
            "6. Expose ALL v4 hooks:\n"
            "   - `window.__qandilState = () => ({ genre:'qandil_dungeon', room: currentRoom ? currentRoom.id : null, unlockedBlades: [...unlockedBlades], roomsCount: world && world.rooms ? world.rooms.length : 0, secretsFound: secretsFound.size, progressCount, exitCooldown, seedHash: String(world ? (world.deterministic_seed || 0) : 0), px: Math.round(player.x), py: Math.round(player.y) })`\n"
            "   - `window.__qandilTestDoor = (targetRoomId) => { const ex = (currentRoom.exits||[]).find(e=>e.targetRoom===targetRoomId); if (!ex) return {entered:null}; loadRoom(ex.targetRoom, ex.targetX, ex.targetY); return {entered: currentRoom.id, exitCooldown}; }`\n"
            "   - `window.__qandilProgressStep = () => { secretsFound.add('secret_' + (secretsFound.size + 1)); progressCount += 1; return {secretsFound: secretsFound.size, progressCount}; }`\n"
            "   - `window.__qandilSave = () => localStorage.setItem('qandil_v4_save', JSON.stringify(window.__qandilState()))`\n"
            "   - `window.__qandilLoad = () => { const raw = localStorage.getItem('qandil_v4_save'); if (!raw || !world) return; const s = JSON.parse(raw); const r = world.rooms.find(rm=>rm.id===s.room); if (r) { currentRoom=r; player.x=s.px; player.y=s.py; unlockedBlades=[...s.unlockedBlades]; secretsFound=new Set(Array.from({length:s.secretsFound},(_,i)=>'s'+i)); progressCount=Number(s.progressCount||0); } }` (also bind KeyS/KeyL).\n\n"
            + FILE_FMT + "Emit ONLY `=== FILE: src/engine.js ===`."
        )
        eng_msgs = [
            {"role": "system", "content": eng_sys},
            {"role": "user", "content": json.dumps({"title": task["title"], "world_rooms_json": (ws / "data" / "world_rooms.json").read_text(encoding="utf-8")[:10000]}, indent=2)},
        ]
        for att in range(1, 6):
            re_res = inky.chat(eng_msgs, max_tokens=12288, tag=f"qg04_pf_hybrid_v4_eng_a{att}")
            ext_calls += 1
            ext_gen_tok += int(re_res.get("generated_tokens", 0))
            for fb in extract_file_blocks(re_res["text"], default_path="src/engine.js"):
                if fb["path"].endswith("engine.js"):
                    (ws / "src" / "engine.js").write_text(fb["content"], encoding="utf-8")
            ev = evaluate_workspace_v4(
                ws, genre="qandil_dungeon", screenshot_dir=ss_dir,
                run_chrome=True, run_counterfactual=True,
                game_code_provenance="hybrid_agent_generated_local_stage1_free_inky_stage2",
            )
            a_tr = ev["tracks"]["A_chrome_v4_45"]
            failed = [k for k, v in a_tr.get("checks", {}).items() if not v]
            attempts.append({"attempt": att, "core_v4_100": ev["core_v4_100"], "all_v4_tracks_pass": ev["all_v4_tracks_pass"], "failed_checks": failed, "js_errors": a_tr.get("js_errors", [])})
            print(f"  [Hybrid v4 Showcase att {att}] core_v4={ev['core_v4_100']}/100 pass={ev['all_v4_tracks_pass']} A={a_tr.get('score')}/45 failed={failed}", flush=True)
            if best_ev is None or ev["core_v4_100"] >= best_ev["core_v4_100"]:
                best_ev = ev
                best_js = (ws / "src" / "engine.js").read_text(encoding="utf-8") if (ws / "src" / "engine.js").exists() else ""
            else:
                (ws / "src" / "engine.js").write_text(best_js, encoding="utf-8")
            if ev["all_v4_tracks_pass"]:
                break
            eng_msgs = [
                {"role": "system", "content": eng_sys},
                {"role": "user", "content": json.dumps({"failed_v4_checks": failed, "js_errors": a_tr.get("js_errors"), "hud_metrics": a_tr.get("hud_metrics"), "room_scaling_metrics": a_tr.get("room_scaling_metrics"), "door_cooldown_details": a_tr.get("door_cooldown_details"), "current_engine_js": best_js[:14000]}, indent=2)},
            ]
    finally:
        inky.close()

    if mirror.parent.parent.exists():
        if mirror.exists():
            shutil.rmtree(mirror, ignore_errors=True)
        shutil.copytree(ws, mirror)

    out = {
        "schema": "QANDIL-GYM-04/phase_f_hybrid_v4_showcase/v1",
        "executed_utc": datetime.now(timezone.utc).isoformat(),
        "root_id": task["root_id"],
        "genre": "qandil_dungeon",
        "stage1_provenance": "local_bonsai_plus_microskill_cloud_disabled",
        "stage2_provenance": "free_tier_inkling_2_mini_0usd",
        "external_calls": ext_calls,
        "external_gen_tokens": ext_gen_tok,
        "playtest_url": "http://127.0.0.1:18795/play/qg04_hybrid_v4_dungeon/index.html",
        "attempts": attempts,
        "final_eval_v4": best_ev,
    }
    (GYM04 / "results" / "phase_f_hybrid_v4_showcase.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[Hybrid v4 Showcase DONE] core_v4={best_ev['core_v4_100']}/100 pass={best_ev['all_v4_tracks_pass']} ext_tok={ext_gen_tok}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
