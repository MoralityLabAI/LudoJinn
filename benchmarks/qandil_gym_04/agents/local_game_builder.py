"""Phase F: Fully Local Autonomous Game Construction Across All 6 Genres (Cloud Disabled, $0.00).

ZERO hand-written game code: every workspace evaluated starts empty (containing only the seeded
task world specification `data/world_rooms.json` and freshly local-agent-generated contracts)
and has `index.html` + `src/engine.js` 100% authored by local Ternary-Bonsai-2.5-27B (+ LudoJinn arm_6 LoRA)
with bounded Chrome CDP Evaluator v4 verifier feedback (`max_retries = 3`)!

Separates:
  - Generated-contract accuracy (Stage 1 JSON contracts generated & MicroSkill-repaired locally)
  - Complete-game Evaluator v4 Chrome CDP pass rate & score across all 6 genres.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
from typing import Any

from benchmarks.qandil_gym_03.agents.backends import LocalBonsaiBackend, verify_contract_task
from benchmarks.qandil_gym_03.agents.browser_e2e import extract_file_blocks
from benchmarks.qandil_gym_04.evaluator.evaluator_v4 import evaluate_workspace_v4
from benchmarks.qandil_gym_04.generators.fresh_suite import expand_qg04_contracts

SIX_GENRES: tuple[str, ...] = (
    "qandil_dungeon",
    "sokoban_puzzle",
    "epistemic_dialogue",
    "economy_sim",
    "tactical_encounter",
    "hybrid_transfer",
)

FILE_FMT = (
    "OUTPUT FORMAT (strict — raw file contents, NO markdown commentary outside blocks):\n"
    "=== FILE: <relative/path> ===\n"
    "<complete raw file contents>\n"
    "=== END FILE ===\n"
)


def _genre_mechanics_brief(genre: str) -> str:
    if genre == "qandil_dungeon":
        return (
            "Top-down 16x12 elemental action-adventure (`TILE=32`, full 512x384 canvas coverage — NEVER TILE=16!).\n"
            "Render every tile in `currentRoom.grid` (`#` wall, `.` ivory stone floor `#e8dcc0`, `C` cracked wall, `~` water, `D` gold door, `R` plate, `B` brazier, `F` seal) filling the FULL 512x384 canvas.\n"
            "Draw ONE solid 62px dark lapis HUD bar (`#08142e`, `0,0,512,62`) with `#f7e6b5` title (`y=20`) and `#ffffff` stats (`y=44`).\n"
            "Start with `unlockedBlades = ['wind']`, `secretsFound = new Set()`, `progressCount = 0`, `exitCooldown = 18` set in `loadRoom(id, tx, ty)`.\n"
            "Controls: WASD/Arrows move (`speed=4`), Hold Space charge aura + wide elemental slash projectile (`48x44px`), 1-4 switch ONLY unlocked blades, E interact/discover secret, S save, L load.\n"
            "Expose: `window.__qandilState()`, `window.__qandilSave()`, `window.__qandilLoad()`, `window.__qandilTestDoor(targetRoomId)`, and `window.__qandilProgressStep()` (discovers a secret & increments `secretsFound` and `progressCount`)."
        )
    if genre == "sokoban_puzzle":
        return (
            "Top-down Sokoban spatial crate-pushing puzzle filling the FULL 512x384 canvas (compute `TILE = Math.floor(Math.min(512/cols, (384-62)/rows))` and center the grid cleanly below the 62px `#08142e` dark lapis HUD!).\n"
            "Read `world.grid`, `world.start`, `world.blocks` (array of `{x,y}`), and rosette goals `'R'` in `world.grid` from `./data/world_rooms.json`. NEVER hardcode layout!\n"
            "Controls: WASD/Arrows move & push blocks (prevent pushing into walls `#` or another block), Space pulse highlight aura, R reset, S save, L load.\n"
            "Expose `window.__qandilState = () => ({ genre:'sokoban_puzzle', room: world.title, roomsCount:1, secretsFound: 0, progressCount, unlockedBlades:['wind'], exitCooldown:0, seedHash: String(world.deterministic_seed||0), px: player.x, py: player.y })`, "
            "`window.__qandilSave()`, `window.__qandilLoad()` (persists player, blocks & progressCount in localStorage), and `window.__qandilProgressStep()` (executes one valid push/goal progress step and increments `progressCount`)."
        )
    if genre == "epistemic_dialogue":
        return (
            "Interactive Epistemic Dialogue Adventure filling the FULL 512x384 canvas below a solid 62px `#08142e` dark lapis HUD.\n"
            "Read `world.nodes`, `world.required_facts`, `world.start_node`, `world.title` from `./data/world_rooms.json`. Render an illustrated courtyard scene with clickable/approachable scholar nodes, dialogue panel, and knowledge inventory.\n"
            "Controls: WASD/Arrows walk between scholars, Space talk/inspect (renders visible glow wave & dialogue box), S save, L load.\n"
            "Expose `window.__qandilState = () => ({ genre:'epistemic_dialogue', room: world.title, roomsCount:1, secretsFound: knownFacts.size, progressCount: knownFacts.size, unlockedBlades:['wind'], exitCooldown:0, seedHash: String(world.deterministic_seed||0), px: Math.round(player.x), py: Math.round(player.y) })`, "
            "`window.__qandilSave()`, `window.__qandilLoad()` (persists `knownFacts` & position), and `window.__qandilProgressStep()` (learns the next fact from `world.required_facts` into `knownFacts`)."
        )
    if genre == "economy_sim":
        return (
            "Caravan Spice & Lantern Economy Simulator filling the FULL 512x384 canvas below a solid 62px `#08142e` dark lapis HUD.\n"
            "Read `world.title`, `world.start_dinars`, `world.target_dinars`, `world.max_turns`, `world.actions` from `./data/world_rooms.json`. Render a rich bazaar stalls board, price ledger bars, and trader avatar.\n"
            "Controls: WASD/Arrows select stall/move trader, Space execute trade/advance turn (triggers visible gold trade flash), S save, L load.\n"
            "Expose `window.__qandilState = () => ({ genre:'economy_sim', room: world.title, roomsCount:1, secretsFound: 0, progressCount: tradesCompleted, unlockedBlades:['wind'], exitCooldown:0, seedHash: String(world.deterministic_seed||0), px: Math.round(player.x), py: Math.round(player.y), dinars })`, "
            "`window.__qandilSave()`, `window.__qandilLoad()` (persists `dinars`, `tradesCompleted`, `turn`, `px`, `py`), and `window.__qandilProgressStep()` (executes a valid trade & increments `tradesCompleted`)."
        )
    if genre == "tactical_encounter":
        return (
            "Turn-Based Tactical Boss Arena filling the FULL 512x384 canvas below a solid 62px `#08142e` dark lapis HUD.\n"
            "Read `world.title`, `world.grid_size`, `world.player`, `world.enemy`, `world.walls` from `./data/world_rooms.json`. Render tiled arena, hero & guardian sprites, HP/AP bars, and action cards.\n"
            "Controls: WASD/Arrows move tactical cursor/hero, Space strike/cast flame seal (renders bright strike slash & updates `enemyHp`), S save, L load.\n"
            "Expose `window.__qandilState = () => ({ genre:'tactical_encounter', room: world.title, roomsCount:1, secretsFound: 0, progressCount: turnsTaken, unlockedBlades:['wind'], exitCooldown:0, seedHash: String(world.deterministic_seed||0), px: Math.round(player.x), py: Math.round(player.y), enemyHp })`, "
            "`window.__qandilSave()`, `window.__qandilLoad()` (persists `enemyHp`, `turnsTaken`, `ap`, `px`, `py`), and `window.__qandilProgressStep()` (executes one valid tactical strike & increments `turnsTaken`)."
        )
    # hybrid_transfer
    return (
        "Hybrid Epistemic + Sokoban + Conduit Freeze Puzzle Adventure filling the FULL 512x384 canvas below a solid 62px `#08142e` dark lapis HUD.\n"
        "Read `world.grid`, `world.start`, `world.block`, `world.npc`, `world.title` from `./data/world_rooms.json`. Render the full scaled tiled dungeon room (`TILE` scaled to fill 512x322 playfield!), counterweight block, scholar NPC, conduit `~`, gate `G`, and sanctum `S`.\n"
        "Controls: WASD/Arrows move & push counterweight block, Space elemental water/wind pulse (visible glowing wave), E talk to scholar, S save, L load.\n"
        "Expose `window.__qandilState = () => ({ genre:'hybrid_transfer', room: world.title, roomsCount:2, secretsFound: hasCipher ? 1 : 0, progressCount, unlockedBlades:['wind'], exitCooldown:18, seedHash: String(world.deterministic_seed||0), px: Math.round(player.x), py: Math.round(player.y) })`, "
        "`window.__qandilSave()`, `window.__qandilLoad()` (persists `hasCipher`, `progressCount`, `block`, `px`, `py`), and `window.__qandilProgressStep()` (obtains cipher / activates plate & increments `progressCount`)."
    )


def build_local_game_for_genre(
    task: dict[str, Any],
    workspace: Path,
    screenshot_dir: Path,
    *,
    local_bonsai: LocalBonsaiBackend,
    incumbent_dungeon_data_dir: Path | None = None,
    microskill_repair_fn=None,
    max_retries: int = 3,
    playtest_mirror_dir: Path | None = None,
) -> dict[str, Any]:
    """Run a 100% FULLY LOCAL (cloud disabled!) game authoring & Chrome CDP v4 repair loop for one genre."""
    genre = task["genre"]
    workspace.mkdir(parents=True, exist_ok=True)
    (workspace / "data").mkdir(exist_ok=True)
    (workspace / "src").mkdir(exist_ok=True)
    (workspace / "data" / "world_rooms.json").write_text(json.dumps(task["world_spec"], indent=2) + "\n", encoding="utf-8")

    # Stage 1: Generate & verify local contracts for this task (record contract accuracy SEPARATELY!)
    contracts = expand_qg04_contracts(task)
    contract_results: list[dict[str, Any]] = []
    local_tokens_stage1 = 0
    for c in contracts:
        msgs = [
            {"role": "system", "content": "Output strictly valid JSON matching every constraint. No markdown commentary."},
            {"role": "user", "content": c["prompt_text"]},
        ]
        res = local_bonsai.chat(msgs, max_tokens=512, tag=f"qg04_pf_c_{c['case_id']}")
        local_tokens_stage1 += int(res.get("generated_tokens", 0))
        v0 = verify_contract_task(c["contract_kind"], c["spec"], res["text"])
        final_text = res["text"]
        final_v = v0
        repaired_by = "none"
        if not v0["passed"] and microskill_repair_fn is not None:
            rep_txt, rep_v = microskill_repair_fn(c, res["text"], v0)
            if rep_v["passed"]:
                final_text = rep_txt
                final_v = rep_v
                repaired_by = "local_microskill"
        contract_results.append({
            "case_id": c["case_id"],
            "contract_kind": c["contract_kind"],
            "initial_passed": v0["passed"],
            "final_passed": final_v["passed"],
            "repaired_by": repaired_by,
        })
        # Write verified sprite / encounter / balance_math assets into data/
        if final_v.get("obj") is not None:
            if c["contract_kind"] == "art_sprite":
                (workspace / "data" / "sprites.json").write_text(json.dumps({"sprites": [final_v["obj"]]}, indent=2) + "\n", encoding="utf-8")
            elif c["contract_kind"] == "balance_math":
                (workspace / "data" / "balance_math.json").write_text(json.dumps(final_v["obj"], indent=2) + "\n", encoding="utf-8")
            elif c["contract_kind"] == "encounter_sweepweave":
                (workspace / "data" / "encounters.json").write_text(json.dumps({"encounters": [final_v["obj"]]}, indent=2) + "\n", encoding="utf-8")

    # For qandil_dungeon full v2 contract directory compatibility (characters/humanities/sweepweave), copy only missing auxiliary schema files
    if genre == "qandil_dungeon" and incumbent_dungeon_data_dir is not None and incumbent_dungeon_data_dir.exists():
        for fn in ("sprites.json", "characters.json", "encounters.json", "encounters_contracts.json", "humanities.json", "balance_math.json", "debug_and_perf.json"):
            if not (workspace / "data" / fn).exists() and (incumbent_dungeon_data_dir / fn).exists():
                shutil.copy2(incumbent_dungeon_data_dir / fn, workspace / "data" / fn)
        sw_src = incumbent_dungeon_data_dir / "sweepweave"
        if sw_src.exists() and not (workspace / "data" / "sweepweave").exists():
            shutil.copytree(sw_src, workspace / "data" / "sweepweave", dirs_exist_ok=True)
    else:
        # Ensure minimal sprites.json / encounters.json exist if agent fetches them
        if not (workspace / "data" / "sprites.json").exists():
            (workspace / "data" / "sprites.json").write_text(json.dumps({"sprites": []}) + "\n", encoding="utf-8")
        if not (workspace / "data" / "encounters.json").exists():
            (workspace / "data" / "encounters.json").write_text(json.dumps({"encounters": []}) + "\n", encoding="utf-8")

    contract_acc = round(sum(1 for r in contract_results if r["final_passed"]) / max(1, len(contract_results)), 4)

    # Stage 2: 100% LOCAL Bonsai agent authors `index.html` + `src/engine.js`!
    local_tokens_stage2 = 0
    local_calls_stage2 = 0
    html_msgs = [
        {
            "role": "system",
            "content": (
                "Author a clean, responsive dark-lapis-and-gold HTML5 `index.html` (30-55 lines) with ZERO external CDNs.\n"
                "CRITICAL LAYOUT RULES:\n"
                "- `<meta name=\"viewport\" content=\"width=device-width, initial-scale=1.0\">`\n"
                "- CSS: `body { margin:0; background:#08142e; color:#f5ebd6; display:flex; flex-direction:column; align-items:center; padding:6px; box-sizing:border-box; }`\n"
                "- `canvas { border:2px solid #d4af37; display:block; max-width:calc(100vw - 24px); max-height:calc(100vh - 56px); height:auto; }`\n"
                "- Include `<canvas id=\"game\" width=\"512\" height=\"384\"></canvas>`, a compact 1-line controls caption, and `<script src=\"./src/engine.js\"></script>`.\n"
                + FILE_FMT + "Emit ONLY `=== FILE: index.html ===`."
            ),
        },
        {"role": "user", "content": f"Author `index.html` for {task['title']} (genre: {genre})."},
    ]
    rh = local_bonsai.chat(html_msgs, max_tokens=1024, tag=f"qg04_pf_html_{genre}_{task['root_id']}")
    local_calls_stage2 += 1
    local_tokens_stage2 += int(rh.get("generated_tokens", 0))
    for fb in extract_file_blocks(rh["text"], default_path="index.html"):
        if fb["path"].endswith("index.html"):
            (workspace / "index.html").write_text(fb["content"], encoding="utf-8")

    # Compact schema summary of world_spec (<=1100 chars) so prompt + 2200-token JS fits easily inside 4096-token GPU slot!
    ws = task["world_spec"]
    if genre == "qandil_dungeon":
        w_summary = {
            "start": ws.get("start"),
            "deterministic_seed": ws.get("deterministic_seed"),
            "num_rooms": len(ws.get("rooms", [])),
            "sample_room_0": {
                "id": ws["rooms"][0]["id"],
                "title": ws["rooms"][0].get("title"),
                "grid_dims": [len(ws["rooms"][0]["grid"]), len(ws["rooms"][0]["grid"][0])],
                "exits": ws["rooms"][0].get("exits", [])[:2],
            },
            "all_room_ids": [r["id"] for r in ws.get("rooms", [])],
        }
        world_preview = json.dumps(w_summary)
    else:
        world_preview = json.dumps(ws)[:1100]
    eng_sys = (
        "Author a complete, concise, zero-dependency vanilla JS `src/engine.js` (~130-190 lines, finishing cleanly with `=== END FILE ===` and ZERO syntax errors).\n"
        "MUST PASS ALL EVALUATOR v4 LIVE CHROME CDP CHECKS:\n"
        "1. Fetch `./data/world_rooms.json` via `fetch('./data/world_rooms.json').then(r => r.json())` and initialize dynamically from it (ZERO hardcoded room IDs or grids!).\n"
        "2. Zero `Math.random()` in physics/state (100% deterministic replay!).\n"
        "3. FULL 512x384 canvas coverage (`width=512, height=384`): draw bright textured playfield filling the ENTIRE area below `y=62` (NEVER quadrant-shrunk `TILE=16`!) with >=10 distinct colors.\n"
        "4. ONE solid dark lapis HUD bar `ctx.fillStyle='#08142e'; ctx.fillRect(0,0,512,62);` with `#f7e6b5` title (`y=20`) and `#ffffff` stats (`y=44`) so WCAG contrast >= 10:1.\n"
        "5. Smooth WASD/Arrows movement (moves player >= 20px in 300ms) AND Spacebar action (renders bright >=48x44px glowing wave/effect so pixel diff > 0.05).\n"
        "6. Complete `window.__qandilState()`, `window.__qandilSave()`, `window.__qandilLoad()` (persisting room AND intermediate `secretsFound`/`progressCount`), `window.__qandilProgressStep()`, and for multi-room dungeons `window.__qandilTestDoor(targetRoomId)` with `exitCooldown = 18` decremented each frame!\n\n"
        f"GENRE SPECIFICATION ({genre}):\n{_genre_mechanics_brief(genre)}\n\n"
        + FILE_FMT + "Emit ONLY `=== FILE: src/engine.js ===`."
    )
    eng_msgs = [
        {"role": "system", "content": eng_sys},
        {"role": "user", "content": f"Title: {task['title']}\nGenre: {genre}\nworld_rooms.json schema:\n{world_preview}"},
    ]

    best_ev: dict[str, Any] | None = None
    best_js = ""
    attempts: list[dict[str, Any]] = []

    for att in range(1, max_retries + 1):
        re_res = local_bonsai.chat(eng_msgs, max_tokens=2200, tag=f"qg04_pf_js_v2_{genre}_{task['root_id']}_a{att}")
        local_calls_stage2 += 1
        local_tokens_stage2 += int(re_res.get("generated_tokens", 0))
        blocks = extract_file_blocks(re_res["text"], default_path="src/engine.js")
        if not blocks and re_res.get("text", "").strip():
            # If model omitted fences/markers, still extract raw JS if it contains canvas/function
            raw_t = re_res["text"].strip()
            if "canvas" in raw_t or "function" in raw_t:
                blocks = [{"path": "src/engine.js", "content": raw_t + "\n"}]
        for fb in blocks:
            if fb["path"].endswith("engine.js"):
                (workspace / "src" / "engine.js").write_text(fb["content"], encoding="utf-8")
            elif fb["path"].endswith("index.html"):
                (workspace / "index.html").write_text(fb["content"], encoding="utf-8")

        ev = evaluate_workspace_v4(
            workspace,
            genre=genre,
            screenshot_dir=screenshot_dir,
            run_chrome=True,
            run_counterfactual=(genre in ("qandil_dungeon", "hybrid_transfer")),
            game_code_provenance="local_bonsai_agent_generated_cloud_disabled",
        )
        a_tr = ev["tracks"]["A_chrome_v4_45"]
        failed_chk = [k for k, v in a_tr.get("checks", {}).items() if not v]
        attempts.append({
            "attempt": att,
            "core_v4_100": ev["core_v4_100"],
            "all_v4_tracks_pass": ev["all_v4_tracks_pass"],
            "chrome_score_45": a_tr.get("score", 0.0),
            "failed_checks": failed_chk,
            "js_errors": a_tr.get("js_errors", []),
            "http_errors": a_tr.get("http_errors", []),
            "backend_error": re_res.get("error"),
            "local_gen_tokens": int(re_res.get("generated_tokens", 0)),
            "wall_s": float(re_res.get("wall_s", 0.0)),
        })
        print(
            f"  [Phase F Local {genre} att {att}] core_v4={ev['core_v4_100']}/100 pass={ev['all_v4_tracks_pass']} "
            f"A={a_tr.get('score')}/45 tok={re_res.get('generated_tokens',0)} wall={re_res.get('wall_s',0)}s "
            f"berr={re_res.get('error')} failed={failed_chk[:4]} errs={a_tr.get('js_errors', [])[:1]}",
            flush=True,
        )
        if best_ev is None or ev["core_v4_100"] >= best_ev["core_v4_100"]:
            best_ev = ev
            best_js = (workspace / "src" / "engine.js").read_text(encoding="utf-8") if (workspace / "src" / "engine.js").exists() else ""
        else:
            (workspace / "src" / "engine.js").write_text(best_js, encoding="utf-8")

        if ev["all_v4_tracks_pass"]:
            break

        # Bounded verifier-guided local repair feedback!
        eng_msgs = [
            {"role": "system", "content": eng_sys},
            {
                "role": "user",
                "content": json.dumps({
                    "repair_instruction": "Fix EVERY failed Evaluator v4 Chrome CDP check below and re-emit the complete `src/engine.js`.",
                    "failed_v4_checks": failed_chk,
                    "js_errors": a_tr.get("js_errors", []),
                    "http_errors": a_tr.get("http_errors", []),
                    "hud_metrics": a_tr.get("hud_metrics"),
                    "room_scaling_metrics": a_tr.get("room_scaling_metrics"),
                    "door_cooldown_details": a_tr.get("door_cooldown_details"),
                    "movement_pixel_diff": a_tr.get("movement_pixel_diff"),
                    "action_pixel_diff": a_tr.get("action_pixel_diff"),
                    "current_engine_js": best_js[:3600],
                }, indent=2),
            },
        ]

    # Mirror playable game into local playtest dashboard if requested
    play_url = None
    if playtest_mirror_dir is not None:
        mws = playtest_mirror_dir / f"qg04_{genre}" / "workspace"
        if mws.exists():
            shutil.rmtree(mws, ignore_errors=True)
        shutil.copytree(workspace, mws)
        play_url = f"http://127.0.0.1:18795/play/qg04_{genre}/index.html"

    return {
        "root_id": task["root_id"],
        "genre": genre,
        "title": task["title"],
        "cloud_disabled": True,
        "external_tokens": 0,
        "game_code_provenance": "local_bonsai_agent_generated_cloud_disabled",
        "stage1_generated_contract_accuracy": contract_acc,
        "stage1_contracts": contract_results,
        "stage1_local_gen_tokens": local_tokens_stage1,
        "stage2_complete_game_v4_pass": bool(best_ev and best_ev["all_v4_tracks_pass"]),
        "stage2_complete_game_v4_core_100": best_ev["core_v4_100"] if best_ev else 0.0,
        "stage2_local_calls": local_calls_stage2,
        "stage2_local_gen_tokens": local_tokens_stage2,
        "attempts": attempts,
        "playtest_url": play_url,
        "final_eval_v4": best_ev,
    }
