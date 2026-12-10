"""Zero-GPU Stage 2 v2-Wired Game Authoring Loop (Free-Tier Inkling-2-Mini + Real MCP stdio + v2 Chrome CDP).

Runs cleanly with 0 MiB GPU VRAM (unaffected by laptop EC 15W power caps or external GPU jobs)
and $0.00 incremental paid spend (`thinkingmachines/Inkling-2-Mini:peft:65536:free`), on top of
Stage 1's already-verified 36.0/36.0 LudoJinn arm_6 + AMD XDNA2 NPU Track B contracts!

Every file write and real headless Chrome CDP v2 evaluation executes through our MCP 2025-06-18
stdio server (`benchmark/goose_bench_mcp.py`), capturing complete agent trace logs:
  - `traces/inky-free-wire.jsonl` (every provider request/response + tokens + latency)
  - `traces/mcp_trace.jsonl`      (every MCP tool call & v2 benchmark verifier receipt)
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

BENCH_ROOT = Path(r"<BENCH_ROOT>")
RUN_DIR = BENCH_ROOT / "runs" / "v2_hybrid_ludojinn_pocket_goblin"
WS = RUN_DIR / "workspace"
TRACES = RUN_DIR / "traces"
BENCH_MCP = BENCH_ROOT / "benchmark" / "goose_bench_mcp.py"
STATUS_JSON = BENCH_ROOT / "live_status.json"

sys.path.insert(0, str(BENCH_ROOT / "orchestrator"))
from inductive_runner import FreeInkyClient, extract_model_files, read_skill
from simultaneous_goose_bench import commit_workspace_if_dirty, write_comparison_summary


class StdioMCPClient:
    """Real MCP 2025-06-18 JSON-RPC client talking to `benchmark/goose_bench_mcp.py`."""

    def __init__(self, workspace: Path, run_dir: Path, arm_name: str, mode: str, trace_log: Path):
        self.proc = subprocess.Popen(
            [
                sys.executable, "-u", str(BENCH_MCP),
                "--workspace", str(workspace),
                "--run-dir", str(run_dir),
                "--arm-name", arm_name,
                "--mode", mode,
                "--trace-log", str(trace_log),
            ],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8",
        )
        self._id = 0
        self.request("initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "v2-mcp-driver", "version": "2.0"}})
        self.notify("notifications/initialized", {})

    def notify(self, method: str, params: dict):
        self.proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": method, "params": params}) + "\n")
        self.proc.stdin.flush()

    def request(self, method: str, params: dict) -> dict:
        self._id += 1
        rid = self._id
        self.proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": rid, "method": method, "params": params}) + "\n")
        self.proc.stdin.flush()
        for line in self.proc.stdout:
            msg = json.loads(line)
            if msg.get("id") == rid:
                if "error" in msg:
                    raise RuntimeError(f"MCP error: {msg['error']}")
                return msg["result"]
        raise RuntimeError("MCP server closed stdout")

    def call_tool(self, name: str, arguments: dict) -> dict:
        res = self.request("tools/call", {"name": name, "arguments": arguments})
        txt = res["content"][0]["text"]
        return json.loads(txt)

    def close(self):
        try:
            self.proc.stdin.close()
        except Exception:
            pass
        self.proc.terminate()
        try:
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


def log_wire(wire_path: Path, step: str, messages: list[dict], res: dict, extracted_paths: list[str]):
    wire_path.parent.mkdir(parents=True, exist_ok=True)
    with wire_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({
            "ts": datetime.now(timezone.utc).isoformat(),
            "step": step,
            "prompt_tokens": res.get("prompt_tokens"),
            "generated_tokens": res.get("generated_tokens"),
            "wall_s": res.get("wall_s"),
            "cached": res.get("cached", False),
            "extracted_paths": extracted_paths,
            "user_excerpt": messages[-1]["content"][:600],
            "response_excerpt": (res.get("text") or "")[:1000],
        }, ensure_ascii=False) + "\n")


def set_status(phase: str, score: float | None = None):
    STATUS_JSON.write_text(json.dumps({
        "mode": "v2_hybrid_ludojinn_mcp_zero_gpu",
        "phase": phase,
        "core_100": score,
        "updated_utc": datetime.now(timezone.utc).isoformat(),
    }, indent=2) + "\n", encoding="utf-8")


import os
import stat


def snapshot_workspace(ws: Path) -> dict[str, bytes]:
    snap: dict[str, bytes] = {}
    for p in ws.rglob("*"):
        if p.is_file() and ".git" not in p.parts:
            snap[p.relative_to(ws).as_posix()] = p.read_bytes()
    return snap


def restore_workspace(ws: Path, snap: dict[str, bytes]):
    for p in list(ws.rglob("*")):
        if p.is_file() and ".git" not in p.parts:
            rel = p.relative_to(ws).as_posix()
            if rel not in snap:
                p.unlink(missing_ok=True)
    for rel, raw in snap.items():
        dst = ws / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(raw)


def force_rmtree(path: Path):
    if not path.exists():
        return
    def _onexc(func, p, _exc):
        try:
            os.chmod(p, stat.S_IWRITE)
            func(p)
        except Exception:
            pass
    shutil.rmtree(path, onexc=_onexc)


def main():
    TRACES.mkdir(parents=True, exist_ok=True)
    force_rmtree(RUN_DIR / "_v2_s2_best_ws")
    wire_log = TRACES / "inky-free-wire.jsonl"
    mcp_log = TRACES / "mcp_trace.jsonl"
    arm_name = "v2_hybrid_ludojinn_pocket_goblin"
    mode = "v2 Hybrid: LudoJinn arm_6 + XDNA2 NPU (36/36) + Zero-GPU Free Inky MCP"

    icli = FreeInkyClient()
    mcp = StdioMCPClient(WS, RUN_DIR, arm_name, mode, mcp_log)
    file_fmt = (
        "OUTPUT FORMAT (strict — raw file contents, NO JSON escaping needed):\n"
        "HYPOTHESIS: <one concise sentence>\n"
        "=== FILE: <relative/path> ===\n"
        "<complete raw file contents>\n"
        "=== END FILE ===\n"
    )

    try:
        # Read existing Stage 1 verified contracts so Stage 2 wires directly to real sprite/encounter IDs!
        sprites_txt = (WS / "data" / "sprites.json").read_text(encoding="utf-8") if (WS / "data" / "sprites.json").exists() else "{}"
        enc_txt = (WS / "data" / "encounters.json").read_text(encoding="utf-8") if (WS / "data" / "encounters.json").exists() else "{}"

        # -------------------------------------------------------------------
        # STEP A: Author v2-Strict `data/world_rooms.json` (Interior Geometry + Secret Tiles!)
        # -------------------------------------------------------------------
        ev = mcp.call_tool("run_benchmark", {})
        print(f"[v2 Stage 2 Start] core={ev['core_benchmark_100']}/100 scores={ev['scores']}", flush=True)

        if not ev.get("world_pass"):
            set_status("step_A_world_rooms_v2", ev["core_benchmark_100"])
            world_sys = (
                f"{read_skill('crystalis_action_rpg')}\n\n{read_skill('zelda_secrets_craft')}\n\n"
                f"{read_skill('islamic_golden_age_themes')}\n\n"
                "Author COMPLETE, VALID JSON `data/world_rooms.json` passing EVERY v2 strict benchmark invariant:\n"
                "1. EXACT SCHEMA: `{\"title\": \"...\", \"start\": {\"room\": \"courtyard_astrolabe\", \"x\": 2, \"y\": 6}, \"rooms\": [ {\"id\": \"courtyard_astrolabe\", \"title\": \"...\", \"palette\": \"...\", \"grid\": [12 strings of length 16], \"exits\": [...], \"secrets\": [...], \"enemies\": [...], \"chests\": [...], \"npcs\": [...], \"braziers\": [...], \"blocks\": [...] }, ... ]}` — NOTE: `rooms` MUST BE A JSON ARRAY OF 5 ROOM OBJECTS, AND EACH `grid` MUST BE 12 ROWS x 16 COLUMNS!\n"
                "2. 5 interconnected rooms: `courtyard_astrolabe`, `date_palm_oasis`, `sanctum_east_wind`, `qanat_aqueduct`, `lantern_cloister`.\n"
                "3. `start`: `{\"room\": \"courtyard_astrolabe\", \"x\": 2, \"y\": 6}` (row 6, col 2 MUST be `.`!).\n"
                "4. NON-EMPTY INTERIOR TILE GEOMETRY: Every room MUST have rich interior architecture — pillars `#`, water basins `~`, doorways `D`, cracked walls `C`, braziers `B`, rosettes `R`, illusion walls `F` (average >= 10 non-`.` interior tiles per room excluding outer `#` border!).\n"
                "5. STRICT SECRET-TILE MATCHING (v2 gate!): Every declared secret MUST place its physical tile inside THAT room's `grid`:\n"
                "   - `cracked_wall` -> MUST contain `C` in grid\n"
                "   - `ice_bridge` -> MUST contain `~` water tiles in grid\n"
                "   - `brazier_puzzle` -> MUST contain `B` tiles in grid AND `braziers` array\n"
                "   - `push_rosette` -> MUST contain `R` tile in grid AND `blocks` array\n"
                "   - `illusion_wall` -> MUST contain `F` tile in grid\n"
                "   Include at least 5 secrets total (at least 3 requiring non-wind blades like `water`, `flame`, `resonance`)!\n"
                "6. EVERY exit `{x, y, targetRoom, targetX, targetY}` MUST land on `.` or `D` in `targetRoom` (`0 <= targetY < 12`, `0 <= targetX < 16`, NEVER `#`, `~`, `C`, or `G`!), and exits must be bidirectional so all 5 rooms are reachable.\n"
                "7. PROGRESSION CHAIN (4 blades + >=2 bosses):\n"
                "   - Player starts with `wind` blade.\n"
                "   - Boss #1 (`boss: true`, `immuneTo: []`, `rewardBlade: \"water\"`) in `sanctum_east_wind` awards `water`.\n"
                "   - Hidden chest (`hidden: true`, `revealFlag: \"flag_ice_bridge\"`, `rewardBlade: \"flame\"`) in `qanat_aqueduct` revealed by `ice_bridge` secret (`requiresBlade: \"water\"`, `flag: \"flag_ice_bridge\"`).\n"
                "   - Boss #2 (`boss: true`, `immuneTo: [\"wind\"]`, `rewardBlade: \"resonance\"`) in `lantern_cloister` (plus `brazier_puzzle` secret with `requiresBlade: \"flame\"` and `illusion_wall` secret with `requiresBlade: \"resonance\"`!).\n"
                "8. Place NPC `Maryam al-Asturlabi` (`encounterId: \"enc_maryam\"`, `sprite: \"player_wayfarer\"`) in `courtyard_astrolabe`!\n"
                "Keep JSON compact (no bloated prose) so the entire file finishes cleanly with `=== END FILE ===`!\n\n"
                + file_fmt + "Emit ONLY `=== FILE: data/world_rooms.json ===`."
            )
            world_msgs = [
                {"role": "system", "content": world_sys},
                {"role": "user", "content": json.dumps({"existing_encounters": json.loads(enc_txt), "existing_sprites": list(json.loads(sprites_txt).keys()), "current_diagnostics": ev["next_actions"]}, indent=2)},
            ]
            for att in range(1, 5):
                res = icli.chat("base", world_msgs, max_tokens=14336, cache_tag=f"v2_s2b_world_a{att}")
                _, files = extract_model_files(res["text"], default_path="data/world_rooms.json")
                log_wire(wire_log, f"world_att_{att}", world_msgs, res, [f["path"] for f in files])
                for f in files:
                    if f["path"] == "data/world_rooms.json":
                        mcp.call_tool("write_file", {"path": f["path"], "content": f["content"]})
                ev = mcp.call_tool("run_benchmark", {})
                print(f"  [World att {att}] core={ev['core_benchmark_100']}/100 C={ev['scores']['C_world_secrets_24']}/24 world_pass={ev['world_pass']} tok={res['generated_tokens']}", flush=True)
                if ev.get("world_pass"):
                    commit_workspace_if_dirty(WS, f"v2 Stage 2: Verified 24/24 interior-tile world_rooms.json (att {att})")
                    break
                cur_w = (WS / "data" / "world_rooms.json").read_text(encoding="utf-8") if (WS / "data" / "world_rooms.json").exists() else ""
                world_msgs = [
                    world_msgs[0],
                    {"role": "user", "content": json.dumps({"repair_world_issues": ev["next_actions"], "current_world_rooms_json": cur_w[:12000]}, indent=2)},
                ]

        # -------------------------------------------------------------------
        # STEP B: Author v2-Wired `index.html` + `src/engine.js` (Fetching ALL 3 data/*.json + Multi-Room + Sprites + SweepWeave + Wind-Only Progression!)
        # -------------------------------------------------------------------
        world_preview = (WS / "data" / "world_rooms.json").read_text(encoding="utf-8")[:14000]
        set_status("step_B_wired_engine_v2", ev["core_benchmark_100"])

        # Step B1: Clean minimal `index.html` first (tiny, zero truncation risk!)
        if not (WS / "index.html").exists():
            html_msgs = [
                {
                    "role": "system",
                    "content": (
                        "Author a crisp, dark-lapis-and-gold Islamic Golden Age `index.html` (40-75 lines) hosting `<canvas id=\"game\" width=\"512\" height=\"384\"></canvas>`, "
                        "a clean title header, compact controls bar (WASD/Arrows move · Hold SPACE charge Lv1-Lv3 blade · 1-4 switch unlocked blades · E interact/SweepWeave · M minimap), "
                        "a SweepWeave dialogue modal container (`#dialogue-box`), and `<script src=\"./src/engine.js\"></script>`. Zero external CDNs!\n\n"
                        + file_fmt + "Emit ONLY `=== FILE: index.html ===`."
                    ),
                },
                {"role": "user", "content": "Emit `index.html` for Qandil — Crystalis of the Islamic Golden Age."},
            ]
            res = icli.chat("base", html_msgs, max_tokens=4096, cache_tag="v2_s2b_index_html")
            _, files = extract_model_files(res["text"], default_path="index.html")
            log_wire(wire_log, "index_html", html_msgs, res, [f["path"] for f in files])
            for f in files:
                mcp.call_tool("write_file", {"path": f["path"], "content": f["content"]})
            print(f"  [index.html] emitted {[f['path'] for f in files]} in {res['wall_s']}s", flush=True)

        # Step B2: Author complete, v2-wired `src/engine.js` (clean ~260-320 lines, plenty of max_tokens=16384!)
        eng_sys = (
            f"{read_skill('crystalis_action_rpg')}\n\n{read_skill('zelda_secrets_craft')}\n\n"
            f"{read_skill('islamic_golden_age_themes')}\n\n"
            "Author a complete, self-contained, zero-dependency `src/engine.js` (~260-320 lines, clean concise vanilla JS — MUST finish completely with `=== END FILE ===` and ZERO syntax errors!).\n"
            "MANDATORY v2 CHROME CDP VERIFICATION GATES (ALL CHECKED LIVE BY HEADLESS CHROME!):\n"
            "1. **HTTP 200 Data Wiring (`data_wired_200`):** Immediately on startup call `Promise.all([fetch('./data/world_rooms.json').then(r=>r.json()), fetch('./data/sprites.json').then(r=>r.json()), fetch('./data/encounters.json').then(r=>r.json())])` and populate `world`, `sprites`, and `encounters` from those fetched JSONs (ZERO 404s, ZERO hardcoded replacement grids!). Notice `world.rooms` is an array of room objects keyed by `r.id`, and each `r.grid` has 12 rows x 16 cols (`TILE = 32` on a `512x384` canvas!).\n"
            "2. **Multi-Room + Progression State (`progression_wired`):**\n"
            "   - Start in `world.start.room` at `(world.start.x, world.start.y)` with `unlockedBlades = ['wind']` ONLY! Keys `2`/`3`/`4` switch blades ONLY if unlocked (water/flame/resonance earned by defeating bosses or opening chests!).\n"
            "   - Expose `window.__qandilState = () => ({ room: currentRoom ? currentRoom.id : null, unlockedBlades: [...unlockedBlades], roomsCount: world && world.rooms ? world.rooms.length : 0, secretsFound: secretsFound.size })`!\n"
            "   - Walking onto any room `exit` (`{x,y,targetRoom,targetX,targetY}`) smoothly transitions to `targetRoom` at `(targetX, targetY)`!\n"
            "3. **Readable Sacred-Geometry Girih Visuals (`canvas_nonblank`):** Clean warm sandstone/ivory walkable floor (subtle girih corner accents — NO noisy rainbow checkerboard!), distinct deep lapis `#162d54` walls with gold trim, shimmering cobalt `~` water (turns icy cyan `I` when frozen by Water Lv2), cracked ochre-violet `C` walls with cracks, glowing brass `B` braziers, carved `R` floor rosettes, `F` shimmer illusion walls, and **render the 12x12 pixel sprite from `sprites.json` (`player_wayfarer`)** onto the player using nearest-neighbor pixels!\n"
            "4. **Responsive Controls (`movement_diff`, `attack_responsive`, `raf_timing_ok`):**\n"
            "   - Holding `ArrowRight`/`d`/`ArrowLeft`/`a`/`ArrowUp`/`w`/`ArrowDown`/`s` MUST visibly move the player smoothly (`speed ~ 3.5 px/frame`, clean tile collision allowing movement right away from `start`!).\n"
            "   - Holding `Space`/`j` charges blade `Lv1 -> Lv2 -> Lv3` with a glowing charge aura + HUD bar; releasing fires a bright wide elemental beam/slash projectile across the canvas (visible pixel diff > 0.05!) that damages enemies, shatters `C` with Wind Lv2+, freezes `~` into `I` with Water Lv2+, lights braziers with Flame Lv2+, activates chimes with Resonance Lv2+!\n"
            "   - Pressing `e` near an NPC opens interactive SweepWeave dialogue loaded from `encounters.json` (clickable/numbered choices updating trust & room hint), or opens nearby chests!\n"
            "   - Pressing `m` toggles a clean corner minimap of visited rooms; WebAudio Maqam Hijaz chimes on secrets/hits; top HUD bar showing Room Title, HP, MP, Charge, Unlocked Blades, Secrets Found, and FPS.\n\n"
            + file_fmt + "Emit ONLY `=== FILE: src/engine.js ===`."
        )
        eng_msgs = [
            {"role": "system", "content": eng_sys},
            {
                "role": "user",
                "content": json.dumps({
                    "world_rooms_json": world_preview,
                    "sprites_json": sprites_txt,
                    "encounters_json": enc_txt,
                    "index_html": (WS / "index.html").read_text(encoding="utf-8") if (WS / "index.html").exists() else "",
                }, indent=2),
            },
        ]

        best_score = ev["total_score"]
        best_snap = snapshot_workspace(WS)

        for att in range(1, 6):
            res = icli.chat("base", eng_msgs, max_tokens=16384, cache_tag=f"v2_s2b_engine_a{att}")
            hyp, files = extract_model_files(res["text"], default_path="src/engine.js")
            log_wire(wire_log, f"engine_att_{att}", eng_msgs, res, [f["path"] for f in files])
            if files:
                for f in files:
                    mcp.call_tool("write_file", {"path": f["path"], "content": f["content"]})
            ev = mcp.call_tool("run_benchmark", {})
            print(
                f"  [Engine att {att}] core={ev['core_benchmark_100']}/100 total={ev['total_score']} "
                f"scores={ev['scores']} chrome_pass={ev['chrome_pass']} all_pass={ev['all_core_tracks_pass']} tok={res['generated_tokens']}",
                flush=True,
            )
            if ev["total_score"] >= best_score:
                best_score = ev["total_score"]
                best_snap = snapshot_workspace(WS)
                commit_workspace_if_dirty(WS, f"v2 Stage 2 engine att {att}: core={ev['core_benchmark_100']}/100 total={ev['total_score']}")
            else:
                restore_workspace(WS, best_snap)

            set_status(f"step_B_att_{att}", ev["core_benchmark_100"])
            if ev.get("all_core_tracks_pass") and ev["core_benchmark_100"] >= 98.0:
                print(f"\n[v2 HYBRID TARGET HIT!] core={ev['core_benchmark_100']}/100 total={ev['total_score']} ALL 4 v2 TRACKS PASS!!", flush=True)
                break

            # Targeted verifier-guided repair prompt for next attempt!
            cur_eng = (WS / "src" / "engine.js").read_text(encoding="utf-8") if (WS / "src" / "engine.js").exists() else ""
            cur_html = (WS / "index.html").read_text(encoding="utf-8") if (WS / "index.html").exists() else ""
            eng_msgs = [
                {"role": "system", "content": eng_sys},
                {
                    "role": "user",
                    "content": json.dumps({
                        "repair_instruction": "Fix EVERY failing v2 Chrome CDP / wiring / progression check below and re-emit the complete repaired `src/engine.js` (and `index.html` if needed).",
                        "v2_diagnostics": ev["next_actions"],
                        "current_scores": ev["scores"],
                        "current_index_html": cur_html,
                        "current_engine_js": cur_eng[:16000],
                    }, indent=2),
                },
            ]

        # Final authoritative evaluation + billing audit + summary update!
        final_ev = mcp.call_tool("run_benchmark", {})
        write_comparison_summary()
        set_status("v2_hybrid_complete", final_ev["core_benchmark_100"])
        subprocess.run([sys.executable, "-u", r"<NEON_LUDO_02>\scripts\check_tinker_billing_nl02.py"], check=False)
        print(f"\n[v2 HYBRID ZERO-GPU STAGE 2 DONE] core={final_ev['core_benchmark_100']}/100 total={final_ev['total_score']} all_pass={final_ev['all_core_tracks_pass']}", flush=True)
    finally:
        mcp.close()
        icli.close()


if __name__ == "__main__":
    main()
