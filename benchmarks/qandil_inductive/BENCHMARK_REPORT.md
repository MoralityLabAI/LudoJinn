# Qandil Inductive Benchmark Report — v1 Dual-Silicon (GPU Inky + Pocket Goblin vs NPU Bonsai 2.5 27B) & v2 Anti-Reward-Hacking Hybrid (`99.0/100`)

Zero hand-written game code. Every benchmark arm started from an empty workspace and inductively authored a Crystalis-like top-down Action-RPG with Islamic Golden Age themes and Zelda-style secrets against [evaluate_workspace.py](benchmark/evaluate_workspace.py) (real headless Chrome CDP boot/rendering/HTTP-200 JSON fetch/progression/WASD/Space-charge/rAF + LudoJinn 8-competency verifiers + SweepWeave export + Crystalis-Zelda reachability BFS).

## Cross-Arm Empirical Comparison (`$0.00` Incremental Paid API Spend)

| Arm | Eval Schema | Silicon & Runtime | Core /100 | Richness | Total | Track A Chrome /30 | Track B LudoJinn /36 | Track C World & Secrets /24 | Track D Theme /10 | Captured Traces |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`v2_hybrid_ludojinn_pocket_goblin`** | **v2 (strict)** | **Stage 1:** LudoJinn Stage-3 `arm_6` LoRA (`Bonsai 2.5 27B`) → **Live AMD XDNA2 NPU `LoopedAgonistStudent`** (`cos_q4=0.999998`, `0 MiB` VRAM) → Free `Inkling-2-Mini` (`2/7` fallback). **Stage 2:** Zero-GPU Free `Inkling-2-Mini:peft:65536:free` (`$0.00`) over MCP `2025-06-18` stdio + v2 Chrome CDP | **99.0** (`ALL PASS`) | **+35.0** | **134.0** | **30.0** (8/8, `data_wired_200=True`, `progression_wired=True`, `60 FPS`) | **36.0** (6/6 + SweepWeave) | **24.0** (5 rooms, `avg_interior=12.8`, 5/5 secret tiles matched, 4 blades, 2 bosses) | **9.0** | `stage1_ludojinn_receipt.json`, `13` wire turns (`inky-free-wire.jsonl`), `28` MCP calls (`mcp_trace.jsonl`), GPU `15W` EC-cap preflight (`session_s2_r01.preflight.jsonl`) |
| **`goose_inky_gpu_pocket_goblin`** *(v2 retrofit)* | **v2 (strict)** | Same workspace re-scored under v2 anti-reward-hacking gates | **57.0** | +25.0 | **82.0** | **21.0** (`data_wired_200=False`, `progression_wired=False`) | 6.0 (1/6) | **20.0** (`avg_interior=0.0`, missing `C`/`~`/`B` tiles) | **10.0** | Retroactive v2 audit proving v2 catches all 3 v1 shortcuts |
| **`goose_inky_gpu_pocket_goblin`** *(v1)* | v1 | **RTX 5080 GPU** (`Inkling-2-Mini-Q3_K_XL`, `14.7 GiB` VRAM, `0.8 GiB` host RAM via `--load-mode none --reasoning-budget 1280`) + **Pocket Goblin (`goblin-gdk.exe`)** | **70.0** | +25.0 | **95.0** | **30.0** (6/6) | 6.0 (1/6) | **24.0** (5 rooms, 4 blades, 4 secrets, 1 boss) | **10.0** | `50` turns (`100%` preflight parity, `18` live compactions), `inky-wire.jsonl`, `mcp-wire.jsonl`, `session_r01..02.json` |
| **`arm_3_sequential_bonsai_npu_inky`** | v1 | **LudoJinn Stage-3 `arm_6` LoRA** (`Bonsai 2.5 27B`) → **Live AMD XDNA2 NPU `LoopedAgonistStudent`** (`cos_q4=0.999997`) → Free-tier `Inkling-2-Mini` | **74.4** | +29.5 | **103.9** | 6.0 (truncated `engine.js`) | **36.0** (6/6 + SweepWeave) | **24.0** (5 rooms, 4 blades, 4 secrets, 1 boss) | 8.4 | `arm_ledger.json`, `design_notebook.json`, `enc_maryam.sweepweave.json` |
| **`goose_bonsai25_npu`** | v1 | **AMD XDNA2 NPU + Physical RAM** (`bonsai-2.5:27b-mtp`, `WS=22–32 GiB`, **`0 MiB` GPU VRAM**, zero swap) + **Goose CLI `1.53.0`** | **8.0** | +0.0 | **8.0** | 0.0 | 0.0 | 0.0 | 8.0 | `57` NPU turns (`bonsai-wire.jsonl`), `60` MCP calls (`mcp_trace.jsonl`), `563` Goose `stream-json` events |

## Evaluator v2 Anti-Reward-Hacking Upgrade (`QANDIL-INDUCTIVE-BENCH/eval/v2`)

Inspecting the actual v1 model-authored workspaces revealed three benchmark loopholes that `evaluate_workspace.py` v2 closes:
1. **Runtime Data-Wiring Gate (`data_wired_200`, 6 pts in Track A):** Headless Chrome CDP verifies HTTP `200` fetches of `/data/world_rooms.json`, `/data/sprites.json`, and `/data/encounters.json` rather than allowing a hardcoded 1-room `GRID` inside `src/engine.js`.
2. **Multi-Room & Blade-Progression Gate (`progression_wired`, 3 pts in Track A):** Requires `window.__qandilState()` returning `{room: start.room, unlockedBlades: ['wind'], roomsCount >= 2}` so keys `1–4` cannot unlock all 4 blades before defeating bosses or revealing hidden chests.
3. **Interior Tile Geometry & Secret-Tile Consistency (4 pts in Track C):** Rejects empty `#..............#` box grids (`avg_interior_non_dot_tiles >= 3.0`) and requires every declared secret (`cracked_wall`, `ice_bridge`, `brazier_puzzle`, `push_rosette`, `illusion_wall`) to place its matching physical tile (`C`, `~`, `B`, `R`, `F`) in that room's `grid`.

Re-evaluating v1 `goose_inky_gpu_pocket_goblin` under v2 immediately caught all three loopholes (`70.0 -> 57.0/100` core, `95.0 -> 82.0` total).

## v2 Hybrid Arm Verification & Candid Playtest Critique (`v2_hybrid_ludojinn_pocket_goblin`)

### Verified Execution Provenance
- **Stage 1 (`36.0/36.0` Track B):** `Ternary-Bonsai-2.5-27B-PTQ1_0` + LudoJinn Stage-3 `arm_6_verifier_iterative` LoRA passed `5/7` strict contracts (`s1_char`, `s1_enc`, `s1_hum`, `s1_math`, `s1_econ`) and exported `enc_maryam.sweepweave.json`. Frozen RQ-18 `LoopedAgonistStudent` ran **live on AMD XDNA2 NPU (`aie2p`, `8.086 ms/dec`, `cos_q4=0.999998`, `100%` agreement, `0 MiB` GPU VRAM)** and escalated the remaining `2/7` (`s1_art`, `s1_dbg`) to free-tier `Inkling-2-Mini`.
- **Stage 2 (`30.0/30.0` Track A v2 + `24.0/24.0` Track C v2 + `9.0/10.0` Track D):** An initial local-GPU Pocket Goblin Stage 2 attempt achieved exact preflight parity (`session_s2_r01.preflight.jsonl`) before halting cleanly under `vramorama --guard-power 1800` when a concurrent external GPU job triggered the laptop EC `15 W` power cap. Stage 2 then completed cleanly on **Zero-GPU Free-Tier `Inkling-2-Mini:peft:65536:free`** over real MCP `2025-06-18` stdio (`orchestrator/run_v2_stage2_zero_gpu.py`):
  - **World authoring (`data/world_rooms.json`):** `4` verifier-guided attempts -> **`24.0/24.0`** (`5/5` rooms reachable, `avg_interior_tiles=12.8`, `secret_tiles_match_grid=True`, all 5 secret kinds, all 4 blades, 2 bosses).
  - **Wired HTML5/Canvas engine (`index.html` + `src/engine.js`, 466 lines):** `3` verifier-guided Chrome CDP attempts -> **`30.0/30.0`** (`0` JS/HTTP errors, HTTP `200` fetches of all 3 JSONs, `window.__qandilState() = {room: "courtyard_astrolabe", unlockedBlades: ["wind"], roomsCount: 5, secretsFound: 0}`, `canvas_std=79.71`, `1,249` colors, `move_diff=0.1322`, `action_diff=0.0508`, `raf_p95=16.7 ms`).
- **Billing Audit:** Tinker account audit confirmed **`zero_incremental_paid_spend=True`** (`thinkingmachines/Inkling-2-Mini:peft:65536:free: $0.0000`, paid model total unchanged).

### Honest Visual & Code Inspection (What v2 Still Missed -> v3 Backlog)
Visually inspecting `screenshots/step_16/chrome_{boot,after_move,after_action}.png` and reading all 466 lines of `src/engine.js` + 176 lines of `data/world_rooms.json` confirms real architectural progress **and** surfaces three genuine playtest flaws for a future v3 evaluator:
- **What genuinely improved over v1:** Crisp lapis-and-gold girih UI framing, warm readable limestone courtyard with subtle girih corner motifs, genuine nearest-neighbor rendering of the 12x12 `player_wayfarer` pixel sprite from `sprites.json`, genuine HTTP-200 loading of all 3 data files, wind-only blade locking (`"Locked — defeat a boss or open a chest"` toast visible in `chrome_after_action.png`), working push-block rosette physics, elemental tile reactions (`C`/`~`/`B`/`F`), SweepWeave choice modal, Maqam Hijaz WebAudio chimes, and toggleable minimap.
- **Playtest Quirk 1 (HUD contrast over ivory floor):** The top dark lapis strip is `30 px` tall (`fillRect(0, 0, W, 30)`), leaving the second HUD row (`HP/MP/Lv`, `y=44`) and third row (`Blades/Secrets/FPS`, `y=58`) rendered in pale ivory/gold directly over the bright `#e8dcc0` courtyard floor.
- **Playtest Quirk 2 (Spawn-adjacent pillar):** `courtyard_astrolabe` spawns the player at `(2, 6)` directly left of an interior pillar `#` at `(3, 6)`, so walking straight right bumps into the pillar until you steer around it.
- **Playtest Quirk 3 (Exit ping-pong on Rooms 3–5 return doors):** `sanctum_east_wind` south exit lands on `date_palm_oasis (7, 0)` (which is itself Oasis's north exit), and `qanat_aqueduct` north exit lands on `lantern_cloister (7, 1)` (which is itself Cloister's south return exit). Because `checkExits()` triggers immediately on landing without an exit cooldown or non-exit landing tile, walking backward across Rooms 3–5 ping-pongs immediately. **v3 candidate invariant:** enforce `landing_tile_not_exit` in Track C and dark HUD/contrast checks in Track A.

## Key v1 Engineering & Capability Findings

1. **Simultaneous Zero-Swap GPU + NPU Execution Works Cleanly:**
   - Default `llama-server` `mmap` duplicated `16.06 GiB` into host RAM, paging `flm.exe` down to `0.70 GiB` WorkingSet. Switching `llama-server` to `--load-mode none --reasoning-budget 1280 --no-reasoning-preserve` cut GPU host RAM to `0.7–1.0 GiB`, keeping `bonsai-2.5:27b-mtp` (`flm.exe --ctx-len 6144 --prefix-slots 0`) **100% resident in physical RAM (`WS=27–32 GiB`, `0 MiB` GPU VRAM)** while `Inkling-2-Mini` simultaneously drove the RTX 5080 at `79–86%` (`95–127 W`, `P0`).
2. **Pocket Goblin (`goblin-gdk.exe`) Context Management & Cross-Repo Federation Verified Live:**
   - Across `50` turns (`28` Round 1 + `22` Round 2), Pocket Goblin maintained **`100%` exact `/apply-template` + `/tokenize` preflight parity** (`provider_preflight_parity: true`), firing `18` live compactions (`archive-create-content` + `typed-working-set`) that compressed prompt length from **`24,392` -> `7,175–10,330` tokens (`-56%` to `-70%`)** with zero context overflows.
   - Inky autonomously used Pocket Goblin's cross-repo LudoJinn FTS federation (`context_query` -> `context_read`) to inspect `ludojinn/gamejinn/verify.py` (lines `1–192`) live.
3. **How Much Capability LudoJinn Squeezes Out (Direct Trace Comparison):**
   - **Base Bonsai 2.5 27B on NPU (`goose_bonsai25_npu`, no LudoJinn LoRA):** `0/6` strict Track B contracts; truncated `world_rooms.json` at `1,558` chars under `1,024`-token NPU turns / `6K` ctx.
   - **Base Inkling-2-Mini on GPU (`goose_inky_gpu_pocket_goblin`, no LudoJinn LoRA):** Strong interactive Canvas coding (`30/30` v1 Chrome) and `game_design_math` (`6/36`), but missed single strict schema predicates on `5/6` LudoJinn contracts even after reading `verify.py`, and took v1 shortcuts caught by v2 (`57.0/100`).
   - **LudoJinn `arm_6` LoRA + XDNA2 NPU `LoopedAgonistStudent` + Free Inky MCP (`v2_hybrid_ludojinn_pocket_goblin`):** Combined `36.0/36.0` Track B (LudoJinn `arm_6` + NPU routing) with `30.0/30.0` v2-wired Chrome CDP and `24.0/24.0` v2 interior-geometry World (`99.0/100` core, `134.0` total, `all_core_tracks_pass: true`).

## Playtest & Artifact Paths
- **Local Live Playtest Server (`bench_dashboard.py`):**
  - v2 Hybrid (`99.0/100` v2 strict): `http://127.0.0.1:18795/play/v2_hybrid_ludojinn_pocket_goblin/index.html`
  - v1 Inky GPU + Pocket Goblin (`70.0/100` v1, `57.0/100` v2): `http://127.0.0.1:18795/play/goose_inky_gpu_pocket_goblin/index.html`
- **Reproducible Evaluation Command:**
  ```bash
  python benchmark/evaluate_workspace.py results/v2_hybrid_ludojinn_pocket_goblin/workspace
  ```
