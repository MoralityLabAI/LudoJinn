# Qandil Inductive Benchmark Report — Simultaneous GPU (Inky + Pocket Goblin) vs NPU (Bonsai 2.5 27B + Goose) vs LudoJinn `arm_6`

Zero hand-written game code. Every benchmark arm started from a completely empty workspace and inductively authored a Crystalis-like top-down Action-RPG with Islamic Golden Age themes and Zelda-style secrets against [evaluate_workspace.py](benchmark/evaluate_workspace.py) (real headless Chrome CDP boot/rendering/WASD/Space-charge/rAF + LudoJinn 8-competency verifiers + SweepWeave export + Crystalis-Zelda reachability BFS).

## Cross-Arm Empirical Comparison (`$0.00` Incremental Paid API Spend)

| Arm | Silicon & Runtime | Core /100 | Richness | Total | Track A Chrome /30 | Track B LudoJinn /36 | Track C World & Secrets /24 | Track D Theme /10 | Captured Traces |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`goose_inky_gpu_pocket_goblin`** | **RTX 5080 GPU** (`Inkling-2-Mini-Q3_K_XL`, `14.7 GiB` VRAM, `0.8 GiB` host RAM via `--load-mode none --reasoning-budget 1280`) + **Pocket Goblin (`goblin-gdk.exe`)** | **70.0** | **+25.0** | **95.0** | **30.0** (6/6) | 6.0 (1/6) | **24.0** (5 rooms, 4 blades, 4 secrets, 1 boss) | **10.0** | `50` turns (`100%` preflight parity, `18` live compactions), `4.37 MB` `inky-wire.jsonl`, `673 KB` `mcp-wire.jsonl`, `session_r01..02.json` |
| **`goose_bonsai25_npu`** | **AMD XDNA2 NPU + Physical RAM** (`bonsai-2.5:27b-mtp`, `WS=22–32 GiB`, **`0 MiB` GPU VRAM**, zero swap) + **Goose CLI `1.53.0`** | **8.0** | +0.0 | **8.0** | 0.0 | 0.0 | 0.0 | 8.0 | `57` NPU turns (`bonsai-wire.jsonl`), `60` MCP calls (`mcp_trace.jsonl`), `563` Goose `stream-json` events (`goose_stream_r01..03.jsonl`) |
| **`arm_3_sequential_bonsai_npu_inky`** | **LudoJinn Stage-3 `arm_6` LoRA** (`Bonsai 2.5 27B`) → **Live AMD XDNA2 NPU `LoopedAgonistStudent`** (`cos_q4=0.999997`) → Free-tier `Inkling-2-Mini` | **74.4** | **+29.5** | **103.9** | 6.0 | **36.0** (6/6 + SweepWeave) | **24.0** (5 rooms, 4 blades, 4 secrets, 1 boss) | 8.4 | `arm_ledger.json`, `design_notebook.json`, `enc_maryam.sweepweave.json` |

## Key Engineering & Capability Findings

1. **Simultaneous Zero-Swap GPU + NPU Execution Works Cleanly:**
   - Default `llama-server` `mmap` duplicated `16.06 GiB` into host RAM, paging `flm.exe` down to `0.70 GiB` WorkingSet. Switching `llama-server` to `--load-mode none --reasoning-budget 1280 --no-reasoning-preserve` cut GPU host RAM to `0.7–1.0 GiB`, keeping `bonsai-2.5:27b-mtp` (`flm.exe --ctx-len 6144 --prefix-slots 0`) **100% resident in physical RAM (`WS=27–32 GiB`, `0 MiB` GPU VRAM)** while `Inkling-2-Mini` simultaneously drove the RTX 5080 at `79–86%` (`95–127 W`, `P0`).
2. **Pocket Goblin (`goblin-gdk.exe`) Context Management & Cross-Repo Federation Verified Live:**
   - Across `50` turns (`28` Round 1 + `22` Round 2), Pocket Goblin maintained **`100%` exact `/apply-template` + `/tokenize` preflight parity** (`provider_preflight_parity: true`), firing `18` live compactions (`archive-create-content` + `typed-working-set`) that compressed prompt length from **`24,392` → `7,175–10,330` tokens (`-56%` to `-70%`)** with zero context overflows.
   - Inky autonomously used Pocket Goblin's cross-repo LudoJinn FTS federation (`context_query` → `context_read`) to inspect `ludojinn/gamejinn/verify.py` (lines `1–192`) live!
3. **Playable Game Built From Scratch by Base Inky GPU (`30.0/30.0` Chrome CDP):**
   - Authored all 10 files (`index.html`, `12.6 KB` `src/engine.js`, `6.7 KB` `data/world_rooms.json`, and 7 data contracts).
   - Passed **6/6 live headless Chrome CDP tests** (`0` JS/HTTP errors, `62 FPS`, colorful zellige/girih tiled courtyard, working WASD/Arrow movement, working Space Wind-blade charge shattering a cracked wall live, deducting `MP 100→94`, and incrementing `Secrets: 0 → 1`).
4. **How Much Capability LudoJinn Squeezes Out (Direct Trace Comparison):**
   - **Base Bonsai 2.5 27B on NPU (`goose_bonsai25_npu`, no LudoJinn LoRA):** Passed `0/6` strict Track B contracts and truncated `world_rooms.json` at `1,558` chars under `1,024`-token NPU turns / `6K` ctx, spending turns re-calling `read_skill` with invalid `start_line`/`max_lines` args.
   - **Base Inkling-2-Mini on GPU (`goose_inky_gpu_pocket_goblin`, no LudoJinn LoRA):** Nailed interactive Canvas game coding (`30/30` Chrome) and spatial world graphs (`24/24` World) and `game_design_math` (`6/36`), but missed single strict schema predicates (`sprite.connected`, `encounter.setup`, `character.goal`) on the other 5 LudoJinn contracts even after reading `verify.py`.
   - **LudoJinn-adapted Bonsai `arm_6` LoRA (`arm_3_sequential_bonsai_npu_inky`):** Nailed **`5/7` strict LudoJinn contracts in `1.4–3.8s` each** (`6/6 = 36/36` routed via XDNA2 NPU `LoopedAgonistStudent` + SweepWeave export!) — supplying the exact complementary half missing from unadapted GPU Inky (`30/30` Chrome + `36/36` LudoJinn + `24/24` World + `10/10` Theme).

## Playtest & Live Trace Viewer
- **Live Dashboard & Playtest Server:** `http://127.0.0.1:18795`
- **Play Inky GPU + Pocket Goblin Game:** `http://127.0.0.1:18795/play/goose_inky_gpu_pocket_goblin/index.html`
- **Traces:**
  - `runs/goose_inky_gpu_pocket_goblin/traces/` (`inky-wire.jsonl`, `mcp-wire.jsonl`, `session_r01..02.json`, `session_r01..02.preflight.jsonl`, `gdk_r01..02.json`)
  - `runs/goose_bonsai25_npu/traces/` (`bonsai-wire.jsonl`, `mcp_trace.jsonl`, `goose_stream_r01..03.jsonl`)
  - `runs/_archive_v1_ergonomics_traces/` & `runs/_archive_v2_unbounded_think_inky/` (preserved diagnostic failure traces)

## Evaluator v2 Retrofit Audit (QANDIL-INDUCTIVE-BENCH/eval/v2)

Inspecting the actual v1 model-authored files revealed three benchmark loopholes that evaluate_workspace.py v2 now closes:
1. **Runtime Data-Wiring Gate (data_wired_200, 6 pts in Track A):** Headless Chrome CDP now verifies HTTP 200 fetches of /data/world_rooms.json, /data/sprites.json, and /data/encounters.json rather than allowing a hardcoded 1-room GRID inside src/engine.js.
2. **Multi-Room & Blade-Progression Gate (progression_wired, 3 pts in Track A):** Requires window.__qandilState() returning {room: start.room, unlockedBlades: ['wind'], roomsCount >= 2} so keys 1-4 cannot unlock all 4 blades before earning them.
3. **Interior Tile Geometry & Secret-Tile Consistency (4 pts in Track C):** Rejects empty #..............# box grids (vg_interior_non_dot_tiles >= 3.0) and requires every declared secret (cracked_wall, ice_bridge, razier_puzzle, push_rosette, illusion_wall) to place its matching physical tile (C, ~, B, R, F) in that room's grid.

Re-evaluating v1 goose_inky_gpu_pocket_goblin under v2 immediately catches all three loopholes:
- Track A drops 30.0 -> 21.0/30.0 (data_wired_200=False, progression_wired=False)
- Track C drops 24.0 -> 20.0/24.0 (vg_interior_non_dot_tiles=0.0, missing C/~/B tiles)
- Core drops 70.0 -> 57.0/100 (	otal=82.0), validating the v2 anti-reward-hacking harness (orchestrator/run_v2_hybrid.py).
