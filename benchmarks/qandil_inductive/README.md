# Qandil Inductive Benchmark (`qandil-inductive-bench`)

Zero-hand-written-game-code inductive game-development benchmark evaluating:
1. **`arm_1_bonsai_arm6_only`** — Local RTX 5080 `Ternary-Bonsai-2.5-27B-PTQ1_0` + Stage-3 `arm_6_verifier_iterative` alone
2. **`arm_2_inky_free_suite_only`** — Free-tier `Inkling-2-Mini` (`v2` specialists + `base@8192`, `$0.00`) alone
3. **`arm_3_sequential_bonsai_npu_inky`** — Overnight sequential **Bonsai 2.5 27B (`arm_6`) -> Live AMD XDNA2 NPU (`LoopedAgonistStudent`) -> Clean Unanchored Free-Tier `Inkling-2-Mini` (`$0.00`)**

Every benchmark arm starts from a **completely empty `runs/<arm>/workspace/`** and inductively authors a Crystalis-like top-down Action-RPG with Islamic Golden Age themes and Zelda-style secrets purely from the 12 `skills/*/SKILL.md` files, the RQ-23 design notebook, and live verifier diagnostics.

## Objective 4-Track Evaluator (`benchmark/evaluate_workspace.py`)
- **Track A (`30 pts`):** Real headless Chrome CDP probe (zero JS/HTTP errors, non-blank canvas & color entropy, live keyboard movement pixel diff, Space charge-attack + `1`-`4`/`E` pixel diff, live `requestAnimationFrame` `p95_ms`).
- **Track B (`36 pts`):** Exact `gamejinn.verify` 8-competency contracts (`art_assets`, `character_design`, `game_writing` + SweepWeave JSON export, `game_design_humanities`, `game_design_math` exact `Fraction` loot & combat economy, `debugging` cooldown boundary).
- **Track C (`24 pts`):** Crystalis-Zelda World Graph & State-Space BFS solver (12×16 grids, bidirectional walkable exits, all 4 elemental blades obtainable, Zelda secrets & locked-gate preconditions, defeatable bosses).
- **Track D (`10 pts`):** Islamic Golden Age + Crystalis + Zelda thematic cohesion, plus unbounded `richness_bonus` for overnight expansion.

## Live Dashboard & Playable Builds
- Dashboard + live Chrome screenshots + `/play/<arm>/index.html`: `http://127.0.0.1:18795`
