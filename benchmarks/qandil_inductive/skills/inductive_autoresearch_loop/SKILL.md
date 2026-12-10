---
name: inductive-autoresearch-loop
description: Protocol for autonomous sequential game authoring, verification, rollback, and dependency-preserving memory compaction across overnight cycles.
---

# Inductive Autoresearch Game-Dev Protocol

## Cycle Execution Rules
1. **Start From Observed Workspace & Benchmark Receipts — Never Assume Code Exists:**
   - Inspect the compact **RQ-23 Design Notebook Certificate** (list of existing workspace files, current benchmark scores per track, exact failing checks, and prior rejected attempts).
2. **Strict Structured Action Format:**
   - For **LudoJinn Contract Tasks** (`art_assets`, `character_design`, `game_writing`, `game_design_humanities`, `game_design_math`, `debugging`, `performance`): output ONLY the single exact JSON object matching the required top-level fields in **natural causal key order** (cause before effect — e.g. `charm_probability` before `at_least_one`, `p95_us` before `over_budget`).
   - For **Inductive Code & World Authoring Tasks** (`index.html`, `src/*.js`, `data/world_rooms.json`): output a one-line `HYPOTHESIS: ...` header followed by exact raw file blocks (zero JSON escaping needed!):
     ```text
     HYPOTHESIS: concise statement of what this change builds or fixes and which benchmark check it improves
     === FILE: relative/path/inside/workspace ===
     <complete raw file contents>
     === END FILE ===
     ```
     (Alternatively, valid JSON `{"hypothesis": "...", "files": [{"path": "...", "content": "..."}]}` is also accepted.)
3. **Verify Before Keeping (Zero Regression Discipline):**
   - Every proposed file or data artifact is evaluated immediately by the independent benchmark harness (LudoJinn 8-competency verifiers + SweepWeave exporter + world/secret reachability solver + **real headless Chromium boot, zero-console-error, non-blank canvas, keyboard-input responsiveness, and 60 FPS `rAF` frame-time probe**).
   - Keep and Git-commit ONLY changes that pass all active gates and strictly advance the benchmark score; revert regressions immediately and record the exact diagnostic in the RQ-23 notebook so later cycles fix the root cause instead of repeating it.
4. **Heterogeneous Model Division of Labor (Empirical NEON-LUDO-02 Policy):**
   - **Local Bonsai 2.5 27B (`arm_6_verifier_iterative`)** drafts structured LudoJinn-contract artifacts fast on RTX 5080 (`art_assets`, `character_design`, `game_writing`, `game_design_humanities`, `debugging`, `performance`, `engine_architecture`).
   - **Live AMD XDNA2 NPU (`LoopedAgonistStudent`)** scores routing priority (`0.21 ms/dec`, `0 MiB` VRAM), accepting verified Bonsai outputs directly and escalating failures/OOD/math cleanly.
   - **Cloud Free-Tier `Inkling-2-Mini` (`$0.00`)** uses clean Specialist v2 (`visual`/`narrative`/`systems`) for in-distribution contract repairs (unanchored 1-call — never conditioned on a failing draft!) and **`base` (`max_tokens=4096`)** for exact rational `game_design_math`, multi-file HTML5/JS engine authoring, room/Zelda-secret spatial design, and bug fixing from real Chrome console errors (never invoking SFT specialists on open-ended OOD code!).
