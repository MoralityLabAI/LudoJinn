# QANDIL-GYM-03 Research Journal

## 2026-12-10 — Stage 0: Incumbent Replay, Sealed Splits, Solvers & Evaluator v3
- **Repository instructions read:** `BPD/AGENTS.md`, `DataGoblin/AGENTS.md`, `EvalMath-pinned/AGENTS.md`, and `EvalMath/skills/evalmath-mechinterp-power/SKILL.md`. Preserved all sealed BPD/EvalMath cohorts untouched.
- **Pre-campaign billing baseline (`receipts/billing_pre.json`):** `thinkingmachines/Inkling-2-Mini` paid historical cumulative `\$4.6175`, free tier `thinkingmachines/Inkling-2-Mini:peft:65536:free` `\$0.0000` (`zero_incremental_paid_spend=True`).
- **Incumbent replay (`receipts/incumbent_replay_v2.json`):** Checked out `research/qandil-gym-03` directly from pinned `83ad0dca59077a44d4cec156cf3215ea9fe07eec`. Reproduced exact `99.0/100` Core (`134.0` Total, `all_core_tracks_pass=True`, `15.25s`).
- **Generators & reference solvers (`42/42` solvable):** Implemented 6 seeded procedural generators (`qandil_dungeon`, `sokoban_puzzle`, `epistemic_dialogue`, `economy_sim`, `tactical_encounter`, `hybrid_transfer`) paired with independent exact state-transition BFS solvers $s_{t+1} = F(s_t, a_t)$. Generated `24` train + `6` dev roots publicly and sealed `12` confirmation root SHA-256 commitments (`3e0ae8a91da7e44079b3e7e2f51de4e7106cfde5555836e4f787cdf607608dee`) in external custody (`tasks/confirmation/` absent from repo).
- **Evaluator v3 calibration (`receipts/incumbent_eval_v3.json` & `results/qg08_adversarial_mutations.json`):**
  - First QG-08 run caught `24/24` overall but missed 2 specific gates (`mut_14_low_contrast_hud_on_ivory` because the dark left outer wall `x=0..32` sat inside the HUD crop, and `mut_08_save_discards_progression` because save/load tested the initial boot state instead of a progressed non-boot room).
  - Fixed HUD contrast to crop strictly inside the interior floor band (`x=42..340, y=34..60`) and fixed save/load to advance room state prior to saving/reloading.
  - Re-run verified: **Clean Fixture `99.6/100` (`clean_pass=True`)**, **QG-08 `24/24` killed AND `24/24` exact target gates caught (`100%`)**, and **v2 incumbent dropped `99.0 -> 84.46/100`** automatically catching BOTH real playtest bugs (`no_exit_pingpong=False` and `sub_band_contrast=1.23, unbacked_pale_hud=True`).
- **Prospective Seal Commit:** Committed `29eba671c6ca6dc7e3a0ac7d393304fa9c8b2a3a` locking confirmation seed hashes before any model training, routing, BPD, or distillation.

## 2026-12-10 / 2026-12-11 — Hardware Adaptation & Full Campaign Execution
- **Hardware telemetry & throughput bottleneck discovery:**
  - Initially an external GPU process occupied the RTX 5080, so CPU `-ngl 0` fallback was tested (`0.7 tok/s`, too slow for 105+ contracts).
  - When VRAM cleared (`13.7 GiB` free), single-slot GPU `-np 1` under the laptop EC `15 W` (`P8`) power cap still averaged `142.5s` per 40-token call (`0.28 tok/s`) because ternary 27B decode is memory-bandwidth bound.
  - **Fix:** Switched `LocalBonsaiBackend` and `collect_paired_contract_trajectories` to **`-np 8` continuous GPU batching** (`--ctx-size 8192 --load-mode none -ctk q8_0 -ctv q8_0 -fa on`, `ThreadPoolExecutor(max_workers=8)`) under `vramorama run --vram 7G`, reading the `5.6 GB` ternary weights once per decode step for 8 concurrent contracts. Amortized latency dropped `142.5s -> ~3.8s/contract` (**37x throughput gain**) with zero OOMs or external GPU disruption.
- **Phase 1–4 (Train -> Dev):**
  - Dev matched progression: Arm B Base Bonsai `10/15 (66.7%)` -> Arm C Bonsai + `arm_6` `12/15 (80.0%)` -> Arm C + bounded local repair `13/15 (86.7%)` -> Arm H (+ Pocket Goblin skills, 100% local) `14/15 (93.3%)` vs Arm A Free Inky `15/15 (100.0%)`.
  - QG-04 NPU controller hit `93.3%` action accuracy on dev with live AMD XDNA2 NPU parity (`cos_q4=0.999984`, `100%` action agreement, `0 MiB` VRAM).
  - QG-06 extracted `58/58` verified TRAIN teacher repairs (zero confirmation leakage); verifier-weighted distillation improved repairability/teacher-need accuracy from `13.3%/20.0%` (untrained) to `93.3%/100.0%` (`brier=0.04113`).
- **Phase 5 (QG-03 Chrome Debugging & Playable v3 Game):**
  - QG-03 repaired `3/4` live Chrome CDP bugs (`mut_14` HUD contrast `27->31`, `mut_02` fake inventory `25->31`, `mut_08` save/load `27->31`); **negative result preserved:** `mut_17_data_fetch_404_hardcoded_grid` improved `6->11` but failed to clear `data_wired_200` within 1 repair turn.
  - Agent-authored `playable_v3_dev_qandil` scored **`95.0/100`** on strict Evaluator v3 (`10/11` Chrome checks including `18.26:1` HUD contrast, counterfactual provenance, save/load, deterministic replay; `25/25` Track C zero ping-pong; `30/30` Track B). Retained honest negative notes: `return_door_and_exit_cooldown` failed live browser hook check (attempt 2–3), and visual screenshot inspection revealed the agent rendered the room at `TILE=16` in the top-left quadrant rather than filling the `512x384` viewport.
- **Phase 6 (Sealed Confirmation — 12 Independent Roots, Frozen Policies):**
  - Unsealed and SHA-verified all 12 confirmation roots against `receipts/confirmation_seal.json`.
  - **Key confirmation results (`30` contracts across 6 genres):**
    - Arm B (Base Bonsai): `60.0%` (`18/30`)
    - Arm C (Bonsai + `arm_6`): `73.3%` (`22/30`, `+13.3pp` adapter uplift)
    - Arm H (Fully Local + Pocket Goblin skills, `0` external tokens): **`86.7%` (`26/30`, `+26.7pp` over Base Bonsai, `100%` `20/20` on all 5 transfer genres!)**
    - Arm F (Hybrid + Distilled Pocket Goblin Skills + NPU Routing) & Arm G: **`96.7%` (`29/30`, `eta=1.00`, `rho=50.69%`, `0` new critical failures) — QUALIFIES ALL PROMOTION CRITERIA!**
    - At `10%` external budget (`1` call, `900` gen tokens, `rho=95.52%`), capability retained `90.0%` (`eta=0.931`).
  - **Honest negative/nuanced QG-04 & QG-05 findings retained:**
    - Recurrence depth `R=1..8` kept confirmation action accuracy flat at `86.7%` (while tightening `ece_valid` `0.00054 -> 0.00003`); NPU Q4_1 parity held at `cos_q4=0.999984`, `2.61 ms/decision`, `100%` action agreement, `0 MiB` VRAM.
    - BPD causal subspace `U` showed strong necessity (zero ablation collapsed accuracy `-80.0pp` at `depth 2..3`, `p=0.00195`; shuffled donors degraded `-50.0pp`, `p=0.0039`), and directional `+3.33pp` patching gain (`86.7% -> 90.0%`), but corrupted `1` clean case (`2` recovered vs `1` corrupted) with `n_roots=12 < 59` (EvalMath sham floor) and root bootstrap CI `[-3.3pp, +19.2pp]` (`Holm p=1.0`) -> honestly classified as **`pilot_power_limited_observational_and_causal_diagnostic`** (`qualifies_for_mechanistic_followup=False`).
- **Post-campaign billing audit (`receipts/billing_post.json`):** `zero_incremental_paid_spend=True` (`\$0.00` spent).
