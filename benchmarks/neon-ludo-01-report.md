# NEON-LUDO-01: Heterogeneous Game-Development Research Campaign Report

- **Generated (UTC):** `2026-12-03T15:57:30Z`
- **Pinned Operative Revisions:**
  - `MoralityLabAI/LudoJinn`: base `4d57ec854297195becdd5e3b427bcf18543fffb6` + PR #1 (`d4c48c035b286b6853038187ef274ef07d5faec3`, repaired & extended on `research/neon-ludo-01`)
  - `MoralityLabAI/EvalMath`: PR #130 `ac0bcde393b57cf8dd61abe4a9a1576ae7ee03ae` (main `3c9afc089d4e3ef57b876d19952a270fe44944dc`)
  - `gameautoresearch/gameautoresearch.github.io`: `708509eb569a1c1f7dcbf2461801e8eee1fde1f1` (native PyTorch CPU `simulators/hex` `hex13-no-swap-research-v1`, 15/15 upstream tests passing)
  - `MoralityLabAI/DataGoblin`: `1661b14bd63d2ce47db8d912b24407343a7c22b1`
  - `MoralityLabAI/LoopedTransformers`: `68eb6f1c2cca99809e83142f6802c429decb6d3a`
- **Incremental Paid API Spend:** **`$0.0000` model-token spend** (verified via Tinker billing API: paid `thinkingmachines/Inkling-2-Mini` stayed at exact `7,957,224` tokens with zero campaign tokens billed; all campaign sampling & rank-16 LoRA training executed exclusively on `thinkingmachines/Inkling-2-Mini:peft:65536:free` at `$0.00/Mtok`)
- **Shared Evidence Ledger:** `1,528` SHA-256 hash-chained records (`chain_valid=True`), `648` cached free-tier API requests (`920,303` prompt + `259,952` completion tokens)
- **Lane B (Bonsai 2.5 27B RTX 5080) Status:** COMPLETED (max infer ctx=65,536, Base `neon_dev`=0.2917, Adapted `neon_dev`=0.8333)

---

## 1. Executive Summary & Headline Discoveries

1. **Local Ternary Bonsai 2.5 27B PTQ1_0 LoRA Surpasses Multi-Specialist Cloud InkyMini on `neon_dev` & Matches It on Sealed `neon_confirm` at Zero API Calls:**
   - On RTX 5080 (16 GB VRAM / WDDM), bounded staged PTQ1_0 QLoRA training (`54.4M` LoRA params, `~7.8 GB` peak allocated) lifts **Bonsai 2.5 27B** from **`20/54` (`0.2917`) -> `46/54` (`85.2%`, macro `0.8333`, `+54.2 pts`, `p = 1/32 = 0.03125`)** on `neon_dev` and **`18/54` (`0.2604`) -> `44/54` (`81.5%`, macro `0.7917`, `+53.1 pts`, `p = 1/32 = 0.03125`)** on sealed **`neon_confirm`**, achieving **`100%` (`6/6`) on `character_design` and `art_assets`** (where InkyMini scores `0.17` / `0.67–0.83`) with `3,926` tokens (`-78%` vs Adaptive TRM) and `24/24` external `SweepWeave` `VALID` passes.
2. **Heterogeneous Bonsai + InkyMini Coordination (`Arm H`) Unlocks `50/54` (`92.6%`, `0.9167` Macro) on Sealed `neon_confirm` While Cutting API Calls by `-88.9%`:**
   - Because Bonsai 2.5 27B dominates `character_design`/`art_assets` (`100%`) while Inkling-2-Mini dominates `game_design_math` (`100%`) & `performance`, their cross-family union ceiling reaches **`51/54` (`94.4%`)** on `neon_dev` and **`52/54` (`96.3%`)** on sealed `neon_confirm`.
   - Zero-shot **Dory Arm H** on AMD XDNA2 NPU routed `100%` locally (`0` API calls, `40/54` `neon_dev` / `37/54` `neon_confirm`, beating Base InkyMini `+11.1 pts` with zero API spend) due to strong local-option prior bias; a dev-frozen **Calibrated Joint Coordinator (`Arm H-Calibrated`)** routing only `game_design_math` (`6/54` API calls = `-88.9%`) to InkyMini achieves **`49/54` (`90.7%`, `0.8958`)** on `neon_dev` and **`50/54` (`92.6%`, `0.9167`, `7/8` competencies at `100%`, `p = 0.03125` vs both base models)** on sealed `neon_confirm`!
3. **Per-Skill Adaptive TRM Routing Reaches the InkyMini Ceiling on Both `neon_dev` and Sealed `neon_confirm` at `$0.00`:**
   - **Arm B (`adaptive_trm`, frozen from `dev`)** achieves **`44/54` (`81.5%`, macro `0.7917`, `p = 1/32 = 0.03125`)** on both `neon_dev` (`+28.1 pts` vs base) and sealed `neon_confirm` (`+20.8 pts` vs base, `-46.3%` tokens), while naive `specialists_all` regresses to `30/54` (`0.5000`). External `SweepWeave` confirms `6/6` `VALID` on `neon_dev` and `6/6` `VALID` on `neon_confirm`.
4. **Independent 64K Inference vs 2K Training Feasibility & True Long-Context Superiority (`Arm E`, `RQ-11`, `RQ-12`):**
   - On RTX 5080 (16 GB WDDM), Bonsai 2.5 27B PTQ1_0 runs **63,038-token inference in `8,216 MiB` VRAM at `56.2 tok/s` (`3/3` at 4K, 8K, 16K, 32K, 64K)**, whereas PTQ1_0 LoRA training with activation checkpointing + chunked loss is **feasible at `1K` (`7.98 GB`) and `2K` (`9.87 GB`) and hits OOM at `4K` (`13.67 GB` vs `14.33 GiB` WDDM cap)** — proving inference and training context feasibility must be recorded independently.
   - On *untagged multi-hop revision-override* lab notebooks (`RQ-12` & Bonsai `Arm E` at 16K), **`full_context` hits `4/4` (`100%`) on BOTH Inkling-2-Mini (up to `58,163` tok) AND Bonsai 2.5 27B**, whereas `selective_retrieval` drops to `3/4` and both `compacted_history` (`0/4`) and `periodic_summary` (`0/4`) fail completely. On *tagged* notebooks, Bonsai `full_context` (`6/6`) also beats all three compressed strategies (`5/6`).
5. **Dory 1.0 4B on Live AMD Ryzen AI 9 365 XDNA2 NPU (`0 MiB` GPU VRAM Delta) & Distilled DataGoblin-Agonist Student (`RQ-16`):**
   - Hardware verification proves **`12.70x`** (`loops=1`, `cos=0.9987`) and **`12.78x`** (`loops=2`, `cos=0.9974`, `top1_match=True`) speedup over CPU, `33.46 tok/s` batched (`B=4`), **`0 MiB`** RTX 5080 VRAM delta, and **`582`** total live hardware NPU calls (`1` explicit CPU fallback recorded across the entire campaign).
   - On **EvalMath GAR-01** (`16` dev roots): Dory `loops=2` matches the exhaustive ceiling (**`15/16`, `0.6521`**). On repaired **LudoJinn native GAR-01**: **`3/3` (`100%`, `2/7`)**. On **LUDO-GAR-02**: zero-shot Dory `loops=2` hits **`21/24` (`0.7264` dev / `0.7390` confirm, `p = 0.0116` vs `smoke_greedy` `12/24`, `-60.5%` simulation work vs UCB)**.
   - **7-Way Causal NPU Ablation (`8` worlds):** Removing memory (`0/8`) or receipts (`0/8`) causes total collapse; `loops=1` drops to `2/8` (`0.2173`), `loops=2` peaks at `7/8` (`0.7286`), `loops=4` drops to `6/8` (`0.5542`), and compact `myopic_depth1` reaches `8/8` (`0.7960`), generalizing to **`23/24` (`95.8%`, `0.7575`, `96/96` NPU calls, `0` fallbacks)** on all 24 `LUDO-GAR-02 dev` worlds (`RQ-16b`)!
   - **Distilled DataGoblin-Agonist Student (`RQ-16a`):** Trained strictly on `train` traces, matches the exhaustive oracle ceiling on both `dev` (**`23/24`, `0.8584`**) and sealed `confirm` (**`23/24`, `0.8640`**) at **`0.135 ms/decision`** (~`30,000x` lower controller latency than 4B NPU scoring).
6. **Real Wall-Clock Latency vs Synthetic Work Units (`RQ-14` & `RQ-15`):**
   - On `LUDO-GAR-02`, `multi_gate_dungeon` (`18.1x` real speedup) and `weighted_dynamic_nav` (`2.38x`) match synthetic `work_units`, while `save_load_invariants` **inverts** (`3.86x` fewer synthetic work units vs `1.68x` SLOWER real CPython wall time: `55.5 µs -> 93.5 µs`). On native `gameautoresearch` Hex-13 (`HexGames` PyTorch CPU), `tactical_lookahead_k4` achieves **`96.67` (`Elo -840`, `0` clock breaches <= 80 ms)** vs `reference` (`83.33`), while unpruned `k=8` (`100.0`, `Elo -410`, `15` breaches) and contended anytime/batched `k>=8` variants (`RQ-14a`/`RQ-15a`) are rejected for move-clock breaches.

---

## 2. Comparative Scorecard (Arms A–J)

### 2.1 LudoJinn Original Benchmark Federation (`neon_dev` & Sealed `neon_confirm`, 8 Competencies)

Historical `test` (`Pearldown, Rainbarrow, Wrenlock`) and `routing_test` (`Alderbank, Flintmere, Spindlewash`) are classified as `exposed_historical_eval`. Prospective evaluations use strictly disjoint unseen worlds: `neon_dev` (6 worlds, 54 cases) and sealed `neon_confirm` (6 worlds, 54 cases). Matched 1-call budget = `first` pass; unconstrained repair = `final` pass.

| Arm | `neon_dev` Strict Pass | `neon_dev` Macro | `neon_dev` Tokens | `neon_confirm` Strict Pass | `neon_confirm` Macro | `neon_confirm` Tokens | Notes / API Calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **A. Base InkyMini** (`Inkling-2-Mini:free`) | 28/54 (51.9%) | 0.5104 | 34,110 | 31/54 (57.4%) | 0.5833 | 33,295 | $0.00; 65 / 63 API calls |
| **B1. InkyMini Specialists (All)** | 36/54 (66.7%) | 0.6250 | 8,449 | 30/54 (55.6%) | 0.5000 | 9,013 | 54 API calls; regresses on confirm |
| **B2. InkyMini Routed Tracks** | 39/54 (72.2%) | 0.7396 | 23,850 | 37/54 (68.5%) | 0.7083 | 24,440 | 60 API calls; Visual+Narrative LoRA |
| **B3. InkyMini Adaptive TRM** | 44/54 (81.5%) | 0.7917 | 18,549 | 44/54 (81.5%) | 0.7917 | 17,890 | 55 / 54 API calls; **p=0.03125** |
| **C. Base Bonsai 2.5 27B** (RTX 5080) | 20/54 (37.0%) | 0.2917 | 6,235 | 18/54 (33.3%) | 0.2604 | 6,373 | **0 API calls**; local PTQ1_0 GGUF |
| **D. Adapted Bonsai 2.5 27B** (Staged LoRA) | 46/54 (85.2%) | 0.8333 | 3,878 | 44/54 (81.5%) | 0.7917 | 3,926 | **0 API calls; +53.1 to +54.2 pts, p=0.03125** |
| **F. Dory-Controlled InkyMini** (XDNA2 NPU) | 36/54 (66.7%) | 0.6250 | 12,710 | 34/54 (63.0%) | 0.5833 | 13,676 | 54 API calls; -59% to -63% tok |
| **G. Dory-Controlled Bonsai 2.5 27B** | 40/54 (74.1%) | 0.7083 | 4,807 | 37/54 (68.5%) | 0.6562 | 4,862 | **0 API calls**; +35.2 pts vs Base Bonsai |
| **H1. Dory Joint (Zero-Shot NPU)** | 40/54 (74.1%) | 0.7083 | 4,807 | 37/54 (68.5%) | 0.6562 | 4,862 | **0 API calls** (local-prior bias); beats Base Inky |
| **H2. Calibrated Joint (Bonsai + InkyMini)** | 49/54 (90.7%) | 0.8958 | 5,129 | 50/54 (92.6%) | 0.9167 | 5,259 | **6 API calls (-88.9%); 92.6% confirm, p=0.03125** |
| **J1. Privileged Ceiling (InkyMini Only)** | 44/54 (81.5%) | 0.7917 | 0 | 44/54 (81.5%) | 0.7917 | 0 | Oracle over InkyMini Base + Specialists |
| **J2. Privileged Ceiling (Joint Bonsai+Inky)** | 51/54 (94.4%) | 0.9375 | 0 | 52/54 (96.3%) | 0.9583 | 0 | Oracle union across BOTH model families |

### 2.2 EvalMath World-Cluster Exact Sign-Flip Tests (`neon_dev` & Sealed `neon_confirm`)

All statistical comparisons group strictly by independent game world (`n = 6` clusters per split; 9 correlated cases per world averaged inside each cluster before exact `2^6` sign-flip testing via `spiral_ln.evaluation_finite_sample.signflip_cluster_p`):

| Split | Comparison | Independent Worlds | Mean Root Effect | Exact `p` | Method |
| --- | --- | ---: | ---: | ---: | --- |
| `neon_dev` | `routed_vs_base` | 6 (54 cases) | `11/54` (+0.2037) | `1/32` (0.03125) | `exact_cluster_sign_flip` |
| `neon_dev` | `adaptive_trm_vs_base` | 6 (54 cases) | `8/27` (+0.2963) | `1/32` (0.03125) | `exact_cluster_sign_flip` |
| `neon_dev` | `dory_arm_f_vs_base` | 6 (54 cases) | `4/27` (+0.1482) | `1/16` (0.06250) | `exact_cluster_sign_flip` |
| `neon_dev` | `specialists_all_vs_base` | 6 (54 cases) | `4/27` (+0.1482) | `1/16` (0.06250) | `exact_cluster_sign_flip` |
| `neon_dev` | `bonsai_adapted_vs_base` | 6 (54 cases) | `13/27` (+0.4815) | `1/32` (0.03125) | `exact_cluster_sign_flip` |
| `neon_dev` | `arm_g_vs_bonsai_base` | 6 (54 cases) | `10/27` (+0.3704) | `1/32` (0.03125) | `exact_cluster_sign_flip` |
| `neon_dev` | `arm_h_vs_inky_base` | 6 (54 cases) | `2/9` (+0.2222) | `1/32` (0.03125) | `exact_cluster_sign_flip` |
| `neon_dev` | `arm_h_vs_bonsai_base` | 6 (54 cases) | `10/27` (+0.3704) | `1/32` (0.03125) | `exact_cluster_sign_flip` |
| `neon_dev` | `arm_h2_calibrated_vs_inky_base` | 6 (54 cases) | `7/18` (+0.3889) | `1/32` (0.03125) | `exact_cluster_sign_flip` |
| `neon_dev` | `arm_h2_calibrated_vs_bonsai_base` | 6 (54 cases) | `29/54` (+0.5370) | `1/32` (0.03125) | `exact_cluster_sign_flip` |
| `neon_confirm` (sealed) | `routed_vs_base` | 6 (54 cases) | `1/9` (+0.1111) | `1/16` (0.06250) | `exact_cluster_sign_flip` |
| `neon_confirm` (sealed) | `adaptive_trm_vs_base` | 6 (54 cases) | `13/54` (+0.2407) | `1/32` (0.03125) | `exact_cluster_sign_flip` |
| `neon_confirm` (sealed) | `dory_arm_f_vs_base` | 6 (54 cases) | `1/18` (+0.0556) | `1/2` (0.50000) | `exact_cluster_sign_flip` |
| `neon_confirm` (sealed) | `bonsai_adapted_vs_base` | 6 (54 cases) | `13/27` (+0.4815) | `1/32` (0.03125) | `exact_cluster_sign_flip` |
| `neon_confirm` (sealed) | `arm_g_vs_bonsai_base` | 6 (54 cases) | `19/54` (+0.3518) | `1/32` (0.03125) | `exact_cluster_sign_flip` |
| `neon_confirm` (sealed) | `arm_h_vs_inky_base` | 6 (54 cases) | `1/9` (+0.1111) | `1/16` (0.06250) | `exact_cluster_sign_flip` |
| `neon_confirm` (sealed) | `arm_h_vs_bonsai_base` | 6 (54 cases) | `19/54` (+0.3518) | `1/32` (0.03125) | `exact_cluster_sign_flip` |
| `neon_confirm` (sealed) | `arm_h2_calibrated_vs_inky_base` | 6 (54 cases) | `19/54` (+0.3518) | `1/32` (0.03125) | `exact_cluster_sign_flip` |
| `neon_confirm` (sealed) | `arm_h2_calibrated_vs_bonsai_base` | 6 (54 cases) | `16/27` (+0.5926) | `1/32` (0.03125) | `exact_cluster_sign_flip` |

### 2.3 Experiment-Selection Controllers on `LUDO-GAR-02` (`24` Dev & `24` Sealed Confirm Worlds) and `EvalMath GAR-01` (`16` Dev Worlds)

Every controller operates under an identical **4-experiment episode budget** (`fixed_candidate` uses 1 experiment). Locked stress oracles are never visible to any actor.

| Policy / Arm | `LUDO-GAR-02 dev` (24w) | Dev Mean Gain | Dev Mean Work | `LUDO-GAR-02 confirm` (24w) | Confirm Mean Gain | Confirm Mean Work | `EvalMath GAR-01` (16w) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **J. Exhaustive Oracle Ceiling** | 23/24 (95.8%) | 0.8584 | 0.0 | 23/24 (95.8%) | 0.8640 | 0.0 | 15/16 (0.6521) |
| **I. UCB Info-Gain (Scripted)** | 23/24 (95.8%) | 0.8584 | 4,800.5 | 23/24 (95.8%) | 0.8640 | 4,295.2 | 15/16 (0.6521) |
| **I. Round-Robin (Scripted)** | 23/24 (95.8%) | 0.8584 | 4,800.5 | 23/24 (95.8%) | 0.8640 | 4,295.2 | - |
| **I. Audit-First (Scripted)** | 23/24 (95.8%) | 0.8292 | 3,122.9 | 23/24 (95.8%) | 0.8321 | 2,733.1 | 15/16 (0.6521) |
| Static Fixed Candidate (1 exp) | 23/24 (95.8%) | 0.8202 | 1,013.9 | 23/24 (95.8%) | 0.8276 | 918.3 | 15/16 (0.6479) |
| **Lane C: Dory 1.0 4B (`loops=2`, XDNA2 NPU)** | 21/24 (87.5%) | 0.7264 | 1,958.8 | 21/24 (87.5%) | 0.7390 | 1,698.2 | 15/16 (0.6521) |
| Random Selection | 16/24 (66.7%) | 0.5234 | 3,691.0 | 20/24 (83.3%) | 0.7210 | 3,113.0 | 9/16 (0.3551) |
| Smoke-Greedy (Mutant Trap) | 12/24 (50.0%) | 0.4451 | 992.4 | 12/24 (50.0%) | 0.4508 | 899.3 | - |
| **RQ-16: Distilled DataGoblin-Agonist Student** (`0.135 ms/dec`) | 23/24 (95.8%) | 0.8584 | 4,800.5 | 23/24 (95.8%) | 0.8640 | 4,295.2 | - |
| **RQ-16: Dory `myopic_depth1` (`loops=2`, XDNA2 NPU)** | 23/24 (95.8%) | 0.7575 | 0.0 | - | - | - | - |

**EvalMath Cluster Sign-Flip Tests on Sealed `LUDO-GAR-02 confirm` (`24` independent worlds):**
- `dory_npu_loops2` vs `smoke_greedy`: mean gain delta **`+0.28824`**, **`p = 0.011649`** (`233/20001`)
- `ucb_info_gain` vs `fixed_candidate`: mean gain delta **`+0.03643`**, **`p = 0.000300`** (`2/6667`)
- `dory_npu_loops2` vs `random`: mean gain delta `+0.01798`, `p = 0.836758` (Dory wins `21/24` vs `20/24` with `-45.4%` simulation work)

### 2.4 Dory 1.0 4B 7-Way Controller Ablations on Live AMD XDNA2 NPU (`8` LUDO-GAR-02 Worlds)

| Ablation Variant | Successes | Mean Verified Gain | Mean Work Spent | Key Causal Takeaway |
| --- | ---: | ---: | ---: | --- |
| `ablate_myopic_depth1` | 8/8 (100.0%) | 0.79595 | 2,190.1 | Compact myopic prompt beats verbose multi-step planning on 4-step horizon |
| `full_loops2` | 7/8 (87.5%) | 0.72862 | 1,926.8 | Default Dory `loops=2` recurrence with memory, uncertainty & receipts |
| `ablate_no_uncertainty` | 6/8 (75.0%) | 0.60500 | 2,073.1 | Removing uncertainty estimates drops gain by `-0.1236` |
| `ablate_loops4` | 6/8 (75.0%) | 0.55422 | 2,027.2 | Over-looping (`loops=4`) degrades below native `loops=2` sweet spot |
| `ablate_loops1` | 2/8 (25.0%) | 0.21734 | 871.4 | Disabling recurrence (`loops=1`) collapses success to `25%` (`-0.5113` gain) |
| `ablate_no_memory` | 0/8 (0.0%) | 0.00000 | 125.0 | Removing episode memory causes total controller collapse (`0/8`) |
| `ablate_no_receipts` | 0/8 (0.0%) | 0.00000 | 175.2 | Removing earlier research receipts causes total controller collapse (`0/8`) |

---

## 3. Long-Context Laboratory Notebooks & Native External `gameautoresearch` (Hex-13)

### 3.1 Long-Context Scaling vs Memory Compression (`RQ-11` Tagged vs `RQ-12` Hard Untagged Multi-Hop)

- **Inkling-2-Mini (`:peft:65536:free`, `$0.00`) Real Context Scaling:**
  - `RQ-11` (tagged notebooks): `3/3` at `6,200`, `12,900`, `26,300`, and `53,000` real tokens.
  - `RQ-12` (hard untagged multi-hop revision overrides): **`2/2` at `4,090`, `16,884`, `33,938`, and `58,163` real tokens**.
- **Memory Strategy Separation at ~16K Context (`RQ-11` vs `RQ-12`):**

| Memory Strategy | `RQ-11` Tagged Pass (6 dims) | `RQ-11` Mean Prompt Tok | `RQ-12` Untagged Multi-Hop Pass (4 dims) | `RQ-12` Mean Prompt Tok |
| --- | ---: | ---: | ---: | ---: |
| `full_context` | `6/6` (100%) | `25,698.5` | **`4/4` (100%)** | `16,882.0` |
| `selective_retrieval` | `6/6` (100%) | `483.3` | `3/4` (75%) | `340.0` |
| `compacted_history` | `6/6` (100%) | `258.5` | **`0/4` (0%)** | `138.0` |
| `periodic_summary` | `6/6` (100%) | `297.5` | **`0/4` (0%)** | `458.0` |

### 3.2 Bonsai 2.5 27B Independent Inference vs Training Context Feasibility (RTX 5080 16 GB WDDM)

| Context | Inference Feasible (`llama-prism`) | Inference VRAM | Prefill / Decode tok/s | Power | Exact Needle | Training Feasible (`bonsai_gym` PTQ1_0 LoRA) | Training Peak Alloc / Step Time |
| ---: | --- | ---: | ---: | ---: | --- | --- | --- |
| `1,024` | - | - | - | - | - | **YES** | 7,977.3 MiB / 10.86s (94.3 tok/s) |
| `2,048` | - | - | - | - | - | **YES** | 9,870.0 MiB / 16.57s (123.6 tok/s) |
| `4,096` | **YES** (`3,650` tok) | 6,160 MiB | 998.2 / 74.6 | 102.9 W | PASS | **NO (OOM)** | OOM at `13667.0` MiB |
| `8,192` | **YES** (`7,591` tok) | 6,298 MiB | 1105.2 / 75.3 | 144.0 W | PASS | **NO (OOM)** | Above 4K OOM frontier |
| `16,384` | **YES** (`15,418` tok) | 6,572 MiB | 1174.8 / 67.5 | 159.0 W | PASS | **NO (OOM)** | Above 4K OOM frontier |
| `32,768` | **YES** (`31,102` tok) | 7,120 MiB | 1070.7 / 60.1 | 152.8 W | PASS | **NO (OOM)** | Above 4K OOM frontier |
| `65,536` | **YES** (`63,038` tok) | 8,216 MiB | 903.6 / 56.2 | 75.3 W | PASS | **NO (OOM)** | Above 4K OOM frontier |

**Arm E — Bonsai 2.5 27B Long-Context Lab Notebook Study (`best_lora` on RTX 5080):**
- Full-context scaling across 4K, 8K, 16K, 32K, and 64K (`58,189` tok): **`3/3` (`100%`) at EVERY context length** (`4.39s -> 8.10s -> 16.28s -> 34.43s -> 80.20s`).
- Tagged 6-dimension notebooks (16K): **`full_context` `6/6` (`14,833` tok, `18.1s`)** beats `selective_retrieval` `5/6` (`498` tok), `compacted_history` `5/6` (`232` tok), and `periodic_summary` `5/6` (`270` tok).
- Hard untagged multi-hop revision overrides (16K): **`full_context` `4/4` (`100%`, `14,774` tok)** > `selective_retrieval` `3/4` (`75%`, `344` tok) > `compacted_history` **`0/4`** = `periodic_summary` **`0/4`**.
- Staged PTQ1_0 LoRA progression on `dev` (`27` cases, `reload_matches=true`): Base `9/27` (`0.2500`) -> Stage 1 `stage1_original` (`24` steps, `216` orig train) **`22/27` (`0.7917`)** -> Stage 2 `stage2_orig_plus_inky_nb` (`30` steps, `403` rows) `21/27` (`0.7500` `dev`, **`46/54` = `0.8333` `neon_dev`**).

### 3.3 External `gameautoresearch` Inventory & Native Hex-13 Results

- Audited all 7 upstream game environments (`clash`, `doudizhu`, `generals`, `pokemon`, `polytopia`, `tavern`, `hex`) preserving upstream licenses and contracts (`benchmarks/neon-ludo-01-manifests/external_gar_inventory.json`).
- Executed the **real native PyTorch CPU `simulators/hex` (`HexGames`, `hex13-no-swap-research-v1`)** — `15/15` upstream tests passing on CPU (`CUDA_VISIBLE_DEVICES=""`), zero approximations:
  - `reference` (upstream shortest-path): `83.33` (`Elo -1230`, `0` breaches) on Wave-2 panel; `90.0` (`Elo -1080`) on Lane-C panel.
  - **`tactical_lookahead_k4` (promoted incumbent):** **`96.67` (`Elo -840`, `0` clock breaches <= 80 ms)**.
  - `tactical_lookahead_k8` (unpruned): `100.0` (`Elo -410`) **REJECTED** due to `15` move-clock breaches (`>80 ms`).
  - Upstream PyTorch CPU self-play RL starter (`RQ-09b`): `45` waves / `1,440` self-play games in `45s` CPU -> `panel_score = 20.0` (100% vs `random`).
  - `RQ-14a` single-batch ply-2 optimization: cut latency `-21.6%` (`67.3 -> 52.8 ms`) and breaches `-71.4%` (`98 -> 28`), still `>0` breaches under host contention -> `0/4` promoted (negative result preserved).
  - `RQ-15a` anytime deadline-guarded `k=8/10`: `0/3` promoted (`max 161-175 ms` under CPU contention; negative result preserved).

---

## 4. Heterogeneous Compute Utilization, Hardware Telemetry & Billing Audit

| Compute Lane | Hardware | Workload Executed | Measured Utilization / Telemetry | Spend |
| --- | --- | --- | --- | ---: |
| **Lane A (API)** | Tinker Cloud (`Inkling-2-Mini:peft:65536:free`) | 3 rank-16 LoRAs (48 train ex each), `dev`/`neon_dev`/`neon_confirm` evals, `216/216` train teacher rollouts (`188/216` verified), Waves 1–5 loops | `648` cached calls; `920,303` prompt + `259,952` completion tok; discovered `max_concurrent_training_clients = 2` | **`$0.0000`** |
| **Lane B (GPU)** | NVIDIA RTX 5080 Laptop (16 GB VRAM / WDDM) | Bonsai 2.5 27B (`Ternary-Bonsai-2.5-27B-PTQ1_0.gguf`, 5.99 GB `qwen35`) | COMPLETED (max infer ctx=65,536, Base `neon_dev`=0.2917, Adapted `neon_dev`=0.8333) | `$0.00` |
| **Lane C (NPU)** | AMD Ryzen AI 9 365 XDNA2 (`aie2p`) | Dory 1.0 4B controller (`npu-deli-runner`), parity verification, GAR-01, LUDO-GAR-02 dev+confirm, Hex-13, 7-way ablations, Arm F, RQ-16 `myopic_depth1` | `438` Lane-C + `48` Arm-F/Confirm + `96` RQ-16 NPU calls; `12.78x` vs CPU (`cos=0.9974`); `1` explicit CPU fallback recorded; **`0 MiB` RTX 5080 VRAM delta** | `$0.00` |
| **CPU Verification** | Host CPU (bounded `torch.set_num_threads(2-6)`) | Repaired GAR-01, LUDO-GAR-02 real `elapsed_us` profiling, native Hex-13 (`HexGames`), SweepWeave validator, EvalMath exact cluster sign-flip tests, distilled Agonist student | 19/19 LudoJinn/Federation tests (`4.7s`); 15/15 upstream Hex tests; 43/43 EvalMath GAR-01 tests; live dashboard on `:18790` with hourly snapshots | `$0.00` |

---

## 5. DataGoblin 10-Lane Verified Training Corpus & Rights Handoff

- **Total Verified Training Records:** **`502`** (`1424.5 KiB` scrubbed JSONL, `~348,165` estimated tokens)
- **Quarantined Evaluation Records (strictly excluded from training & repo training lanes):** `443` (`dev`, `test`, `routing_test`, `neon_dev`, `neon_confirm`, `confirm`)
- **Cross-Repo Deduplication & Contamination Audit:** `Scanned 12 DataGoblin manifests/shards (7029 unique keys/hashes); cross_repo_overlaps=0, internal_dups=0, eval_violations=0.`
- **Schema-Compliant Handoff:** `benchmarks/neon-ludo-01-datagoblin-lanes/data_corpus_handoff.json` (`DataCorpusHandoff v1`, `evaluation_items_exported_to_training: false`, `larger_model_training_permitted: false`)

| DataGoblin Lane | Records | Scrubbed Bytes | Est. Tokens | Scrubbed File SHA-256 (prefix) |
| --- | ---: | ---: | ---: | --- |
| `agonizing_trajectories.jsonl` | 13 | 172,903 | 39,857 | `3b57befe0eba3c98...` |
| `creative_mechanics_induction.jsonl` | 18 | 31,154 | 7,428 | `365e33fac8447682...` |
| `cross_model_disagreement_adjudication.jsonl` | 39 | 83,194 | 19,791 | `ebf2b1185e2e2391...` |
| `dory_controller_observations_actions.jsonl` | 48 | 201,946 | 46,808 | `7106476a9cf85e57...` |
| `experiment_proposals_predictions.jsonl` | 23 | 40,590 | 9,572 | `8351ced7a853ac10...` |
| `long_context_lab_notebooks.jsonl` | 65 | 75,176 | 17,895 | `ef2b78dc806403c7...` |
| `optimization_attempts.jsonl` | 12 | 21,054 | 4,937 | `4c6a33745b2aa0d3...` |
| `repair_trajectories.jsonl` | 35 | 74,073 | 17,634 | `63003214b66c1f9d...` |
| `research_taste_annotations.jsonl` | 21 | 30,194 | 7,190 | `b79158daab75f337...` |
| `verified_game_dev_solutions.jsonl` | 228 | 728,356 | 177,053 | `e69d358be6ebd491...` |

---

## 6. Adapter Checkpoints, Tinker URIs & Artifact Hashes

- **Free-Tier InkyMini Rank-16 Specialist LoRAs (`$0.00`, 48 train examples each):**
  - `systems`: `tinker://1951928f-3e24-5641-bee9-9136d4b9b612:train:0/sampler_weights/neon-ludo-systems-free-r1`
  - `visual`: `tinker://1951928f-3e24-5641-bee9-9136d4b9b612:train:1/sampler_weights/neon-ludo-visual-free-r1`
  - `narrative`: `tinker://e264f1ee-4636-5cba-9512-c98df286432e:train:0/sampler_weights/neon-ludo-narrative-free-r1`
- **Per-Skill Adaptive TRM Allocator (`dev`-fitted):** `neon_trm_allocator.npz` (`44/54` = `0.7917` on both `neon_dev` and sealed `neon_confirm`)
- **Distilled DataGoblin-Agonist Student (`train`-only):** `agonist_student_gar02_v1.json` (SHA-256: `7408d51fbbcaefb8d77cc731...`)
- **Bonsai 2.5 27B `stage1_adapter_gguf`:** `6b22ae99a6d1f93193866e07e66673e78c93cc5745f582542a3361900b47ca7d`
- **Bonsai 2.5 27B `stage1_adapter_safetensors`:** `417d10c29e45acd05b94b7162f9db450ba437215807ff1e8d9a444ccd466db1e`
- **Bonsai 2.5 27B `stage2_adapter_gguf`:** `4d6f017fba204345217759f1e7286a4225451195a6cf53e876f8f180fd4d41a5`
- **Bonsai 2.5 27B `stage2_adapter_safetensors`:** `3db2d78d664d44df38b719175285053b6fc3bae53a8e3377fc86ac774b4ac5ca`
- **Bonsai 2.5 27B `best_lora`:** `<CAMPAIGN_ROOT>\checkpoints\bonsai_25_27b\stages\stage1_original\adapter.gguf`
- **Published Hugging Face Adapter Repository (>100 MB checkpoints):** https://huggingface.co/AlephFunk/neon-ludo-01-bonsai-2.5-27b-lora
  - `stage1_original/adapter.gguf` (`217.6 MB`, SHA-256 `6b22ae99a6d1f931...`): https://huggingface.co/AlephFunk/neon-ludo-01-bonsai-2.5-27b-lora/resolve/main/stage1_original/adapter.gguf
  - `stage1_original/adapter.safetensors` (`217.7 MB`, SHA-256 `417d10c29e45acd0...`): https://huggingface.co/AlephFunk/neon-ludo-01-bonsai-2.5-27b-lora/resolve/main/stage1_original/adapter.safetensors
  - `stage2_orig_plus_inky_nb/adapter.gguf` (`217.6 MB`, SHA-256 `4d6f017fba204345...`): https://huggingface.co/AlephFunk/neon-ludo-01-bonsai-2.5-27b-lora/resolve/main/stage2_orig_plus_inky_nb/adapter.gguf
  - `stage2_orig_plus_inky_nb/adapter.safetensors` (`217.7 MB`, SHA-256 `3db2d78d664d44df...`): https://huggingface.co/AlephFunk/neon-ludo-01-bonsai-2.5-27b-lora/resolve/main/stage2_orig_plus_inky_nb/adapter.safetensors

---

## 7. Ranked Queue of Unresolved Research Questions (Next Campaign Horizon)

All 16 original & spawned campaign questions (`RQ-01` through `RQ-16`) reached completion or documented evidence ceilings. The ranked follow-on queue for NEON-LUDO-02:

| Rank | ID | Family | Research Question | Next Action / Unlock Condition |
| ---: | --- | --- | --- | --- |
| 1 | `RQ-17` | `bonsai_math_distill` | Can a Stage-3 Bonsai 2.5 27B LoRA explicitly upweighting verified Inkling `game_design_math` & `performance` reasoning traces close Bonsai's sole remaining `0.00` gap on `neon_confirm` `game_design_math` (`44/54 -> 52/54` locally at `0` API calls)? | Curate `game_design_math` + `performance` chain-of-thought teachers & run 40-step Stage-3 QLoRA on RTX 5080 |
| 2 | `RQ-18` | `dory_npu_distillation` | Can fine-tuning Dory 1.0 4B (or a 100M–500M looped Agonist controller on XDNA2 NPU) on our 10-lane corpus eliminate Arm H1's zero-shot local-option bias (`37/54` -> `50/54`) and Arm F's misrouting of `game_design_humanities`? | Pass `DataCorpusHandoff v1` through DataGoblin Agonist-03 review gate and train looped NPU controller |
| 3 | `RQ-19` | `ludojinn_performance_char` | Can distilling `RQ-08` (`character_design` `6/6`) and `RQ-14b` (`art_assets`) trajectories into Inkling-2-Mini LoRAs lift standalone cloud InkyMini past `0.85` macro without prompt checklists? | Train rank-16 InkyMini LoRA v2 on free tier using verified Wave 1–5 repair trajectories |
| 4 | `RQ-20` | `gameautoresearch_hex13` | Can a compiled C++/Numba Hex-13 shortest-path kernel or GPU-batched MCTS hit `100.0` (`Elo > -410`) under `10 ms/move` (`0` breaches) and execute the remaining 6 upstream `gameautoresearch` simulators on Linux/WSL? | Run Linux/WSL container with Rust/Node/JAX toolchains for `clash`, `doudizhu`, `generals`, `pokemon`, `polytopia`, `tavern` |
| 5 | `RQ-21` | `ludo_gar02_real_runtime` | How do controllers rank when `LUDO-GAR-03` scores **real measured wall-clock `elapsed_us`** instead of synthetic `work_units`, given `RQ-15b`'s `save_load_invariants` inversion? | Build noise-robust multi-trial wall-time verifier oracle in `LUDO-GAR-03` |
| 6 | `RQ-22` | `bonsai_long_ctx_train` | Can host-offloaded optimizer states + sequence parallelism push Bonsai 2.5 27B PTQ1_0 LoRA training beyond the 2K WDDM cap to 8K–16K on 16 GB RTX 5080? | Profile CPU-offloaded AdamW + Flash/GDN chunked backward in `bonsai_gym` |
