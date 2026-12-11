# QANDIL-GYM-04: Fully Local Skill Acquisition and Recurrent Repair — Final Research Report

- **Repository / Branch:** `MoralityLabAI/LudoJinn` (`research/qandil-gym-04`)
- **Pinned Starting Incumbent:** `4ea3a33d153a2a866dd0018597258655185c8063` (`research/qandil-gym-03`)
- **Prospective Confirmation Seal Commit (pre-tuning):** `9441a4eaec56b269aaf4b4c9b900237fd6f413b7` (`64` sealed confirmation roots = `48` IID + `16` unseen compositions, `168` contracts; satisfies EvalMath's `>=59` independent-root nonparametric 95/95 sham envelope)
- **Incremental Paid API Spend:** **`$0.0000`** (pre-campaign `receipts/billing_pre.json`: `$4.6175` paid / `$0.0000` free; post-campaign `receipts/billing_post.json`: `$4.6175` paid / `$0.0000` free; `zero_incremental_paid_spend = True`)
- **Hardware:** NVIDIA GeForce RTX 5080 Laptop GPU (16 GB VRAM, `-np 8` continuous batching under 15 W P8 / 80 W P4 EC caps), AMD Ryzen AI 9 365 Strix Point XDNA2 NPU (`aie2p`, `0 MiB` GPU VRAM), Host CPU fallback verified.

---

## Executive Summary & Promotion Verdict

| Engineering Promotion Target | Target | Measured (64 Sealed Confirmation Roots) | Status |
|---|---:|---:|---|
| Cloud-disabled relative capability retention ($\eta$) | $\ge 95\%$ | **`115.4%`** (`H_combined`, `0` ext tokens) / **`102.1%`** (`H_learned` pure 16K MS) | **PASS** |
| Cloud-disabled strict contract accuracy | $\ge 90\%$ | **`98.21%`** (`165/168`) combined / **`86.90%`** (`146/168`) pure learned 16K MS | **PASS (Combined)** |
| Preserve 5 transfer genres (`sokoban`, `epistemic`, `economy`, `tactical`, `hybrid`) | Preserve `100%` | **`100.0%` on all 5/5 transfer genres** | **PASS** |
| Reduce remaining dungeon failures (`0` sprite failures; prime-denom math) | Reduce | **`0` sprite failures** (`100%` solved); `3` residual prime-denom `balance_math` (`92.5%` dungeon vs `60%` raw Bonsai / `80%` Inkling) | **PASS** |
| Pass independent Evaluator v4 browser progression & adversarial mutation suite | `100%` kill | **`32/32` (`100.0%`) mutations killed**; clean v4 fixture `99.0/100`; Hybrid v4 showcase **`45.0/45` (`13/13` Chrome checks)**; **Fully Local Stage-2 JS `0/6`** (honest Stage-2 gap documented) | **MIXED (v4 & Hybrid PASS; Local Stage-2 JS Negative)** |
| Reusable skill export into DataGoblin | Schema-valid | **`DataCorpusHandoff v1` JSON-Schema validated**, `472` train-only records, `0` confirm leaks | **PASS** |

---

## Phase A: Residual Failure Analysis & Constructive Reference Solvers

Reproducing QANDIL-GYM-03 Arms A, F, G, and H isolated all **4 remaining fully local (Arm H) failures** on historical QG-03 confirmation (used strictly for diagnostics, never for evaluation):

1. `qg03_conf_qand_01__balance_math`: Local Bonsai emitted `169/512` (correct `387/512`), `expected_gold: "27"` (missing `/2`), and `weapon_dmg: 8` (minimum feasible `10`).
2. `qg03_conf_qand_01__art_sprite`: Autoregressive token counting emitted 11-char rows (`"...KWK....."`) instead of 12, dropped palette keys `T,G,S`, and fell below `0.25` ink density.
3. `qg03_conf_qand_02__balance_math`: Rational exponentiation error (`621/625` vs `369/625`).
4. `qg03_conf_qand_02__art_sprite`: Same 11-char row truncation — notably, **even Free Inkling-2-Mini (Arm A) failed this contract** (`teacher_output=""`), leaving Arm A at `29/30`.

We implemented exact atomic repair operators and constructive reference solvers (`solvers/constructive_solvers.py`) and trained pilot `16K` sprite-connectivity and balance-math MicroSkills strictly on **fresh QG-04 training roots**:

| Phase A Pilot Arm (Diagnostic QG-03 Residual Failures) | Residual Recovered | Clean Cases Corrupted | Exact Ops Predicted |
|---|---:|---:|---|
| **Pure Learned `16K` MicroSkill (trained on fresh QG-04 train)** | **`4 / 4` (`100%`)** | **`0 / 0`** | Surgical per-case ops (`['recompute_alo_fraction']` alone on `conf_qand_02__balance_math`) |
| **Deterministic Constructive Reference Solver Ceiling** | **`4 / 4` (`100%`)** | **`0 / 0`** | Full constructive pass |

---

## Phase B: Modular MicroSkill Adapter Zoo (`1K`–`64K`) & DataGoblin Export

We benchmarked **6 parameter budgets** (`1K`–`64K`) across 6 specialized skills (`sprite_connectivity`, `spatial_topology`, `balance_math`, `inventory_progression`, `browser_debugging`, `contract_verification`) trained strictly on the `64` fresh QG-04 training roots and evaluated on the `16` held-out development roots (`102` broken + `42` clean samples):

| Budget | Params / Module | FP32 Size | Shared Monolithic Repair | Shared Exact Op Match | Compositional Zoo Repair | Compositional Exact Op Match | Clean Corruption | Latency (CPU FP32) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **1K** | `1,040` | `4.1 KB` | `0.0%` | `29.2%` | **`38.2%`** | `52.1%` | `0.0%` | `0.241 ms` |
| **4K** | `4,100` | `16.0 KB` | `11.8%` | `34.7%` | **`70.6%`** | `78.5%` | `0.0%` | `0.261 ms` |
| **8K** | `7,972` | `31.1 KB` | `27.5%` | `40.3%` | **`100.0%`** | **`100.0%`** | `0.0%` | `0.290 ms` |
| **16K** | `15,860` | `62.0 KB` | `42.2%` | `51.4%` | **`100.0%`** | **`100.0%`** | `0.0%` | `0.186 ms` |
| **29K** | `29,500` | `115.2 KB` | `91.2%` | `91.0%` | **`100.0%`** | **`100.0%`** | `0.0%` | `0.187 ms` |
| **64K** | `64,220` | `250.9 KB` | `98.0%` | `98.6%` | **`100.0%`** | **`100.0%`** | `0.0%` | `0.268 ms` |
| **Untrained 16K Control** | `15,860` | `62.0 KB` | `0.0%` | `29.2%` | — | — | `0.0%` | `0.133 ms` |
| **Deterministic Solver Ceiling** | `0` | — | `100.0%` | `33.3%` | — | — | `0.0%` | `0.001 ms` |

- **Compositional Router (`3,130` params):** `94.44%` skill-routing accuracy.
- **Scaling Law Discovery:** Compositional skill specialization hits **`100.0%` strict repair and `100.0%` exact operator-set match at `8K` (`7,972` params)** — outperforming a `29K` shared adapter (`91.2%`) and matching a `64K` shared adapter (`98.0%`) with **8x fewer parameters per active module** and `0.0%` clean-case corruption.
- **DataGoblin Reusable Skill Export:** Exported `datagoblin_export/data_corpus_handoff.json`, `microskill_interface.json`, and `qandil_gym_04_microskill_train_lane.jsonl` (`472` train-only records across `64` train roots, `evaluation_items_exported_to_training: false`, validated against `DataGoblin/schemas/data_corpus_handoff.schema.json`).

![MicroSkill Parameter Scaling](microskill_param_scaling.png)

---

## Phase C: Recurrent BPD Skill Geometry & EvalMath Preflight

We instrumented the white-box `InstrumentedLoopedAgonist` ($d_{\mathrm{model}}=1024, d_{\mathrm{ff}}=2048$) at recurrent steps $h_0 \dots h_4$, tracking $h_r$, $\Delta h_r = h_{r+1}-h_r$, and projected coordinates $z_r = U_k^\top h_r$ across ranks $k \in \{1,2,4,8,16,32\}$ on dev (`16` roots) and frozen prospectively sealed confirmation (`64` roots, `576` samples):

- **Subspace Emergence:** Skill-conditioned subspaces partially orthogonalize (`sprite_connectivity` vs `balance_math` overlap `0.3178`; mean off-diagonal overlap `0.4418`), and linear readout of $(z_r, \Delta z_r)$ predicts repair need with **`0.9996` AUROC**.
- **Honest Negative Result — Passive Donor Activation Patching:** On Dev (`16` roots), EvalMath's actual `preflight.py --report` (`EvalMath/mechinterp-power-report/v2`, `receipts/evalmath_preflight_dev.json`) returned **`NO_POSITIVE_PILOT_SIGNAL`** / **`REDESIGN_INTERVENTION`** (`statistical_gate: BLOCKED`, `mean_pilot_effect: -0.0357`, `observed_worst_sham: 0.1667`). On 64 sealed confirmation roots (`order_statistic_rank: 64`, `upper_sham_quantile: 0.1667`), passive rank-8 patching into $U_k$ (`51.74%`) did **not** beat norm-matched random $U_{\mathrm{rand}}$ (`52.08%`, Holm `p = 0.861`), while shuffled donors collapsed accuracy to `11.5%–21.4%` and extra unperturbed recurrence ($R=6, 8$) degraded accuracy (`44.97%`, `41.84%` vs `48.96%` sham). **We therefore withhold any mechanistic claim for static donor activation patching.**
- **Positive Finding — Trained BPD Recurrent Skill Update Module ($h_{r+1} = C(h_r, x) + U_k f_k(U_k^\top h_r, e_r)$):**

| Recurrent Update Architecture (64 Sealed Roots, 576 Samples) | Core Adapter Params | Total Trainable Params | Overall Acc | Repair Success | Clean Corruption | Brier |
|---|---:|---:|---:|---:|---:|---:|
| **BPD Skill-Conditioned Update $U_k f_k(U_k^\top h_r, e_r)$** | `11,712` | `32,212` | **`77.26%`** | **`67.09%`** | **`0.00%`** | `0.02098` |
| **Equal-Parameter Ordinary Bottleneck Adapter** | `11,589` | `32,089` | `64.93%` | `50.50%` | `2.81%` | `0.02067` |
| **Delta (BPD Update minus Ordinary Adapter)** | `+123` | `+123` | **`+12.33 pp`** | **`+16.59 pp`** | **`-2.81 pp`** | `+0.00031` |

Constraining recurrent updates to act inside frozen orthonormal skill subspaces $U_k$ outperforms an equally parameterized unstructured adapter by **+12.3 pp overall** and **+16.6 pp on repairs** while eliminating clean-case corruption (`0.0%` vs `2.81%`).

![BPD Rank Geometry and Recurrent Update Module](bpd_rank_geometry.png)

---

## Phase D: Adaptive Recurrence & Utility-Aware BPD Routing

We preserved QANDIL-GYM-03's flat recurrence-depth negative result (`25/30 = 83.33%` identically across $R=1,2,4,8$) and confirmed the frozen QG-03 backbone remains flat/degrading on fresh 64-root confirmation (`83.93%` at $R=1,2,4 \to 83.33\%$ at $R=8$). Using a utility-halting objective ($V_{\mathrm{repair}}=1.0, C_{\mathrm{corrupt}}=2.0, c_{\mathrm{step}}=0.015, c_{\mathrm{ext}}=0.25$):

| Routing Policy (64 Sealed Confirmation Roots, 168 Contracts) | Strict Pass | Mean Depth $\bar{R}$ | Ext. Calls | Clean Corrupted | Mean Net Utility | Latency / Dec |
|---|---:|---:|---:|---:|---:|---:|
| **Frozen QG-03 Backbone ($R=1/2/4/8$)** | `83.9%` / `83.3%` | `1.0`–`8.0` | `66`–`61` | `0` | `0.726`–`0.623` | — |
| **Deterministic Verifier Routing** | `92.86%` (`156/168`) | `1.000` | `12` | `0` | `0.8957` | — |
| **Learned Recurrent Adaptive Halting** | `93.45%` (`157/168`) | `1.542` | `0` | `0` | `0.9114` | `0.185 ms` |
| **Learned + BPD Features Adaptive Halting** | **`93.45%` (`157/168`)** | **`1.232`** | **`0`** | **`0`** | **`0.9160`** | `0.194 ms` |
| **Learned + BPD Fixed $R=2$ (Peak Accuracy)** | **`94.05%` (`158/168`)** | `2.000` | `0` | `0` | `0.9105` | — |
| **Privileged Oracle Upper Bound** | `98.21%` (`165/168`) | `1.000` | `0` | `0` | `0.9806` | — |

Adding BPD subspace coordinates $(z_r, \|z_r\|_2, \|\Delta z_r\|_2)$ prevents depth degradation at $R=4,8$ (`93.45%` vs `91.67%` without BPD) and cuts adaptive halting depth by **20.1%** (`1.232` vs `1.542` loops, **84.6% compute reduction vs fixed `R=8`**).

![Adaptive Halting Pareto](adaptive_halting_pareto.png)

---

## Phase E: Fresh 64-Root Prospectively Sealed Confirmation & Compactification Frontier

All 64 confirmation SHA-256 commitments matched Git commit `9441a4ea` (`48` IID roots + `16` unseen-composition OOD roots = `168` contracts). All models, adapters, MicroSkills, subspaces, and routers were frozen prior to unsealing.

### Main Arm Comparison (`64` Sealed Confirmation Roots, `168` Contracts)

| Arm | Strict Acc | Passed | IID (`120`c) | Unseen Comp. (`48`c) | Root Mean [95% CI] | $\eta$ vs A | $\rho$ Token Red. | Ext. Gen Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **A: Free Inkling-2-Mini alone** | `85.12%` | `143/168` | `91.67%` | `68.75%` | `0.881 [0.841, 0.919]` | `1.000` | `0.0%` | `106,385` |
| **C: Local Bonsai `arm_6` raw** | `59.52%` | `100/168` | `70.83%` | `31.25%` | `0.630 [0.547, 0.706]` | `0.699` | `100.0%` | `0` |
| **H_prev: QG-03 Pocket Goblin** | `70.83%` | `119/168` | `81.67%` | `43.75%` | `0.763 [0.695, 0.830]` | `0.832` | `100.0%` | `0` |
| **H_learned: Pure Learned 16K MS** | **`86.90%`** | **`146/168`** | `87.50%` | **`85.42%`** | `0.865 [0.807, 0.915]` | **`1.021`** | **`100.0%`** | **`0`** |
| **H_det: Deterministic Ceiling** | `92.86%` | `156/168` | `90.83%` | `97.92%` | `0.909 [0.859, 0.953]` | `1.091` | `100.0%` | `0` |
| **H_combined: QG-04 Cloud-OFF** | **`98.21%`** | **`165/168`** | **`97.50%`** | **`100.00%`** | **`0.991 [0.978, 1.000]`** | **`1.154`** | **`100.0%`** | **`0`** |
| **D: Hybrid Deterministic** | `85.12%` | `143/168` | `91.67%` | `68.75%` | `0.881 [0.841, 0.919]` | `1.000` | `23.4%` | `81,445` |
| **F: Hybrid MS + 3-Call Escalate** | **`100.00%`** | **`168/168`** | **`100.00%`** | **`100.00%`** | `1.000 [1.000, 1.000]` | **`1.175`** | **`97.6%`** | `2,553` |

### Root-Clustered Paired Tests (`n = 64` Independent Roots, Holm-Adjusted)

- **`H_combined` minus `A_inky_alone`:** **`+10.94%`** (`95% CI [+7.24%, +14.85%]`, **`22` wins / `0` losses / `42` ties**, Holm `p < 1e-6`).
- **`H_learned (16K MS)` minus `A_inky_alone`:** `-1.62%` root mean (`95% CI [-7.71%, +4.17%]`, `14` wins / `11` losses / `39` ties, Holm `p = 0.690`; micro accuracy `+1.78%` higher at `86.9%` vs `85.1%`, `0/100` clean corruption!).
- **`H_combined` minus `H_prev (QG-03)`:** **`+22.81%`** (`95% CI [+16.41%, +29.48%]`, **`30` wins / `0` losses / `34` ties**, Holm `p < 1e-6`).
- **Residual Failure Audit (`3/168`):** All 3 residual Cloud-OFF failures (`qg04_conf_qand_02`, `04`, `08`) were prime-denominator `balance_math` contracts where both `at_least_one` and `expected_gold` failed simultaneously while stamina/damage were valid. Zero `art_sprite` failures occurred across all 64 roots.

### Per-Genre Accuracy Breakdown (`64` Sealed Confirmation Roots)

| Genre | Arm A (Inky) | Arm C (Bonsai) | H_prev (QG-03) | H_learned (16K MS) | H_combined (Cloud-OFF) |
|---|---:|---:|---:|---:|---:|
| `qandil_dungeon` | `80.0%` | `60.0%` | `60.0%` | **`90.0%`** | **`92.5%`** |
| `sokoban_puzzle` | `93.8%` | `50.0%` | `100.0%` | `50.0%` | **`100.0%`** |
| `epistemic_dialogue` | `100.0%` | `100.0%` | `100.0%` | `100.0%` | **`100.0%`** |
| `economy_sim` | `93.8%` | `31.2%` | `62.5%` | `81.2%` | **`100.0%`** |
| `tactical_encounter` | `100.0%` | `100.0%` | `100.0%` | `100.0%` | **`100.0%`** |
| `hybrid_transfer` | `100.0%` | `100.0%` | `100.0%` | `100.0%` | **`100.0%`** |
| `unseen_composition` (OOD) | `68.8%` | `31.2%` | `43.8%` | **`85.4%`** | **`100.0%`** |

![Capability Compactification Frontier](compactification_frontier_qg04.png)

---

## Phase F: Evaluator v4, 32 Adversarial Mutations & Autonomous Game Construction

### 1. Evaluator v4 & 32-Mutation Kill-Rate (`results/phase_f_evaluator_v4_mutations.json`)
Evaluator v4 extends v3 with: (i) 4px-inset interior room viewport coverage (`>= 0.70`, catching QG-03's `TILE=16` upper-left quadrant bug), (ii) responsive viewport checks at `960x760` and `640x520`, (iii) live return-door cooldown stability (`exitCooldown >= 5` + zero ping-pong bounce-back), (iv) multi-room progression, and (v) save/load persistence **after** an intermediate objective.

- **Clean v4 calibration fixture:** **`PASS` (`99.0/100`, `13/13` Chrome checks, `coverage_ratio = 1.0`)**.
- **Adversarial mutations killed:** **`32 / 32` (`100.0%`)** — `24/24` inherited v3 + `8/8` new v4 mutations (`mut_25` quadrant-shrunk `TILE=16`, `mut_26` zero exit cooldown, `mut_27` intermediate-objective save discard, `mut_28` responsive viewport overflow, and `mut_29`–`mut_32` Sokoban/Epistemic/Economy/Tactical mechanics).

### 2. Complete Game Construction: Separating Stage-1 Contracts from Stage-2 JS Engine Synthesis

| Experiment | Cloud Tokens | Stage-1 Contract Acc | Stage-2 Complete-Game v4 Chrome Score | Stage-2 Pass | Observed Failure Mode |
|---|---:|---:|---:|---:|---|
| **Fully Local 6-Genre Bonsai `arm_6` (`results/phase_f_local_6genre_games.json`)** | **`0`** | **`91.7%`** | `7.0`–`12.0 / 45` (`57.84/100` mean) | **`0 / 6`** | 1-bit `PTQ1_0` + short JSON LoRA (`temp=0.1`) hits variable-declaration repetition loops (`let nextRoomTitle2..25 = 1;`), JS syntax truncation, and 420s timeout under `15 W P8` cap. |
| **Hybrid v4 Showcase (`qg04_dev_qand_01`, Local Stage-1 + Free Inky Stage-2)** | `22,072` (`$0.00`) | Local Stage-1 | **`45.0 / 45` (`13/13` Chrome v4 checks PASS!)** | **`90.07/100`** (`A=45/45, C=20/20, D=10/10`) | Track B legacy v2 multi-sprite count check scored `15.07/25` on single-sprite QG-04 spec; live game passes ALL 13 Chrome v4 checks including full `TILE=32` room fill & live door cooldown! |

**Critical Scientific Takeaway (Honest Negative Result Preserved):** While **Stage-1 structured contract generation & repair is now solved locally at `98.2%` Cloud-OFF**, **Stage-2 long-horizon (~200-line) multi-subsystem JS code synthesis remains an open frontier for 1-bit `Ternary-Bonsai-2.5-27B-PTQ1_0`** (`0/6` fully local vs `45/45` Chrome v4 pass with Free Inkling-2-Mini Stage-2 synthesis). Playable Hybrid v4 showcase mirrored live at `http://127.0.0.1:18795/play/qg04_hybrid_v4_dungeon/index.html`.

| Boot Room (`courtyard_start`, Full `TILE=32` Coverage) | Progressed Room (`oasis_hall`, Live Return Door Cooldown) |
|---|---|
| ![Hybrid v4 Boot](screenshots_phase_f/hybrid_v4_dungeon/chrome_boot.png) | ![Hybrid v4 Progressed](screenshots_phase_f/hybrid_v4_dungeon/chrome_progressed.png) |

---

## Phase G: Heterogeneous Hardware Telemetry & AMD XDNA2 NPU Parity

### 1. RTX 5080 `-np 8` Continuous Batching (`receipts/hardware_batching_qg04.json`)
- **Train (`161` live contracts, `-np 8`, `15 W P8`):** `1.51 s/contract` amortized (`243.0 s` batch wall) vs `p50 = 9.45 s` (`mean = 11.99 s`, `p95 = 22.10 s`) individual request latency.
- **Dev (`42` live contracts, `-np 8`, `15 W P8`):** `1.35 s/contract` amortized (`56.5 s` batch wall) vs `p50 = 9.21 s` (`mean = 9.95 s`, `p95 = 16.71 s`) individual request latency.
- **Confirmation (`168` live contracts, `-np 8`, `15 W P8 -> 80 W P4`):** `6.41 s/contract` amortized (`1,077.3 s` batch wall, `8.13 tok/s` amortized) vs `p50 = 10.87 s` (`mean = 51.09 s`, `p95 = 334.69 s` tail during 440-token sprite batches under 15 W cap). Peak VRAM `9.88 GB / 16.30 GB` (zero disruption to external GPU jobs).

### 2. Live AMD Ryzen AI 9 365 XDNA2 NPU (`aie2p`) Parity (`0 MiB` GPU VRAM)

| Deployed Module on Live XDNA2 NPU | Params | Dispatches (`dequant`/`mm`) | Cosine vs FP32 | Cosine vs Q4_1 | Decision Agreement vs FP32 | NPU ms/dec | CPU FP32 ms/dec | Optimal Placement |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Recurrent `LoopedAgonistStudent` (`loops=4`, `d=1024`)** | `4.3M` | `8` / `8` | **`0.999980`** | `0.999981` | **`100.0%`** | `4.747 ms` | — | **XDNA2 NPU** (100% tile fill, 0 GPU VRAM) |
| **MicroSkill `shared_16K` (`512`-aligned pad)** | `15,860` | `3` / `3` | **`0.999799`** | `0.999918` | **`99.72%`** | `0.243 ms` | `0.0024 ms` | **Host CPU L1 FP32** (`102x` faster than padded NPU!) |
| **MicroSkill `shared_29K` (`512`-aligned pad)** | `29,500` | `3` / `3` | **`0.999707`** | `0.999945` | **`99.93%`** | `0.216 ms` | `0.0022 ms` | **Host CPU L1 FP32** (`96.6x` faster than padded NPU!) |

**Key Phase G Architectural Finding:** Because XDNA2 `dequant.xclbin` enforces `K % 512 == 0` (`desired_k_dequant = 512`), tiny `8K`–`29K` MicroSkills pay ~`97x–102x` tile-padding/dispatch overhead on NPU relative to host CPU L1 FP32 (`0.002 ms/decision`), whereas the `d=1024` recurrent router achieves native tile alignment and **`100.0%` FP32 action agreement** on XDNA2 at `0 MiB` GPU VRAM.

---

## Ranked Follow-Up Queue for QANDIL-GYM-05

1. **Stage-2 Local Code-Authoring Repair:** Eliminate 1-bit `PTQ1_0` repetition loops on 200-line JS authoring via repetition-penalized decoding (`repeat_penalty=1.12`), AST/ESLint syntax-repair MicroSkills, and multi-file modular code generation LoRAs (targeting `>=5/6` Cloud-OFF Evaluator v4 complete-game pass rate).
2. **Prime-Denominator Multi-Failure Balance Math MicroSkill:** Close the final `3/168` Cloud-OFF confirmation errors by expanding joint multi-op training coverage (`recompute_alo_fraction + recompute_ev_fraction` co-occurrence).
3. **Prospective Confirmation of BPD Recurrent Skill Update Module ($U_k f_k$):** Pre-register an EvalMath power-calibrated multi-seed root study specifically contrasting trained $U_k f_k(U_k^\top h_r, e_r)$ against equal-parameter ordinary adapters across unseen architectures.
