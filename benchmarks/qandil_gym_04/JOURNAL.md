# QANDIL-GYM-04 Research Journal

## Chronological Campaign Log

### 1. Stage 0 — Recovery, Hardware Check & Prospective Seal (`9441a4ea`)
- Branched `research/qandil-gym-04` cleanly from `MoralityLabAI/LudoJinn@4ea3a33d153a2a866dd0018597258655185c8063` (`research/qandil-gym-03`).
- Read `AGENTS.md` across participating repositories (`BPD`, `DataGoblin`, `EvalMath-pinned`); confirmed zero contact with sealed historical cohorts (`NC09`, `AMM03..AMM09R1`, `ARG-03-N`).
- Verified pre-campaign Tinker billing (`receipts/billing_pre.json`): paid baseline `$4.6175` (unchanged), free-tier `$0.0000`, `zero_incremental_paid_spend = True`.
- Generated **144 fresh independent roots** (`64` train / `16` dev [`12` IID + `4` unseen compositions] / `64` prospectively sealed confirmation [`48` IID + `16` unseen compositions, `>=59` EvalMath nonparametric sham floor!]). Verified `144/144` constructive solvability, stored raw confirmation seeds solely in external local custody, and committed `receipts/confirmation_seal_qg04.json` at **`9441a4eaec56b269aaf4b4c9b900237fd6f413b7`** BEFORE any tuning or evaluation.

### 2. Phase A — Residual Failure Isolation & Constructive Solvers
- Isolated all 4 residual fully local failures from QANDIL-GYM-03 confirmation (diagnostic only):
  - `qg03_conf_qand_01__balance_math` & `02__balance_math`: exact rational exponentiation slips (`169/512` vs `387/512`; `621/625` vs `369/625`), missing `/2` in expected gold, and under-tuned `weapon_dmg`.
  - `qg03_conf_qand_01__art_sprite` & `02__art_sprite`: off-by-1 row widths (11 vs 12 chars), missing palette keys `T/G/S`, and ink density `<0.25` (noting even Free Inkling-2-Mini failed `02__art_sprite`).
- Implemented constructive reference solvers and atomic repair operators in `solvers/constructive_solvers.py`.
- **Phase A Pilot:** Pure learned `16K` sprite & balance-math MicroSkills (trained solely on fresh QG-04 train roots) recovered **`4/4`** diagnostic failures with **`0`** clean corruptions, matching the deterministic constructive ceiling (`4/4`) and surpassing Arm A (`29/30`) on diagnostic confirmation.

### 3. Phase B — Modular MicroSkill Adapter Zoo (`1K`–`64K`), XDNA2 NPU Parity & DataGoblin Export
- Trained and benchmarked `1K`, `4K`, `8K`, `16K`, `29K`, and `64K` parameter budgets across 6 specialized skills (`sprite_connectivity`, `spatial_topology`, `balance_math`, `inventory_progression`, `browser_debugging`, `contract_verification`), comparing shared monolithic adapters vs compositional specialized routing (`3,130`-param router, `94.44%` accuracy) against untrained (`0.0%`) and deterministic (`100.0%`) controls:
  - **Key Scaling Law Discovery:** Compositional specialization hits **`100.0%`** strict repair (`0.0%` clean corruption, `0.177 ms`) at just **`8K` (`7,972` params / `31.1 KB`)**, whereas a shared monolithic adapter reaches only `27.5%` at `8K`, `42.2%` at `16K`, `91.2%` at `29K`, and `98.0%` at `64K` (**8x parameter efficiency gain!**).
- **Live AMD XDNA2 NPU MicroSkill Parity (Phase G):** Executed trained `16K` and `29K` MicroSkills live on AMD Ryzen AI 9 365 XDNA2 (`aie2p`, `0 MiB` GPU VRAM):
  - `shared_16K`: cosine `0.999799` vs FP32 (`0.999918` vs Q4_1), `99.72%` binary op agreement (`100.0%` vs Q4_1), `0.243 ms/decision`.
  - `shared_29K`: cosine `0.999707` vs FP32 (`0.999945` vs Q4_1), `99.93%` binary op agreement (`100.0%` vs Q4_1), `0.216 ms/decision`.
  - **Honest Engineering Finding:** Because `dequant.xclbin` enforces `K % 512 == 0` tile alignment, zero-padding tiny `64 -> 90` MicroSkill layers to `512x512` incurs `96.6x–102.2x` dispatch/padding overhead vs host CPU FP32 (`31.1 ms` vs `0.32 ms` for 144 states). Optimal heterogeneous placement keeps larger `d>=512` looped routers on XDNA2 NPU and runs `8K–29K` MicroSkills in CPU L1 FP32 cache.
- **DataGoblin Handoff:** Exported `datagoblin_export/data_corpus_handoff.json` (`472` train-only records across `64` train roots, `0` confirmation leakage) and validated cleanly against `DataGoblin/schemas/data_corpus_handoff.schema.json`.

### 4. Phase C — Recurrent BPD Skill Geometry & EvalMath Preflight
- Instrumented white-box `InstrumentedLoopedAgonist` ($d=1024, d_{\mathrm{ff}}=2048$) at steps $h_0 \dots h_4$, testing ranks $k \in \{1, 2, 4, 8, 16, 32\}$ across skill-conditioned $U_k$, BPD weight SVD, activation PCA/SVD, raw & norm-matched random $U_{\mathrm{rand}}$, shuffled donors/labels, causal ablation, bounded steering, and equal-compute extra recurrence ($R=6, 8$).
- **Subspace Emergence:** Skill subspaces partially orthogonalize (`sprite_connectivity` vs `balance_math` overlap `0.3178` vs `0.6908` for `inventory` vs `browser`), and linear readout of $(z_r, \Delta z_r)$ predicts repair need with **`0.9996` AUROC** on 64 sealed confirmation roots.
- **Honest Negative Result (Passive Activation Patching):** Executed EvalMath's actual `preflight.py --report` (`EvalMath/mechinterp-power-report/v2`) on dev (`16` roots) and confirmation (`64` roots). Passive rank-8 donor patching into frozen $U_k$ (`51.74%`) does **not** beat norm-matched random patching (`52.08%`, Holm `p = 0.861`, EvalMath verdict: `NO_POSITIVE_PILOT_SIGNAL` / `REDESIGN_INTERVENTION`). We explicitly withhold any mechanistic claim for passive donor activation patching.
- **Positive Result (Trained BPD Recurrent Update Module):** Training $h_{r+1} = C(h_r, x) + U_k f_k(U_k^\top h_r, e_r)$ (`11,712` core adapter params) on frozen orthonormal skill subspaces $U_k$ beats an equally parameterized unstructured ordinary adapter (`11,589` core params) on 64 sealed confirmation roots: **`77.26%` vs `64.93%`** overall (+12.3 pp), **`67.09%` vs `50.50%`** repair (+16.6 pp), and **`0.00%` vs `2.81%`** clean corruption!

### 5. Phase D — Adaptive Recurrence & BPD-Augmented Routing
- Preserved QG-03's flat-recurrence negative result (`25/30` = `83.33%` across `R=1,2,4,8`) AND verified the frozen backbone remains flat/degrading on fresh 64-root confirmation (`83.93%` at `R=1,2,4` -> `83.33%` at `R=8`).
- Utility-based adaptive halting (`V_repair=1.0, C_corrupt=2.0, c_step=0.015, c_ext=0.25`) achieves **`93.45%` (`157/168`)** with `0` external calls and `0` clean corruptions while cutting mean recurrence depth from `8.0` to **`1.542`** (learned) and **`1.232`** (learned + BPD subspace features $z_r, \|\Delta z_r\|_2$ — **20% fewer steps** than learned without BPD, highest non-oracle net utility `0.916` vs `0.911` learned vs `0.896` deterministic!).
- Live AMD XDNA2 NPU parity verified on the recurrent router (`32` confirmation states, `loops=4`, `8` dequant + `8` mm dispatches, `0 MiB` GPU VRAM): **`0.999980` cosine vs FP32**, **`100.0%` exact action agreement**.

### 6. Phase E — 64-Root Prospectively Sealed Confirmation & Updated Compactification Frontier
- Verified `64/64` SHA-256 commitments against Git commit `9441a4ea` before evaluation.
- Collected real matched `-np 8` batched RTX 5080 local Bonsai (`arm_6`) + Free Inkling-2-Mini (`$0.00`) trajectories across `371` contracts (`161` train + `42` dev + `168` sealed confirmation). Measured amortized throughput (`1.35–1.51 s/contract` on train/dev; `6.41 s/contract` on confirmation under `15 W P8 -> 80 W P4` laptop EC throttling) separately from individual request latency (`p50 = 9.2–10.9 s`, `p95 = 16.7–334.7 s`).
- **Cloud-OFF Qualification Exceeded:** Pure learned `16K` MicroSkill alone scored **`86.9%` (`146/168`, `eta=1.021`, `0/100` clean corruption)**, beating Free Inkling-2-Mini (`85.1%`, `143/168`). Full Cloud-OFF combined system achieved **`98.2%` (`165/168`, `eta=1.154`, `rho=100%`; `100.0%` on unseen compositions, `100.0%` on all 5 transfer genres, `22` root wins / `0` losses vs Inkling, Holm `p < 1e-6`)**. Escalating just the 3 residual prime-denominator `balance_math` cases (`2,553` tokens, `rho=97.6%`) hits **`100.0%` (`168/168`)**.

### 7. Phase F — Evaluator v4, 32 Adversarial Mutations & Fully Local 6-Genre Game Construction
- Extended Evaluator v3 to **Evaluator v4**, adding interior room-viewport coverage (`>=0.70` with 4px CSS border inset — catching a subtle bug during calibration where RGB-channel std and CSS borders masked `TILE=16` shrinkage!), responsive viewport checks (`960x760` + `640x520`), live return-door cooldown stability, multi-room progression, and save/load persistence after intermediate objectives.
- Clean v4 calibration fixture passed **`99.0/100`** (`13/13` Chrome checks); **`32/32`** adversarial mutations killed (**`100.0%`** specific catch rate across 24 v3 + 8 new v4 mutations).
- Executed fully local (cloud disabled, `$0.00`, `0` external tokens) 6-genre game construction under Evaluator v4 (results recorded in `results/phase_f_local_6genre_games.json` and `reports/QANDIL_GYM_04_REPORT.md`).

### 8. Post-Campaign Billing & Scrub Verification
- Verified post-campaign Tinker billing (`receipts/billing_post.json`): paid tier `$4.6175` (`+$0.0000` incremental), free tier `$0.0000`, `zero_incremental_paid_spend = True`.
