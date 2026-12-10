# QANDIL-GYM-03 Comparative Research Report: Heterogeneous Agentic Compactification and Causal Repair

- **Repository / Branch:** `MoralityLabAI/LudoJinn` @ `research/qandil-gym-03`
- **Pinned Incumbent Commit:** `83ad0dca59077a44d4cec156cf3215ea9fe07eec` (`99.0/100` Core, `134.0` Total on v2)
- **Prospective Confirmation Seal Commit:** `29eba671c6ca6dc7e3a0ac7d393304fa9c8b2a3a` (`confirmation_seal_sha256`: `3e0ae8a91da7e44079b3e7e2f51de4e7106cfde5555836e4f787cdf607608dee`, `12` sealed roots kept external until frozen evaluation)
- **Incremental Paid API Spend:** **`\$0.00`** verified pre- and post-campaign (`receipts/billing_pre.json`, `receipts/billing_post.json`)

---

## 1. Executive Summary & Headline Verdict

| Research Question / Gate | Measured Outcome (Sealed Confirmation unless noted) | Verdict |
|---|---|---|
| **Incumbent Replay (v2 -> v3)** | Reproduced `83ad0dc` at **`99.0/100` Core (`134.0` Total)** on v2; strict **Evaluator v3** dropped it to **`84.46/100`**, automatically catching both `no_exit_pingpong` and `sub_band_contrast=1.23` (`unbacked_pale_hud=True`). | **Verified** |
| **QG-08 Adversarial Mutations** | **`24/24` killed (`100%`)** and **`24/24` specific target gates caught (`100%`)** across 14 solver mutations + 10 live Chrome CDP mutations; clean reference fixture passes at **`99.6/100`**. | **PASS** |
| **QG-01 / Adapter & Local Skill Uplift** | Base Bonsai (`Arm B`): `60.0%` (`18/30`) -> Bonsai + `arm_6` LoRA (`Arm C`): **`73.3%` (`22/30`, `+13.3pp`)** -> Fully Local + Pocket Goblin Skills (`Arm H`, `0` external tokens): **`86.7%` (`26/30`, `+26.7pp` over base; `100%` `20/20` on all 5 transfer genres!)**. | **Strong Positive** |
| **Compactification Promotion Criteria** | **Arm F** (Hybrid + Distilled Pocket Goblin Skills + NPU Routing) & **Arm G**: **`96.7%` (`29/30`)**, `eta = 1.000` (`>=0.90`), `rho = 50.69%` (`>=50%`, `20,094 -> 9,908` external gen tokens, `32 -> 6` calls), **`0` new critical failures**. At `10%` external budget (`1` call, `900` tokens), `eta = 0.931` at `rho = 95.52%`. | **QUALIFIES** |
| **QG-04 AMD XDNA2 NPU Routing** | Live **AMD Ryzen AI 9 365 XDNA2 (`aie2p`, `Q4_1`)** execution verified: **`2.61 ms/decision`**, `cos_q4 = 0.999984`, `cos_fp32 = 0.999983`, **`100%` action agreement**, **`0 MiB` GPU VRAM**. Task accuracy plateaued at `86.7%` across loops `1/2/4/8` (`0%` false acceptance) while `ece_valid` tightened `0.00054 -> 0.00003`. | **Hardware Parity PASS; Depth Accuracy Flat** |
| **QG-05 BPD Causal Repair** | Strong causal **necessity** confirmed: zero-ablating candidate rank-8 subspace `U` collapsed accuracy **`-80.0pp`** (`86.7% -> 6.7%`, `p = 0.00195`), shuffled donors degraded **`-50.0pp`** (`p = 0.0039`). However, causal donor patching gained `+3.33pp` (`86.7% -> 90.0%`, `2` recovered / `1` clean corrupted) on `n_roots = 12 < 59` (EvalMath sham floor) with root 95% CI `[-3.3pp, +19.2pp]` (`Holm p = 1.0`). | **Pilot Diagnostic Only (`followup=False`)** |
| **QG-03 Chrome Debugging & v3 Playable Game** | Repaired **`3/4` (`75%`)** live Chrome CDP bugs (retained `mut_17` negative failure). Agent-authored `playable_v3_dev_qandil` scored **`95.0/100`** on Evaluator v3 (`18.26:1` HUD contrast, counterfactual provenance PASS, save/load PASS, deterministic replay PASS, `25/25` Track C zero ping-pong). | **Partial PASS (`95/100`)** |

---

## 2. Sealed Confirmation Scorecard Across All 8 Arms (`12` Independent Roots / `30` Contracts)

All arms were evaluated on identical sealed root specifications, frozen retry/tool budgets, and verified SHA-256 commitments (`results/arms_confirmation.json`).

| Arm | Configuration | Strict Pass | Retention $\eta$ | Ext Gen Reduction $\rho$ | Ext Calls | Ext Prompt Tok | Ext Gen Tok | Local Gen Tok | New Crit Fails | Promotion Gate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **A** | Free-tier `Inkling-2-Mini` alone (`\$0.00`) | **96.7%** (29/30) | 1.000 | 0.00% | 32 | 5,330 | 20,094 | 0 | 0 | Baseline |
| **B** | Local Bonsai 2.5 27B (no adapter) | **60.0%** (18/30) | 0.621 | 100.00% | 0 | 0 | 0 | 2,686 | 11 | No |
| **C** | Local Bonsai + LudoJinn `arm_6` LoRA | **73.3%** (22/30) | 0.759 | 100.00% | 0 | 0 | 0 | 1,649 | 7 | No |
| **D** | Hybrid: `arm_6` + deterministic verifier escalation | **96.7%** (29/30) | 1.000 | 32.15% | 10 | 1,872 | 13,634 | 1,649 | 0 | No ($\rho < 50\%$) |
| **E** | Hybrid: `arm_6` + learned XDNA2 NPU routing | **96.7%** (29/30) | 1.000 | 32.15% | 10 | 1,872 | 13,634 | 1,649 | 0 | No ($\rho < 50\%$) |
| **F** | Hybrid: `arm_6` + **QG-06 Distilled Pocket Goblin skills** + NPU | **96.7%** (29/30) | **1.000** | **50.69%** | **6** | **1,068** | **9,908** | 2,040 | **0** | **QUALIFIES** |
| **G** | Hybrid: `arm_6` + **QG-05 BPD causal patch** on NPU controller | **96.7%** (29/30) | **1.000** | **50.69%** | **6** | **1,068** | **9,908** | 1,863 | **0** | **QUALIFIES** |
| **H** | **Fully Local** (`arm_6` + repair + Pocket Goblin, cloud OFF) | **86.7%** (26/30) | **0.897** | **100.00%** | **0** | **0** | **0** | 2,040 | 3 | Near-threshold ($\eta=0.897$) |

### Per-Genre Transfer Breakdown (QG-07, Sealed Confirmation)

| Genre | Arm A (Inky) | Arm B (Base Bonsai) | Arm C (`arm_6` LoRA) | Arm H (Fully Local + PG Skills) | Arm F (Hybrid + PG Skills) |
|---|---:|---:|---:|---:|---:|
| `qandil_dungeon` | 90.0% | 60.0% | 60.0% | 60.0% | 90.0% |
| `sokoban_puzzle` | 100.0% | 50.0% | 50.0% | **100.0%** | 100.0% |
| `epistemic_dialogue` | 100.0% | 100.0% | 100.0% | **100.0%** | 100.0% |
| `economy_sim` | 100.0% | 0.0% | 50.0% | **100.0%** | 100.0% |
| `tactical_encounter` | 100.0% | 50.0% | 100.0% | **100.0%** | 100.0% |
| `hybrid_transfer` *(unseen)* | 100.0% | 100.0% | 100.0% | **100.0%** | 100.0% |
| **Non-Dungeon Transfer Mean** | **100.0%** | **60.0%** | **80.0%** | **100.0% (20/20)** | **100.0%** |

> **Key Transfer Finding:** On all five non-dungeon transfer genres (`20` contracts across `10` sealed roots, including `economy_sim` where Base Bonsai scored `0.0%` and unseen `hybrid_transfer`), **Arm H (100% local, zero cloud calls)** achieved **`100.0%` (`20/20`)**, isolating the remaining local failure mode cleanly to `qandil_dungeon` 12x12 ASCII sprite connectedness (`art_sprite`) and multi-constraint `balance_math`.

### Root-Level Scores on 12 Sealed Confirmation Roots

| Root ID | Genre | Arm A | Arm B | Arm C | Arm F | Arm H |
|---|---|---:|---:|---:|---:|---:|
| `qg03_conf_qand_01` | `qandil_dungeon` | 1.00 | 0.60 | 0.60 | 1.00 | 0.60 |
| `qg03_conf_qand_02` | `qandil_dungeon` | 0.80 | 0.60 | 0.60 | 0.80 | 0.60 |
| `qg03_conf_soko_01` | `sokoban_puzzle` | 1.00 | 0.50 | 0.50 | 1.00 | 1.00 |
| `qg03_conf_soko_02` | `sokoban_puzzle` | 1.00 | 0.50 | 0.50 | 1.00 | 1.00 |
| `qg03_conf_epis_01` | `epistemic_dialogue` | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| `qg03_conf_epis_02` | `epistemic_dialogue` | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| `qg03_conf_econ_01` | `economy_sim` | 1.00 | 0.00 | 0.50 | 1.00 | 1.00 |
| `qg03_conf_econ_02` | `economy_sim` | 1.00 | 0.00 | 0.50 | 1.00 | 1.00 |
| `qg03_conf_tact_01` | `tactical_encounter` | 1.00 | 0.50 | 1.00 | 1.00 | 1.00 |
| `qg03_conf_tact_02` | `tactical_encounter` | 1.00 | 0.50 | 1.00 | 1.00 | 1.00 |
| `qg03_conf_hybr_01` | `hybrid_transfer` | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| `qg03_conf_hybr_02` | `hybrid_transfer` | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

---

## 3. Capability Compactification Frontier

![Capability Compactification Frontier](compactification_frontier.png)

| External Budget Cap | Actual Ext Calls | Ext Prompt Tok | Ext Gen Tok | Strict Capability | Retention $\eta$ | Token Reduction $\rho$ |
|---:|---:|---:|---:|---:|---:|---:|
| 100% | 6 | 1,068 | 9,908 | 96.7% | 1.000 | 50.69% |
| 75% | 6 | 1,068 | 9,908 | 96.7% | 1.000 | 50.69% |
| 50% | 6 | 1,068 | 9,908 | 96.7% | 1.000 | 50.69% |
| 25% | 6 | 1,068 | 9,908 | 96.7% | 1.000 | 50.69% |
| **10%** | **1** | **228** | **900** | **90.0%** | **0.931** | **95.52%** |
| **0%** | **0** | **0** | **0** | **86.7%** | **0.897** | **100.00%** |

---

## 4. QG-04: AMD XDNA2 NPU Escalation Controller & Hardware Parity

![NPU Routing & Calibration](npu_routing_calibration.png)

- **Real Hardware Execution Receipt (`results/qg04_npu_routing.json`):**
  - Hardware: **AMD Ryzen AI 9 365 Strix Point XDNA2 (`aie2p`)**, Q4_1 packed shared-weight looped backbone (`d_model=1024, d_ff=2048`, `loops=4`, `batch=30`).
  - Latency & Isolation: **`78.3 ms` total (`2.61 ms/decision`)**, `8` `dequant_calls`, `8` `mm_calls`, **`0 MiB` GPU VRAM**.
  - Numerical Fidelity (strictly separated from task routing): `cosine_hidden_npu_vs_cpu_q4 = 0.999972`, `cosine_logits_npu_vs_cpu_q4 = 0.999984`, `cosine_logits_npu_vs_cpu_fp32 = 0.999983`, `max_prob_abs_diff_vs_fp32 = 0.00455`, **`action_agreement_vs_cpu_fp32 = 1.000` (`100%`)**.
- **Baseline & Recurrence Depth Findings (Sealed Confirmation):**
  - `always_escalate`: `96.7%` pass, `80.0%` unnecessary escalation, `20,094` ext gen tokens.
  - `never_escalate`: `80.0%` pass, `0.0%` unnecessary escalation, `0` ext gen tokens.
  - `static_confidence_threshold`: `73.3%` pass, `26.7%` **false acceptance** (unacceptable!).
  - `deterministic_verifier_routing` & `learned_recurrent_routing_r4`: `96.7%` pass, **`0.0%` false acceptance**, `6.7%` unnecessary escalation/missed repair, `13,634` ext gen tokens (reduced further to `9,908` when paired with QG-06 Pocket Goblin repair skills in Arm F).
  - **Depth sweep (`R = 1, 2, 4, 8`):** Action accuracy held constant at `86.7%` across all depths while `ece_valid` tightened smoothly (`0.00054 -> 0.00010 -> 0.00005 -> 0.00003`) and $\|\Delta h_r\|_2$ contracted from `30.58 -> 16.16 -> 9.41 -> 7.44 -> 6.92`.

---

## 5. QG-05: BPD Mechanistic Interpretability (Probes, Ablations & Causal Interventions)

![BPD Concept Probes and Causal Interventions](bpd_causal_interventions.png)

- **Activation Access Boundary:** XDNA2 Q4_1 NPU kernels execute matrix ops without intermediate continuous activation readback (`npu_activation_access_status: unavailable_on_xdna2_hardware_kernel_validated_via_fp32_parity_reference`). All causal subspace patches ran on the exact FP32 white-box reference whose logits agree `100.0%` (`cos = 0.999983`) with live NPU execution.
- **Observational Probes (`h_0..h_4`, trained on TRAIN roots ONLY):** `constraint_satisfaction`, `spatial_consistency`, `error_detection`, and `state_tracking` decode linearly at `100%` across `h_0..h_4`; `escalation_decision` AUROC sharpens from `0.9722 (h_0) -> 1.000 (h_2..h_4)`.
- **Causal Subspace Interventions $h'_r = h_r + 0.85 U U^\top (h^*_r - h_r)$ (`rank = 8`, TRAIN-only donors matched strictly on public failure bucket):**

| Condition (at `depth_2`) | Held-Out Acc | $\Delta$ vs Sham | Recovered Errors | Corrupted Clean | Mean $\|\Delta h\|_2$ | Root 95% CI | Sign $p$ |
|---|---:|---:|---:|---:|---:|---|---:|
| Sham ($\alpha = 0$) | 86.7% | +0.00pp | 0 | 0 | 0.00 | — | — |
| Equal-compute extra loops (`R=6`, `R=8`) | 86.7% | +0.00pp | 0 | 0 | 0.00 | — | — |
| Matched-rank random $U_{\text{rand}}$ | 86.7% | +0.00pp | 0 | 0 | 0.88 | `[0.0, 0.0]` | 1.000 |
| **Candidate BPD $U$ Patch** | **90.0%** | **+3.33pp** | **2** | **1** | 8.23 | `[-3.3pp, +19.2pp]` | 1.000 |
| Shuffled donor control | 43.3% | **-43.33pp** | 2 | **15** | 27.09 | `[-51.7pp, -16.7pp]` | **0.0156** |
| Subspace zero ablation | **6.7%** | **-80.00pp** | 2 | **26** | 30.47 | `[-95.8pp, -50.0pp]` | **0.0020** |

- **Claim-Local Verdict (`EvalMath` / `BPD/AGENTS.md` Compliant):** Subspace $U$ is strongly **causally necessary** for recurrent routing (`-80.0pp` collapse under zero ablation at `depth 2..3`, `-50.0pp` under shuffled donors at `depth 4`). However, positive repair patching is **not promoted** (`qualifies_for_mechanistic_followup = False`, evidence class `pilot_power_limited_observational_and_causal_diagnostic`) because it corrupted `1` clean case and `n_roots = 12 < 59` (EvalMath nonparametric 95/95 sham bound) with a root CI spanning zero.

---

## 6. QG-06 Distillation, QG-03 Chrome Debugging & Playable v3 Game

- **QG-06 Distillation (`results/qg06_distillation.json`, `distillation/teacher_repairs_train.jsonl`):**
  - Strictly excluded all confirmation roots (verified by runtime contamination guard in `pytest`).
  - Exported `58/58` verified TRAIN teacher repairs and extracted Pocket Goblin reusable skill cards (`distillation/pocket_goblin_skills.json`).
  - Compact `CompactRepairAdapter` (`29,058` params): untrained `13.3% / 20.0%` (`brier 0.255`) -> supervised `93.3% / 93.3%` (`brier 0.049`) -> **verifier-weighted `93.3% / 100.0%` (`brier 0.041`)**.
  - Live deployment of Pocket Goblin skills on sealed confirmation lifted local Bonsai repair accuracy **`80.0% -> 86.7%` (`+6.7pp`)**, pushing Arm F past the `rho >= 50%` promotion gate (`32.15% -> 50.69%`).
- **QG-03 Chrome CDP Browser Debugging (`results/qg03_browser_debug.json`):**
  - Repaired **`3/4` (`75%`)** injected browser defects in 1 verifier-guided turn: `mut_14` HUD contrast (`27 -> 31`), `mut_02` fake inventory (`25 -> 31`), `mut_08` save/load (`27 -> 31`). Retained negative failure on `mut_17_data_fetch_404_hardcoded_grid` (`6 -> 11`).
- **Playable v3 Browser Game (`results/playable_v3_dev_qandil/`):**
  - Scored **`95.0/100`** on strict Evaluator v3 (`Track C = 25.0/25.0` zero ping-pong, `Track B = 30.0/30.0`, `Track D = 9.0/10.0`, `Track A = 31.0/35.0` passing `10/11` checks including **`18.26:1` dark-bar HUD contrast**, counterfactual shadow provenance, save/load persistence, and deterministic seeded replay).
  - Playable locally at `http://127.0.0.1:18795/play/qg03_v3_dev_qandil/index.html`.
  - **Candid visual/code observations:** Attempt 2–3 still missed `return_door_and_exit_cooldown` in the live browser hook test, and visual inspection of `chrome_boot.png` revealed the agent drew the 16x12 room at `TILE=16` in the upper-left quadrant rather than filling the `512x384` canvas.

---

## 7. Recommendations for QANDIL-GYM-04 (Grounded in Measured Failure Modes)

1. **Targeted Stage-4 Local LoRA on `art_sprite` (12x12 ASCII connectedness) & multi-step `balance_math`:** Arm H already hits `100%` (`20/20`) fully locally on all 5 transfer genres; closing just the 4 remaining `qandil_dungeon` local failures pushes fully local **Arm H** from `86.7%` (`eta=0.897`) past `95%+` with **zero cloud tokens**!
2. **Scale Independent Root Count to `>=64` Dev / `>=64` Sealed Confirmation Roots for BPD Causal Follow-Up:** Required by EvalMath's 59-root nonparametric 95/95 sham envelope before claiming causal repair uplift above matched-rank controls, plus norm-matched random displacement controls (`||h'-h||_2` matched explicitly to candidate `U`).
3. **Add `room_viewport_coverage >= 0.75` and Full Multi-Room Keyboard Walkthrough Replay to Evaluator v4:** Closes the `TILE=16` upper-left quadrant scaling quirk spotted visually in `playable_v3_dev_qandil/screenshots/chrome_boot.png`.
