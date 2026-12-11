# QANDIL-GYM-04: Fully Local Skill Acquisition and Recurrent Repair

**Branch:** `research/qandil-gym-04`
**Starting incumbent:** `MoralityLabAI/LudoJinn@4ea3a33d153a2a866dd0018597258655185c8063` (`research/qandil-gym-03`)
**Prospective seal commit (pre-tuning):** `9441a4eaec56b269aaf4b4c9b900237fd6f413b7` (`64` sealed confirmation roots: `48` IID + `16` unseen compositions, `168` contracts; satisfies EvalMath's `>=59` nonparametric 95/95 sham envelope)
**Incremental paid API spend:** **`$0.0000`** (verified pre- and post-campaign via `receipts/billing_pre.json` & `receipts/billing_post.json`)

---

## Headline Results (64 Prospectively Sealed Confirmation Roots, 168 Contracts)

| Arm | Cloud Tokens | Strict Acc | IID (48r) | Unseen Comp. (16r) | Retention $\eta$ | Reduction $\rho$ | Root 95% CI |
|---|---:|---:|---:|---:|---:|---:|---:|
| **A: Free Inkling-2-Mini alone** | `106,385` | `85.1%` (`143/168`) | `91.7%` | `68.8%` | `1.000` | `0.0%` | `[0.841, 0.919]` |
| **C: Local Bonsai `arm_6` raw** | `0` | `59.5%` (`100/168`) | `70.8%` | `31.2%` | `0.699` | `100.0%` | `[0.547, 0.706]` |
| **H_prev: QG-03 Pocket Goblin (Cloud-OFF)** | `0` | `70.8%` (`119/168`) | `81.7%` | `43.8%` | `0.832` | `100.0%` | `[0.695, 0.830]` |
| **H_learned: Pure Learned 16K MicroSkill (Cloud-OFF)** | `0` | **`86.9%` (`146/168`)** | `87.5%` | **`85.4%`** | **`1.021`** | **`100.0%`** | `[0.807, 0.915]` |
| **H_det: Deterministic Constructive Ceiling** | `0` | `92.9%` (`156/168`) | `90.8%` | `97.9%` | `1.091` | `100.0%` | `[0.859, 0.953]` |
| **H_combined: QG-04 Cloud-OFF System** | **`0`** | **`98.2%` (`165/168`)** | **`97.5%`** | **`100.0%`** | **`1.154`** | **`100.0%`** | **`[0.978, 1.000]`** |
| **F: Hybrid MicroSkill + 3-Call Escalation** | `2,553` | **`100.0%` (`168/168`)** | **`100.0%`** | **`100.0%`** | **`1.175`** | **`97.6%`** | `[1.000, 1.000]` |

- **Root-clustered paired sign test (`H_combined` vs `A_inky_alone`):** `+10.94%` mean root gain (`95% CI [+0.072, +0.148]`, **`22` wins / `0` losses / `42` ties**, Holm-adjusted `p < 1e-6`).
- **Clean-case corruption by pure learned 16K MicroSkill:** **`0 / 100` (`0.0%`)** on clean real local Bonsai confirmation outputs.
- **All five non-dungeon transfer genres preserved at `100.0%`** (`sokoban_puzzle`, `epistemic_dialogue`, `economy_sim`, `tactical_encounter`, `hybrid_transfer`), with **`0`** sprite connectivity failures across all 64 confirmation roots and only `3` residual prime-denominator `balance_math` errors.

---

## Directory Layout

```text
benchmarks/qandil_gym_04/
├── README.md
├── JOURNAL.md
├── cli.py
├── run_phase_ab.py
├── run_campaign_qg04.py
├── run_phase_f_local_games.py
├── scrub_and_audit.py
├── solvers/constructive_solvers.py      # Phase A: atomic operators & constructive reference solvers
├── microskills/
│   ├── zoo.py                           # Phase B: 1K–64K MicroSkill zoo & compositional router
│   └── npu_microskill.py                # Phase G: Live AMD XDNA2 NPU MicroSkill Q4_1 parity
├── bpd/recurrent_skill_geometry.py      # Phase C: Ranks 1..32 BPD geometry + EvalMath preflight
├── routing/adaptive_halting.py          # Phase D: Fixed R=1..8 vs utility adaptive halting + XDNA2 parity
├── generators/fresh_suite.py            # Phase E: 64 train / 16 dev / 64 sealed confirm (+ unseen_composition)
├── evaluator/
│   ├── evaluator_v4.py                  # Phase F: Evaluator v4 (room scaling, responsive layout, live door cooldown, intermediate save/load)
│   └── mutations_v4.py                  # Phase F: 32 adversarial mutations (100% kill rate)
├── agents/local_game_builder.py         # Phase F: 100% local cloud-disabled 6-genre game builder
├── datagoblin_export/                   # Schema-validated DataCorpusHandoff v1 + MicroSkill interface (train-only)
├── plots/make_plots_qg04.py             # 4 publication matplotlib figures
├── receipts/                            # Prospective seal, pre/post billing, XDNA2 parity, EvalMath preflight, batching telemetry
├── results/                             # All machine-readable JSON results (Phases A–G)
├── reports/                             # Full QANDIL_GYM_04_REPORT.md, 4 plots, and Chrome CDP screenshots
├── tasks/{train,dev}/                   # 64 train + 16 dev JSONs (tasks/confirmation/ strictly absent!)
└── tests/test_gym04.py                  # CPU-only CI unit & integrity tests
```

---

## Reproduction Commands

```bash
# 1. CPU-only unit & integrity test suite (GitHub Actions CI safe)
pytest -v benchmarks/qandil_gym_04/tests/test_gym04.py

# 2. Phase A residual failure pilot + Phase B MicroSkill Zoo (1K-64K) + XDNA2 NPU parity + DataGoblin export
python -u -m benchmarks.qandil_gym_04.cli phase-ab

# 3. Evaluator v4 clean fixture (99.0/100) + 32 adversarial mutations (32/32 killed)
python -u -m benchmarks.qandil_gym_04.cli eval-v4-mutations

# 4. Full heterogeneous campaign (Phases C, D, E, G) — requires local Bonsai GGUF/LoRA + sealed custody file
python -u -m benchmarks.qandil_gym_04.cli campaign

# 5. Phase F fully local 6-genre autonomous game construction (cloud disabled)
python -u -m benchmarks.qandil_gym_04.cli phase-f-local-games

# 6. Regenerate all 4 figures & run leak/scrub audit
python -u -m benchmarks.qandil_gym_04.cli plots
python -u -m benchmarks.qandil_gym_04.scrub_and_audit
```
