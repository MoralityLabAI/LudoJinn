# QANDIL-GYM-03: Heterogeneous Agentic Compactification and Causal Repair

**Branch:** `research/qandil-gym-03`  
**Pinned Incumbent:** [`83ad0dca59077a44d4cec156cf3215ea9fe07eec`](https://github.com/MoralityLabAI/LudoJinn/tree/83ad0dca59077a44d4cec156cf3215ea9fe07eec/benchmarks/qandil_inductive) (`99.0/100` Core, `134.0` Total on strict v2; reproduced prior to changes in `receipts/incumbent_replay_v2.json`).

QANDIL-GYM-03 tests whether specialized local models (`Ternary-Bonsai-2.5-27B-PTQ1_0` + LudoJinn Stage-3 `arm_6` LoRA), recurrent AMD XDNA2 NPU verification (`InstrumentedLoopedAgonist`), Pocket Goblin distilled repair skills, and BPD mechanistic subspace interventions can retain >=90% of external teacher capability (`Inkling-2-Mini:peft:65536:free`, `$0.00` spend) while reducing external generated tokens by >=50% across six procedurally generated game genres.

## Eight Runnable Gym Modules

| ID | Module | Implementation | Primary Result File |
|---|---|---|---|
| **QG-01** | Contract generation | `agents/arms.py`, `agents/backends.py` | `results/qg01_contracts.json` |
| **QG-02** | World construction & solvability | `generators/`, `solvers/reference_solvers.py` | `results/qg02_worlds.json` |
| **QG-03** | Browser debugging | `agents/browser_e2e.py`, `run_campaign.py` | `results/qg03_browser_debug.json` |
| **QG-04** | Escalation routing (XDNA2 NPU) | `routing/agonist_instrumented.py`, `routing/qg04_npu_router.py` | `results/qg04_npu_routing.json` |
| **QG-05** | BPD causal repair | `bpd/qg05_bpd_causal.py` | `results/qg05_bpd_causal.json` |
| **QG-06** | Teacher repair distillation | `distillation/qg06_distill.py` | `results/qg06_distillation.json` |
| **QG-07** | Unseen genre & hybrid transfer | `generators/other_genres.py`, `run_campaign.py` | `results/qg07_transfer.json` |
| **QG-08** | Adversarial mutation suite (24 mutations) | `evaluator/evaluator_v3.py`, `evaluator/mutations.py` | `results/qg08_adversarial_mutations.json` |

## Sealed Split Protocol

- **24 training roots** (`4` per genre, `60` contracts): `tasks/train/`
- **6 development roots** (`1` per genre, `15` contracts): `tasks/dev/`
- **12 sealed confirmation roots** (`2` per genre, `30` contracts): seed SHA-256 commitments prospectively committed before tuning in commit `29eba671c6ca6dc7e3a0ac7d393304fa9c8b2a3a` (`receipts/confirmation_seal.json`, aggregate hash `3e0ae8a91da7e44079b3e7e2f51de4e7106cfde5555836e4f787cdf607608dee`). Raw confirmation seeds stay in external custody and never enter training, routing, BPD, or distillation datasets.

## Reproduction Commands

```bash
# 1. Reproduce pinned v2 incumbent (99.0/100 Core, 134.0 Total)
PYTHONPATH=. python benchmarks/qandil_inductive/benchmark/evaluate_workspace.py \
  benchmarks/qandil_inductive/results/v2_hybrid_ludojinn_pocket_goblin/workspace

# 2. Run unit tests (generators, solvers, HUD contrast, 14 fast mutations, leakage guards)
PYTHONPATH=. python -m pytest -v benchmarks/qandil_gym_03/tests/test_gym03.py

# 3. Verify QG-02 solvability across all 30 public train+dev worlds
PYTHONPATH=. python -m benchmarks.qandil_gym_03.cli qg02

# 4. Run full QG-08 (24 adversarial mutations including 10 live Chrome CDP browser mutations)
PYTHONPATH=. python -m benchmarks.qandil_gym_03.evaluator.run_qg08

# 5. Execute full heterogeneous campaign (requires local Bonsai GGUF, arm_6 LoRA, XDNA2 NPU, free Tinker key)
PYTHONPATH=. vramorama run --vram 7G -- python -u -m benchmarks.qandil_gym_03.run_campaign
```

See [reports/QANDIL_GYM_03_REPORT.md](reports/QANDIL_GYM_03_REPORT.md) for the complete comparative scorecard, root-level results, plots, hardware receipts, and follow-up recommendations, and [JOURNAL.md](JOURNAL.md) for the chronological lab log.
