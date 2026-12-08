# LJ-PAE-01: checkpointed exploration and sparse terminal credit

Status: CPU-only synthetic pilot. No real LLM, LoRA training, game emulator or multi-agent dialogue.

Run with Node.js 18+ (no dependencies): `node lj_pae_01/benchmark.mjs > /tmp/lj-pae-01.json`. The source executes the complete benchmark twice and checks exact serialization equality in a single JS runtime. Floating log values may differ in their last bits across engines. The checked-in receipt was generated in a V8 isolate.

## Design (chosen before this execution)

Ten deterministic gates per root; one of four actions advances, the others terminate the attempt with reward zero. Only reaching the final gate returns reward one. The observable includes stage, role and hint; the true answer is private to the simulator. Roles have different fixed hint-to-action mappings with 20% injected misleading hints. Progress is visible; thus checkpointing and failure memory intentionally have a favorable testbed. Every action and every initial start/restore costs one synthetic work unit. Snapshot serialization/replay assertions, scoring CPU time, and model fit overhead are not measured by this unit; report actual wall-clock and tokens for future real agents. Each pilot root has the same cap of 36 units per arm and stops on its first success. The deepest reachable checkpoint is the only archived frontier; it is sufficient for this linear deterministic world and not a general branching-game algorithm.

Fit uses successful paths from 128 independent checkpoint-search roots (cap 96); shared and specialist policies use exactly the same successful trajectory labels. Add-one counts define a shared categorical policy plus role-conditioned logit residual. This is a tabular adapter analogue, not a parameter-efficient neural adapter. Root-specific failed actions can be excluded in arms C-F; no memory crosses pilot roots. Arm A restarts from zero; B reuses checkpoints; C adds local memory; D adds a shared fitted policy; E adds role residuals; F routes between shared and residual by role.

Routing is learned on 128 separate roots. The calibration archive comes from uniform checkpoint rollouts, not oracle-generated paths. At an eligible deepest nonterminal checkpoint, compare shared versus specialist first action with the same seed and 12-unit continuation budget; after the first action both use the shared policy and can restore checkpoints. Route to specialist for a role only with >=20 paired states and mean terminal-reward gain >=0.02. This measures an effect of the first decision in a fixed continuation policy; it does not estimate a general agent contribution or full-deployment causal gain.

The 256 pilot roots are disjoint from fit and routing roots. All policies are frozen before pilot evaluation. Pairwise comparisons use exact two-sided sign tests on discordant root outcomes. Descriptive advancement screens: E vs D >=5 percentage points and p<=0.05; F vs E >=3 points and p<=0.05. These are pilot screens, not multiplicity-adjusted confirmatory tests. Confirm on fresh roots and a branching world before real-model training.

## Observed pilot

| Arm | Solved | Rate | Mean max depth | Mean charged units |
| --- | ---: | ---: | ---: | ---: |
| A_independent | 0/256 | 0.00% | 1.77 | 36.00 |
| B_checkpoint | 3/256 | 1.17% | 4.86 | 35.91 |
| C_local_memory | 55/256 | 21.48% | 8.21 | 35.20 |
| D_shared_fit | 172/256 | 67.19% | 9.49 | 32.59 |
| E_specialist_residual | 254/256 | 99.22% | 9.99 | 19.41 |
| F_routed_residual | 172/256 | 67.19% | 9.49 | 32.59 |

| Candidate vs control | Wins | Losses | Delta pp | Exact paired p |
| --- | ---: | ---: | ---: | ---: |
| B_checkpoint vs A_independent | 3 | 0 | 1.17 | 0.2500 |
| C_local_memory vs B_checkpoint | 53 | 1 | 20.31 | 6.106e-15 |
| D_shared_fit vs C_local_memory | 132 | 15 | 45.70 | 1.491e-24 |
| E_specialist_residual vs D_shared_fit | 83 | 1 | 32.03 | 8.789e-24 |
| F_routed_residual vs E_specialist_residual | 1 | 83 | -32.03 | 8.789e-24 |
| F_routed_residual vs D_shared_fit | 0 | 0 | 0.00 | 1.000 |

Fit: 108/128 completed paths, 1080 labels, 8884 charged units. Routing archive and paired rollouts cost 9064 + 902 units; 128 eligible pairs. The fit cost is shared by D-F; the archive and paired calibration costs are additional overhead for F. Both must be amortized for deployment comparisons. Frozen routes by role: [{"role":0,"n":38,"wins":0,"losses":0,"ties":38,"meanGain":0,"route":false},{"role":1,"n":50,"wins":0,"losses":0,"ties":50,"meanGain":0,"route":false},{"role":2,"n":40,"wins":0,"losses":0,"ties":40,"meanGain":0,"route":false}].

Specialist screen: PASS. Routing screen: FAIL.

## Routing failure audit

Of 128 calibration pairs, 117 started at depth 9, ten at depth 8, and one at depth 7. The first action differed in 83 pairs, yet both continuations succeeded in 127 and both failed in one. With up to 12 work units and checkpoint recovery, this near-terminal calibration saturates the terminal reward. Every role consequently falls back to the shared policy. Preserve this negative result. A follow-up must sample early/middle/late checkpoints and remaining budgets prospectively, evaluate paired terminal success and charged cost, and compare full specialist continuations as well as first-action interventions. Do not retune on these pilot roots.

## Limitations and next gate

The hidden role rule is deliberately learnable from successful examples, and roles do not interact. Checkpoint identity is a deterministic root plus a valid action prefix. Same-family roots vary gate sequences, not role rules. There is no stochastic simulator state, branching choice topology, context restoration, partial-observation negotiation, or model token accounting. No broad specialization or harness-improvement claim follows. The full repository Python suite was not run from this execution environment. Next: add branching irreversible choices, noisy observations and independent world rule families; freeze a new root split and compare memory-only and trained residuals against a shared model under charged training plus execution budgets. Introduce actual model adapters only after passing that screen.

## Artifacts

- `benchmark.mjs`: standalone deterministic source and inline invariant tests.
- `receipt.json`: frozen configuration, learned counts/residuals, routing pairs, paired comparisons, and all six per-root receipts.
