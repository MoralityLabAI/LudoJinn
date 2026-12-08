# LJ-PAE-02: budget-sensitive counterfactual credit

CPU synthetic pilot, continuation of [LJ-PAE-01](../lj_pae_01/README.md) at parent commit fbdf1f192c8d66c8823ed3a0f9aacc63786cf5d4. Run `node lj_pae_02/benchmark.mjs > /tmp/lj-pae-02.json` (Node 18+, no dependencies). Source runs twice and checks exact serialized equality; receipt generated in V8. No actual model or neural adapter training.

## Protocol fixed before execution

Ten gates; one valid safe action per state, optional distinct decoy action advances to an irreversible dead-end state, and other actions terminate with reward zero. Only reaching gate ten pays reward one. Root and action prefix identify the deterministic state. Public inputs are hint, regime, role and depth, never the simulator's hidden correct action or dead-end bit. DFS archives checkpoints, marks tried actions per path, backtracks on exhaustion and charges one unit per initial start, action or restore. Specialist action costs one additional synthetic unit; when insufficient budget remains, fall back to shared. Checkpoint storage, actual CPU time, and inference are not measured by the work proxy.

Two fit families, two calibration families and three pilot families differ in known-regime mixtures, noise, dead-end frequency and role distribution. An eighth family changes the role rule and serves as an out-of-distribution diagnostic only. The fit learner gets labels solely from complete successful uniform search trajectories. Shared counts condition on regime and hint; role residual counts also condition on role. The monolithic role-aware control has exactly the specialist's policy with shared action cost (optimistic control), deliberately isolating representational access from modular architecture. No evidence of modular architectural advantage can be obtained against identical predictions at identical costs.

Calibration uses 240 new roots, with uniform search-generated prefixes at depths 0,3,6,9 and caps of (remaining gates times 1,2,4) + 3. Successful archive paths are preferred; otherwise the first reached prefix is used. All continuations start with fresh local tried-action memory at the same prefix. The paired controls are shared for all decisions, specialist for first decision then shared, and specialist for full continuation. State keys include regime, role, depth band and remaining-budget/gates band; coarse role-only routing is an ablation. Select specialist if at least 20 distinct calibration roots contribute to a cell and mean estimated gain >=0.01. Terminal router uses reward only; first/full/role cost routers use reward minus charged units/200. Full-continuation credit is a policy-level heuristic when deployed stepwise, not an identified marginal contribution. No pilot adaptation.

Pilot caps 22,34,50 balanced within family; 360 disjoint roots. OOD 120 separate roots. Utility U=R-C/200. Compare routed candidates with both static charged policies. Screen requires paired mean utility gain >=0.02, approximate 95% root-level normal interval lower bound >0 and completion loss <=2 percentage points. Multiple comparisons and synthetic families make this exploratory. No post hoc changes to thresholds. Fit/calibration costs are separately recorded; route-specific calibration overhead must be amortized. Costs are synthetic, not hardware measurements.

## Pilot results

| Arm | Solved | Mean charged | Mean utility | Specialist calls |
| --- | ---: | ---: | ---: | ---: |
| uniform | 37/360 | 34.66 | -0.0705 | 0 |
| shared | 190/360 | 26.91 | 0.3932 | 0 |
| specialist | 160/360 | 28.99 | 0.2995 | 4262 |
| route_terminal | 227/360 | 24.46 | 0.5082 | 1056 |
| route_cost | 227/360 | 24.46 | 0.5082 | 1056 |
| route_full_cost | 203/360 | 26.23 | 0.4327 | 1000 |
| route_role_cost | 207/360 | 26.42 | 0.4429 | 1499 |
| monolithic | 265/360 | 21.19 | 0.6302 | 0 |

Best static charged arm by mean utility: shared.

| Route | vs shared | vs specialist | vs best static | vs monolithic |
| --- | --- | --- | --- | --- |
| route_terminal | PASS | PASS | PASS | FAIL |
| route_cost | PASS | PASS | PASS | FAIL |
| route_full_cost | PASS | PASS | PASS | FAIL |
| route_role_cost | PASS | PASS | PASS | FAIL |

Fit: 240/240 successful trajectories, 2400 labels, 14652 charged units. Calibration: 2880 matched state-budget triples, 240/240 successful archives; archive cost 14086; shared/first paired cost 74028; additional full-specialist continuation cost 38453. Complete per-root results, calibration prefixes, cell statistics and paired comparisons are in receipt.json.

## OOD changed role rule

| Arm | Solved | Mean charged | Mean utility | Specialist calls |
| --- | ---: | ---: | ---: | ---: |
| uniform | 13/120 | 34.86 | -0.0660 | 0 |
| shared | 34/120 | 32.80 | 0.1193 | 0 |
| specialist | 14/120 | 34.35 | -0.0551 | 1548 |
| route_terminal | 36/120 | 32.19 | 0.1390 | 555 |
| route_cost | 36/120 | 32.19 | 0.1390 | 555 |
| route_full_cost | 35/120 | 32.95 | 0.1269 | 413 |
| route_role_cost | 40/120 | 32.29 | 0.1719 | 471 |
| monolithic | 47/120 | 30.14 | 0.2410 | 0 |

## Post-run audit and next experiment

All four target depths have 720 matched triples. The terminal and cost-sensitive route tables are identical across all 48 populated cells, with 11 specialist cells; the utility objective adds no demonstrated routing value in this round. Relative to the shared policy, both improve utility by 0.114986 (approximate paired 95% interval 0.074121 to 0.155851) and completion by 10.28 pp. Relative to the optimistic monolithic role-aware policy, utility drops by 0.121917 and completion drops by 10.56 pp. The monolithic policy wins all three primary family means and all three budget means, and also wins on the separate changed-rule family. First-action calibration outperforms full-continuation credit in this setup, but full continuation has extra cost and is used as a heuristic for a different intervention.

Offline archive + shared/first calibration costs 88,114 units, versus 879 saved in 360 deployments. At the observed rates, pure charged-work break-even would need 36,088 deployment roots; reward-adjusted utility break-even would need 3,832 roots at the stipulated 200 units per success. These are linear amortization projections, excluding actual CPU/storage/inference overhead and assuming stationary rates. Fit cost is common to all fitted arms. Routing-specific overhead has not been recovered on the pilot.

Next (LJ-PAE-03): test an analytical regime/role-conditioned static router, action-disagreement-only routing and an on-policy checkpoint sampler against the learned table with fresh roots; reduce calibration cost, record actual scoring overhead, sweep stipulated specialist cost, and include a role-aware capacity-matched monolithic learner. Hold role information, total training labels, parameter capacity and deployment cost fixed before making claims about specialization. Introduce a partially observed coordination game in which specialized agents hold complementary private observations, communication is charged and terminal reward is shared. Advance to model adapters only after beating the strongest comparable single-agent policy. Preserve the negative cost-objective and monolithic-control results.

## Limits and verification

This tests a synthetic DFS search tree with observable regime and role and a predictable sparse-reward labeling rule. Decoys are shallow dead ends; no real dialogue, agent collaboration, learned context restoration, LoRA or token accounting. The calibration starting-prefix distribution differs from deployment states, and the cost surrogate is stipulated. The shared role-blind baseline is deliberately weaker in features; the monolithic role-aware control is essential. Fresh families vary mixtures but use the same role rule except explicit OOD; no claim of broad transfer. The source uses fixed root splits, invariants and exact within-runtime deterministic replay. Full GameJinn Python suite and Node CLI were not run in this execution environment.
