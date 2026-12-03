# NEON-LUDO-02 preregistration and execution queue

Parent: NEON-LUDO-01 PR #2, 5f5a8138752aad979452aa91150ceecae6fbe70c.
Status: CPU implementation and queued hardware studies; no new model results asserted.
Do not modify the original report, split generators, adapters or evaluation receipts.

## Historical audit

The published report's strict micro on confirm is 18/54 = 33.33% for base
Bonsai, 44/54 = 81.48% for adapted Bonsai, 31/54 = 57.41% for base
Inkling, and 50/54 = 92.59% for H2. Bonsai improves by 26/54 = 48.15
percentage points micro, versus 53.12 points in equal-skill macro. H2 improves
by 19/54 = 35.19 points micro over base Inkling, and 6/54 = 11.11 over
adapted Bonsai. Six clusters give a two-sided exact sign-flip minimum of
2/64 = 0.03125. H2 was selected by dev; the original confirm is now exposed.
The public report has 443 quarantined items, while both checked-in handoff
manifests say 471. The handoff's file hashes/byte counts also differ from
some prose report figures; audit actual bytes before admission. Distinguish
GB decimal from MiB binary in checkpoint sizes. Compare H2 to the best
single-model arm and skill-only routing, with paired outcomes; the previous
report's p-values against base models alone do not test the router's advantage.

The 502-record export explicitly forbids larger-model training before the
Agonist-03 human/policy gate. A row marked project_original does not settle
provider/model-specific distillation rights. Audit output is diagnostic and
does not grant permission. New native procedural reference data is separate;
provider outputs and derived labels need target-specific review.

## Prospective design

Use independent train, dev and confirmation seeds. Train: 32 worlds/288
cases. Dev: 12/108. Confirm: 24/216. Root identity and numeric fixtures change
within the inherited grammar. This is world-level generalization, not a new
grammar test. Add compositional OOD families and independent authoring in the
hardware campaign before claiming broader generalization. For confirmation,
an independent evaluator generates a secret 256-bit seed, commits its SHA-256
before any tuning, and stores it off-repo. The public CI seeds and test fixtures
are exposed development material. Freeze checkpoint, policy, config, training
manifest, baselines, target metrics, and budgets before releasing visible tasks.
Run once, score all cases including missing outputs as failures. No tuning,
reruns or repair with confirmation receipts. A subsequent campaign needs a new
seed. Publish hashes and aggregate receipts; hold reference answers private
until retiring the split.

Primary comparison: H2-style skill routing vs learned router vs best adapted
local model, strict paired micro success and API calls under fixed budget.
24 independent roots; report paired effect, world-cluster sign-flip p and
per-skill macro; use prespecified Holm correction across primary comparisons.
Report confidence intervals by root bootstrap. Secondary results: exact
verification, latency, token totals, peak memory, energy when measured,
model calls, CPU/NPU/GPU fallbacks, and failure taxonomy. Equal one-call
first-pass versus equal-budget repair results kept separate. Keep oracle
union privileged; compare on identical submitted cases with no post-hoc
budget or skill changes. Default paid model-token budget: USD 0.00.

## Priority queue, with promotion gates

| Study | Lane | Executable preparation | Promotion / stop rule |
|---|---|---|---|
| RQ-18 cross-model controller | CPU then NPU | neon02.fit_router, neon02_handoff fit-router, GAR03 transfer | Compare static math-to-Inky, budgeted categorical, logistic/MLP, looped 100–500M and Dory 4B. Fixed API budget <= 1/9 cases, > best local and parity or better than H2 on fresh roots; report Pareto curve and confidence, not target as evidence. |
| RQ-17 math/performance repair | RTX 5080 | native math/performance rows from prepare | Replay stage1/stage2 on new dev; train-only 40-step stage3 at 1K–2K, matched update budget vs balanced control; retain math gain without >5 pp loss on other skills on dev. Check exact reload parity; run prospective once after freeze. |
| RQ-21 real runtime | CPU | gamejinn.gar03 | Paired 9+ randomized trials, median ratio, q25 > 1.05 and correctness on independent workload before promotion. Compare all policies with four charged probes, account oracle time separately from candidate-only timing. Repeat under idle and controlled contention. |
| RQ-22 long training context | RTX 5080 | memory study protocol below | 2K verified baseline, then 4K/8K/16K; stop at first OOM per strategy and record. Numerical parity and real optimizer updates required, not inference or gradient accumulation posing as long-context backprop. |
| RQ-20 Hex and six native simulators | Linux/WSL | gamejinn.hex03, optional native-hex workflow | Compiled kernel exact parity and old/new move parity on pinned engine. Aim 100 panel and zero 10 ms breaches, record max/p95; do not claim if unmet. Execute native contracts for clash, doudizhu, generals, pokemon, polytopia, tavern; validate licenses and original test suites, mark unavailable dependencies individually. |
| RQ-19 InkyMini specialists | free API | fresh native visual/character rows | Base vs v1 vs rank-16 v2; 48+ permitted verified fresh train examples per target, <=2 training clients, fixed free-only model ID and billing proof. Standalone >0.85 macro is a target; preserve systems/narrative scores and check fresh split. |
| RQ-23 dependency-preserving memory | CPU then GPU/API | neon02.notebook_pilot | Symbolic certificate retains exact revision dependencies. Compare full context, latest-only, summary, retrieval, certificate and certificate+retrieval at matched token budgets. Add branch forks, tombstones, dynamically referenced keys, contradictory receipts and untagged natural-language notebooks. Separate exact symbolic fixture scores from model scores. |

### Hardware execution specifics

1. Recover and pin prior local runner configurations from D:/neon-ludo-01 and
   the HF checkpoint manifest. Verify checkpoint SHA-256 and model base hashes
   before loading. Never upload local paths, credentials or billing identifiers.
2. RQ-17: prepare first-party train references and upweight math/performance
   2x/4x in separate arms. Start from independently selected stage1/stage2
   incumbent; include frozen no-training incumbent and matched balanced replay.
   Use verifier-checked concise solutions; do not infer permission for model
   output distillation. Compare paired first-pass score and failure subtype.
3. RQ-18: use paired verified outcomes on the same fresh training tasks. Fit
   categorical baseline and train a small supervised controller on public
   features plus pre-decision receipts; no task/root IDs, answers, hidden
   labels, final oracle or future receipts. For learned loop controller, ablate
   loops 1/2/4, memory, receipts, uncertainty, skill labels. Use parity checks
   on XDNA2 against CPU, no GPU memory delta; report real NPU vs fallback
   dispatch counts. Transfer to held-out game families, then at least one
   separately authored EvalMath or other DataGoblin research environment.
   The GAR03 student is new and is not the historical RQ-16 checkpoint.
4. RQ-22: profile 1K and 2K, then per-layer activation checkpointing, CPU
   AdamW state offload, optimizer transfer overlap, sequence-aware exact
   chunked backward/streaming attention, and combinations. Report allocator
   allocated/reserved, WDDM budget, host RSS and swap, steps/s, tokens/s,
   transfer bytes, loss, grad norms and checksum before/after real optimizer
   update. FP32 small-fixture gradient comparison with unchunked reference;
   use calibrated dtype-dependent tolerances. 3 warmups + 10 steps when
   feasible; cap host RAM and reserve GPU headroom for existing jobs. No
   external spend, no concurrent GPU lane interference.
5. RQ-20: checkout upstream at 708509eb569a1c1f7dcbf2461801e8eee1fde1f1.
   Read each actual simulator README, contract and dependency lock; build
   pinned native toolchain, run upstream tests, then minimal real match with
   verified legality and replay hash. Record exact executable command,
   dependencies, CPU/GPU device, elapsed, exit status, metrics and blockers.
   Do not substitute synthetic simulators. Hex dev opening offset 1800
   must be checked against historical receipts; confirmation openings
   independently sampled and held out. CPU timing in CI is not target hardware.
6. RQ-19: check free API availability, terms and actual billing before starting.
   If unavailable, record blocker and use first-party offline data only;
   never silently switch to a paid model. Use separate adapters, verified
   checkpoint reloads, and clean training root manifests.
7. RQ-23: symbolic notebook certification is an existence proof for the
   represented immutable-reference grammar. Extend to independently
   generated untagged notebooks where relevance is inferred, with fresh
   full-context baselines and calibrated retrieval/summary token accounting.

## Reproduction commands

From this branch, install repository dependencies and run:
    
    python -m pip install -e . pytest
    python -m pytest -q tests
    python -m gamejinn.neon02 --audit benchmarks/neon-ludo-01-datagoblin-lanes --notebook-pilot --output audit.json
    python -m gamejinn.gar03 --train-seed <64-hex-train> --dev-seed <64-hex-dev> --count 6 --repeats 9 --output gar03.json
    python -m gamejinn.neon02_handoff prepare --train-seed <64-hex-train> --dev-seed <64-hex-dev> --output nl02-handoff
    python -m gamejinn.hex03 --upstream <pinned-upstream-checkout> --build-dir <scratch> --output hex03.json --panel

Replace placeholders with independent seeds/paths. The hardware handoff emits
verified native training references plus visible dev fixtures. Use each existing
hardware runner's actual CLI and pinned invocation; no invented model runner
commands are provided. See neon02_handoff --help for freeze, release, score
and fit-router. Fit-router requires a reviewed permission receipt bound to the
two exact prediction-file hashes. The scoring process must be separated from
actor access, and baseline freeze must be separately recorded by the evaluator.
Use the existing evidence ledger and export only train-approved receipts.

## Reporting and acceptance

Every study receives status complete, negative, blocked, or queued; include
revision, artifact hashes, task count, split, actual hardware, elapsed time,
verifier version and limitations. No promotion from a synthetic fixture
alone. Commit CPU evidence artifacts or concise summaries and safe manifests;
large adapters remain on approved HF storage. Do not tag human reviewers,
merge PR #2 or this stacked PR, or run paid training without further approval.

