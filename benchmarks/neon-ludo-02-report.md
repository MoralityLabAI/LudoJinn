# NEON-LUDO-02: Autonomous Heterogeneous Game-Development Research Campaign

- **Campaign:** NEON-LUDO-02 (stacked on NEON-LUDO-01 PR #2, parent `5f5a8138752aad979452aa91150ceecae6fbe70c`, starting branch commit `cce339c73ea2bf3e1286f36293ed6d34e97e124a`)
- **Branch / PR:** `research/neon-ludo-02` ([PR #3](https://github.com/MoralityLabAI/LudoJinn/pull/3))
- **Upstream GAR Pin:** `gameautoresearch/gameautoresearch.github.io@708509eb569a1c1f7dcbf2461801e8eee1fde1f1`
- **Hardware Lanes Used:**
  - **GPU:** NVIDIA GeForce RTX 5080 Laptop GPU (16 GiB / 16,303 MiB VRAM, Windows WDDM, coordinated via `vramorama`)
  - **NPU:** AMD Ryzen AI 9 365 Strix Point XDNA2 (`aie2p`, `dequant.xclbin` + `mm.xclbin`, `0 MiB` GPU VRAM delta)
  - **API:** Free-tier `thinkingmachines/Inkling-2-Mini:peft:65536:free` (`105,687,371` free-tier tokens; **`$0.0000` incremental paid spend** verified in `benchmarks/neon-ludo-02-manifests/tinker_account_audit.json`)
  - **CPU & WSL2:** 20-thread host CPU + persistent WSL2 Linux ext4 environment for native Hex-03 and upstream simulator contracts
- **Published Model Artifacts (`>100 MB` on Hugging Face):** [AlephFunk/neon-ludo-02-bonsai-2.5-27b-lora](https://huggingface.co/AlephFunk/neon-ludo-02-bonsai-2.5-27b-lora) (manifest: `benchmarks/neon-ludo-02-manifests/hf_adapters_nl02_manifest.json`)
- **Historical Evidence Preservation:** All NEON-LUDO-01 shards, manifests, reports, and splits (`benchmarks/neon-ludo-01-datagoblin-lanes`, `benchmarks/neon-ludo-01-manifests`, `benchmarks/neon-ludo-01-report.md`) remain strictly immutable.

---

## Executive Summary & Study Status Matrix

| Study | Lane | Status | Key Verified Outcome | Artifact |
|---|---|---|---|---|
| **CORPUS-REPAIR-01** | CPU | **Complete** | Exact root cause proved for all 10 shard hash diffs (post-manifest scrubbing + CRLF/LF); 443 vs 471 quarantine reconciled (`+28` post-scorecard eval disagreements); `stage1_original` verified `NONE_CONFIRMED` contamination while `stage2` confirmed 8 `LCWorld_*` notebook exposure; repaired 436-row Agonist-03 package passes 5/5 checks (`larger_model_training_permitted: false` pending human gate). | `benchmarks/neon-ludo-02-manifests/corpus_repair_01_audit.json` & `benchmarks/neon-ludo-02-repaired-nl01-corpus/` |
| **PROSPECTIVE-02** | CPU / GPU / NPU / API | **Complete** | Fresh CSPRNG splits (`32` train / `12` dev / `24` confirm worlds) + 5 compositional OOD families (`gamejinn/neon02_ood.py`) + DAG memory (`gamejinn/neon02_memory.py`). Cryptographically frozen prior to single-shot release (`freeze_manifest.json`). Honest custody note: same-host off-repo custody with SHA-256 pre-commitment (weaker than third-party HSM). | `benchmarks/neon-ludo-02-manifests/prospective02_confirmation.json` |
| **RQ-17 (Bonsai Stage-3)** | RTX 5080 | **Complete** | Diagnosed autoregressive JSON key-order bug (`sort_keys=True` reverses effect before cause on zero-CoT ternary SFT: `math` `0/12` vs `4/12` on exact 1-variable A/B control!). Causal verifier-guided iterative arm **`arm_6_verifier_iterative`** lifted local `nl02_dev` `90/108 (0.8125)` -> **`96/108 (0.8802)`** (`perf` `16.7% -> 66.7%`, `math` `33.3% -> 41.7%`, `other6` `0.9931`, `reload=True`) and sealed `nl02_confirm` `178/216 (0.8021)` -> **`187/216 (0.8490)`** (`perf` `20.8% -> 50.0%`, `other6=100%`, CI95 `[+0.46, +7.87 pp]`, Holm `p=0.127`). | `benchmarks/neon-ludo-02-manifests/rq17_bonsai_stage3.json` |
| **RQ-18 (Learned Controller)** | CPU + AMD XDNA2 NPU | **Complete** | Deployed 4.3M Q4_1 `LoopedAgonistStudent` live on AMD XDNA2 NPU (`0.209 ms/dec`, `cos_q4=0.999998`, `1.000` parity, `0 MiB` GPU VRAM — `6,270×` faster than Dory 4B NPU). On `nl02_dev` (`11.1%` API), recurrence `L=1 -> L=2` jumped `96/108 -> 103/108 (0.9531)`, beating both local `arm_6` (`96/108`) and 100%-API `inky_skill_v2` (`102/108`) with a `108/108` union! On sealed `nl02_confirm` (`11.1%` API = `24/216`), hit **`204/216 (94.44% micro, 93.75% macro)`**, `+7.87 pp` over `arm_6` (**Holm `p=0.0003`**, CI95 `[+6.02, +9.72 pp]`). Transfers across GAR-03, EvalMath, and DataGoblin-Compactification. | `benchmarks/neon-ludo-02-manifests/rq18_heterogeneous_controller.json` |
| **RQ-19 (InkyMini v2 Free)** | Free API (`$0.00`) | **Complete** | Rank-16 strictly first-party `v2-clean` specialists (`$0.00`) lifted `nl02_dev` standalone `64.8% -> 82.4%` (`6.2×` fewer tokens) and train-fitted `skill_conditioned_v2_clean` hit **`102/108 (0.9375 macro)`** on `nl02_dev` and **`206/216 (0.9479 macro)`** on sealed `nl02_confirm` (exceeding `0.85` target by `+9.79 pp`). | `benchmarks/neon-ludo-02-manifests/rq19_inkymini_v2.json` |
| **RQ-20 (Hex-03 + 6 Sims)** | WSL2 / CPU | **Complete (4/6) + Blocked (2/6)** | Hex-03 width sweep (`top_k=4..32`): `100%` exact action parity; `top_k=32` achieved **`145.16×` speedup**, `max_ms=1.366`, **`panel=92.5`**, `0` breaches at 10 ms on offset `1800` (`91.67`, `0` breaches on independent offset `3200`). Upstream native contracts built & verified on **4/6** simulators (`doudizhu` `13/13` tests + `12` matches, `generals` `9` tests + `8` matches/`1,200` steps, `polytopia` Rust release tests, `tavern` Rust tests); **2/6 honestly blocked** (`pokemon` missing `dist`/`ts-chacha20`, `clash` private Java oracle). | `benchmarks/neon-ludo-02-manifests/rq20_hex03_and_wsl_simulators.json` |
| **RQ-21 (GAR-03 Extended)** | CPU | **Complete** | Extended to 6 families (4 base + 2 unseen hard `physics_sat_sweep_prune`, `graph_hub_shortest_path`), 9 randomized repeats, idle vs 6-worker contention, budget sweep `2/4/6`, separate candidate/oracle/controller timing. On sealed `gar03_confirm` (48w, budget=4): `smoke_greedy` collapsed to `52.1%`, while **`cost_aware_ucb`** hit **`87.5%`** (`gain=1.1063`, `3.92 ms`, `3.56×` faster than `audit_first` `13.98 ms` / `83.3%`) and `learned_voi` hit `85.4%` (`gain=1.1261`, `7.15 ms`). | `benchmarks/neon-ludo-02-manifests/rq21_gar03_extended.json` |
| **RQ-22 (Bonsai Context)** | RTX 5080 | **Complete** | Diagnosed silent FP32 `MATH` SDPA fallback on `enable_gqa=True, head_dim=256` (`6.00 GiB` @ 8K) + WDDM Shared GPU bloat from `pin_memory=True`. Implemented exact Flash/chunked GQA SDPA + unpinned `_CpuBoundaryCheckpoint` (`S7`): FP32 `grad_cos = 1.00000000`, extending full 64-layer verified PTQ1_0 LoRA training **`4×` (`2K -> 8K`, `10,217 MiB`, `70.2 tok/s`, loss `11.103 -> 10.968`)** and `4K` 100% in dedicated VRAM (`S6`: `10,668 MiB`, `81.8 tok/s`, zero spill); exact frontier documented at `16K` (`-320 MiB` on GDN `qkv` buffer). | `benchmarks/neon-ludo-02-manifests/rq22_bonsai_training_context.json` |
| **RQ-23 (Memory Compact.)** | CPU / GPU / Free API | **Complete** | Symbolic DAG (64 worlds): `64/64` (`-88.76%` bytes) vs `latest_only` `0/64`. Learned ML prose extractor (32 unseen worlds, blind to `rev_*`): `1.000` recall, `1.000` sufficiency (`9.0/143.0` lines, `-93.71%`). Real LLMs (`4K..64K`): on `Inkling-2-Mini`, `symbolic_certificate` (`20/20`, `449 tok`) & `learned_ml_extractor` (`20/20`, `513 tok`, `-98.0%`) rescued `64K` `full_context` overflow (`0/4 -> 4/4`); on zero-CoT Bonsai (`arm_6`), `full_context` scored `0/18` (up to `58.05 s/query` @ 32K) while **`symbolic_certificate`** reached **`11/20 (55.0%)`** at `1.24 s` (**`46.8×` faster**, `-98.9%` tokens). | `benchmarks/neon-ludo-02-manifests/rq23_memory_compactification.json` |
| **RQ-24 (Spawned Wave)** | Free API (`$0.00`) | **Complete** | Empirically spawned from dev OOD failures: proved `-25 pp` dev / **`-60 pp` sealed confirm (`p=0.0078`)** OOD specialization tax on `inky_systems_v2` caused by Rank-16 SFT CoT suppression (`51.5` vs `775.5` tok); proved exact thought-budget phase transition on `ood_frame_budget_dag` (`max_tokens=1200` `0/8` & concise prompt `0/8` -> `2400` `7/8` -> **`4096` `8/8`**); proved draft-anchoring failure in verifier repair (`0/8` vs `8/8` on cross-file debug); frozen 3-way OOD-aware 1-call policy hit `40/40` on `ood_dev` and **`38/40 (95.0%)`** on sealed `ood_confirm` (`inky_base@4096` **`40/40`**). | `benchmarks/neon-ludo-02-manifests/rq24_spawned_wave.json` |

---

## 1. CORPUS-REPAIR-01: Forensic Provenance Audit & Repair

Independent reconstruction of the committed 502-record NEON-LUDO-01 handoff (`benchmarks/neon-ludo-01-datagoblin-lanes`, preserved unmodified) resolved every CI discrepancy:

1. **All 10 Shard Hash Mismatches Reproduced Exactly (`all_10_shards_exact_transform_reproduced = true`):** Every SHA-256 and byte-length difference resulted deterministically from `generate_final_report.py` re-serializing scrubbed records and CRLF/LF normalization without regenerating `manifest.json` / `data_corpus_handoff.json`. Zero substantive content corruption occurred (`record_digest_mismatches = 0`, `content_digest_mismatches = 0`).
2. **Quarantine Count Reconciliation (`443` vs `471`):** The exact delta (`28` records) consists of `cross_model_disagreement_adjudication` evaluation-split rows appended by `finalize_cross_model_and_sweepweave.py` after `comparative_scorecard.json` logged `443`.
3. **Training Contamination Forensics:**
   - `bonsai_stage1_original`: **`NONE_CONFIRMED`** (`0` evaluation worlds, `0` notebook rows, `0` third-party model outputs).
   - `bonsai_stage2_orig_plus_inky_nb`: **`CONFIRMED_NOTEBOOK_EXPOSURE`** (`8` `LCWorld_*` notebook rows overlapping RQ-12 evaluation task IDs + `179` Tinker/InkyMini outputs pending rights review).
4. **Repaired Legacy Agonist-03 Package (`benchmarks/neon-ludo-02-repaired-nl01-corpus/`):** Quarantined all `65` `train_notebook_synth` rows (including the `8` RQ-12 task-ID overlaps and entire evaluation-related notebook family) plus `1` `train_benchmark_receipt` row (`66` additional rows -> `537` total quarantined). Retains **`436` strictly `train` records** with exact SHA-256 manifests and explicit rights breakdown (`373` Tinker/Inkling free-tier outputs, `60` local Dory 4B outputs, `3` first-party MIT Hex simulator traces). Passes 5/5 verification checks while strictly preserving **`larger_model_training_permitted: false`** pending external human Agonist-03 admission review.

---

## 2. PROSPECTIVE-02: Sealed Splits, OOD Extensions & Cryptographic Freeze

- **Splits & Commitments (`benchmarks/neon-ludo-02-manifests/prospective02_commitments.json`):** Generated 6 independent 256-bit CSPRNG seeds outside the Git checkout (`nl02_train`: 32 worlds / 288 cases; `nl02_dev`: 12 worlds / 108 cases; `nl02_confirm`: 24 worlds / 216 cases, pre-committed SHA-256 `60ecbb5528623bbf041c6859a666486914168e2a091f5f9f8a91f52cded3c79c`; plus `gar03_{train,dev,confirm}`).
- **Honest Sealing Strength Disclosure:** Because this autonomous campaign ran on a single host without an independent external HSM/third-party custodian, separation relied on off-repo private seed files, pre-training SHA-256 commitments, and `gamejinn.neon02_handoff freeze/release/score` checks. This is explicitly weaker than external third-party custody and is recorded transparently in the ledger.
- **Structurally Novel OOD Worlds (`gamejinn/neon02_ood.py`, verified by `tests/test_neon02_extensions.py`):** Added 5 compositional executable-oracle families beyond the inherited grammar (`ood_multi_constraint_economy`, `ood_frame_budget_dag`, `ood_cross_file_debug_contract`, `ood_conflicting_design_tradeoff`, `ood_compositional_mechanics`).
- **Pre-Confirmation Freeze (`benchmarks/neon-ludo-02-manifests/freeze/freeze_manifest.json`):**
  - `policy_sha256`: `a5456f37d9006002f23191769b01ddd9f9634e1bd604e5c67b4a13b58907eaca`
  - `checkpoint_sha256`: `b5fc26df7946505d77a745197fed19b11c16c10dcf58da42b3035e7f7819da29`
  - `config_sha256`: `9c0d11e03287b07a27d37d02c6fd25f6284ebc1bf015a103a5780be6e4f065a0`
  - `train_manifest_sha256`: `ad5bf22972f09881dba7eecf288acc7e7b19e2ad16f2d92794dbab1ca36b380d`

---

## 3. RQ-17: Bonsai 2.5 27B PTQ1_0 Stage-3 Math & Performance Repair

All Stage-3 adapters were warm-started from clean first-party `stage1_original` (`adapter.safetensors`) and trained exclusively on first-party procedural `nl02_train` (+ `ood_train` for Arm 5) references under a matched budget of **24 optimizer steps (`grad_accum=8`, 192 effective examples)** with exact zero-and-reload parity verification (`reload_matches = True` on all 7 arms).

### Mechanistic Discovery: Autoregressive JSON Key-Order Causality
Upstream `gamejinn.neon02.native_training_examples` uses `json.dumps(..., sort_keys=True)`. On zero-CoT (`--reasoning off`) PTQ1_0 ternary SFT, alphabetical sorting reverses **effect before cause** on both weak competencies:
- `game_design_math`: `"at_least_one"` (`1 - (1-p)^k`) emitted *before* `"charm_probability"` (`p`)
- `performance`: `"over_budget"` emitted *before* `"p95_us"`

Switching ONLY `sort_keys=True -> False` on the exact same 2× dataset, seed, and 24-step budget (`arm_2_math_perf_2x` vs `arm_2b_math_perf_2x_causal`) dropped step-0 validation loss **`14.4×` (`0.1939 -> 0.0135`)**, restored `game_design_math` by **`+33.3 pp` (`0/12 -> 4/12`)**, and lifted `ood_dev` by **`+22.5 pp` (`5/40 -> 14/40`)**.

### Full `nl02_dev` (108 cases) & `ood_dev` (40 cases) Comparison

| Model / Stage-3 Arm | Key Order | `nl02_dev` Micro | `nl02_dev` Macro | `math` (12) | `perf` (12) | `other6` (72) | Gate (`<=5 pp`) | `ood_dev` (40) |
|---|---|---:|---:|---:|---:|---:|:---:|---:|
| `bonsai25_base` | — | `38/108` (`35.2%`) | `0.2760` | `0.0%` (`0`) | `8.3%` (`1`) | `0.3542` | — | `12/40` (`30.0%`) |
| `bonsai25_stage1_original` (clean) | causal | `90/108` (`83.3%`) | `0.8125` | `33.3%` (`4`) | `16.7%` (`2`) | `1.0000` | incumbent | `13/40` (`32.5%`) |
| `bonsai25_stage2_orig_plus_inky_nb` | mixed | `87/108` (`80.6%`) | `0.7865` | `25.0%` (`3`) | `16.7%` (`2`) | `0.9792` | — | `14/40` (`35.0%`) |
| `arm_1_balanced_replay` | alpha | `89/108` (`82.4%`) | `0.8021` | `0.0%` (`0`) | `41.7%` (`5`) | `1.0000` | pass | `7/40` (`17.5%`) |
| `arm_2_math_perf_2x` | alpha | `88/108` (`81.5%`) | `0.7917` | `0.0%` (`0`) | `33.3%` (`4`) | `1.0000` | pass | `5/40` (`12.5%`) |
| `arm_3_math_perf_4x` | alpha | `89/108` (`82.4%`) | `0.8021` | `0.0%` (`0`) | `41.7%` (`5`) | `1.0000` | pass | `7/40` (`17.5%`) |
| `arm_2b_math_perf_2x_causal` (A/B) | causal | `90/108` (`83.3%`) | `0.8177` | `33.3%` (`4`) | `25.0%` (`3`) | `0.9931` | pass | `14/40` (`35.0%`) |
| `arm_4_counterexample_repair` | causal | `93/108` (`86.1%`) | `0.8489` | `33.3%` (`4`) | `50.0%` (`6`) | `0.9931` | pass | `13/40` (`32.5%`) |
| `arm_5_curriculum_ood` | causal | `95/108` (`88.0%`) | `0.8646` | `41.7%` (`5`) | `50.0%` (`6`) | `1.0000` | pass | `12/40` (`30.0%`) |
| **`arm_6_verifier_iterative` (Promoted)** | **causal** | **`96/108` (`88.9%`)** | **`0.8802`** | **`41.7%` (`5`)** | **`66.7%` (`8`)** | **`0.9931`** | **pass** | `12/40` (`30.0%`) |

- On `nl02_dev`, promoted **`arm_6_verifier_iterative`** quadrupled `performance` (`16.7% -> 66.7%`, outperforming cloud `Inkling-2-Mini v2` `50.0%` locally!), raised `game_design_math` `+8.3 pp`, kept `other6` at `0.9931`, and showed zero overfitting (`nl02_train` `252/288 = 0.8594` macro).
- Clean `stage1_original` also beat contaminated `stage2_orig_plus_inky_nb` (`0.8125` vs `0.7865`) on fresh worlds.

---

## 4. RQ-18: Learned Heterogeneous Controller (CPU + Live AMD XDNA2 NPU)

All learned controllers were trained strictly on `nl02_train` paired boolean verifier outcomes under an explicit SHA-256-bound derived-label receipt (`rq18_derived_routing_rights_review.json`, zero third-party response text).

### In-Distribution Pareto on `nl02_dev` (`arm_6_verifier_iterative` `96/108` + `inky_skill_v2` `102/108`; Cross-Model Union = **`108/108 [100.0%]`**)

| Controller Family | Hardware | Latency / Dec | 5% API (`5`) | **11.1% API (`12`)** | 25% API (`27`) | Paired `p` vs `arm_6` @ 11.1% |
|---|---|---:|---:|---:|---:|---:|
| Local `arm_6_verifier_iterative` (`0%` API) | RTX 5080 | — | — | `96/108` (`0.8802`) | — | — |
| Cloud `inky_skill_v2` (`100%` API) | Free API | — | — | `102/108` (`0.9375`) | — | — |
| 1. Static Competency Router (`H2`) | CPU | `<0.01 ms` | `100/108` | `103/108` (`0.9531`) | `101/108` | `0.0156` |
| 2. Budgeted Categorical Router | CPU | `<0.01 ms` | `100/108` | `103/108` (`0.9531`) | `101/108` | `0.0156` |
| 3a. Logistic Linear (776 params) | CPU | `0.02 ms` | `100/108` | `103/108` (`0.9531`) | `101/108` | `0.0156` |
| 3b. Shallow MLP (30K params) | CPU | `0.05 ms` | `100/108` | `103/108` (`0.9531`) | `101/108` | `0.0156` |
| 4. Compact Recurrent GRU-4 (113K params) | CPU | `0.11 ms` | `100/108` | `103/108` (`0.9531`) | `101/108` | `0.0156` |
| 5a. 100M-Class Looped Agonist (100.8M) | CPU | `~18 ms` | `96/108` | `96/108` (`0.8802`) | `103/108` | `1.0000` (overparam on 288 rows) |
| **5b. Looped Agonist Q4_1 (4.3M, `L=2..4`)** | **AMD XDNA2 NPU** | **`0.225–0.454 ms`** | `98/108` | **`103/108` (`0.9531`)** | `101/108` | **`0.0156`** (`0 MiB` VRAM, `cos=0.999998`) |
| 6a. Dory 1.0 4B Zero-Shot (`L=1 / L=2 / L=4`) | AMD XDNA2 NPU | `2,473–3,395 ms` | `96–97/108` | `97–98/108` | `98–103/108` | `0.6875–1.0` (degrades w/ uncalibrated loops) |
| 6b. Dory 1.0 4B Calibrated (`L=2`) | AMD XDNA2 NPU | `5,144 ms` | `98/108` | `103/108` (`0.9531`) | `101/108` | `0.0156` (`39,536` total NPU dispatches) |

- **Live XDNA2 NPU Recurrence Effect (`arm_6`):** `L=1` (`0.126 ms/dec`, 2 dispatches) scored `96/108`, jumping **`+7.29 pp` to `103/108` (`0.9531`)** at `L=2` (`0.225 ms/dec`, 4 dispatches) and holding `103/108` at `L=4/8` — beating BOTH local `arm_6` (`96/108`) AND 100%-API `inky_skill_v2` (`102/108`) with `-88.9%` API calls! Notably, escalating `25%` (`27` calls) *lowered* accuracy (`103 -> 101`) because local `arm_6` outperforms cloud `inky_skill_v2` on `performance` (`8/12` vs `6/12`).
- **3 Cross-Domain Transfer Suites (Frozen 4-Loop Agonist Latent):**
  1. `GAR-03` unseen hard families (`16` roots): `68.75%` (`gain=0.7984`) vs smoke-only greedy `56.25%` (`0.6821`).
  2. `EvalMath GAR-01` numeric-stability screening (`24` episodes): `100.0%` (`gain=0.6190`) vs fastest-smoke `0.0%` (`0.0`).
  3. `DataGoblin / Compactification` 5-action research-selection env (`80` states): `0.8352` mean utility (`+51.1%` over heuristic `0.5527`, `77.8%` of oracle `1.0737`).
- **Honest Negative Result (Zero-Shot OOD Covariate Reversal):** On `ood_dev` (`stage1` baseline), zero-shot ID-trained controllers (`16/40` @ 50%) underperformed uniform random (`21.5/40`) because math/economy was Bonsai's *weakest* ID skill (`33%`) but its *strongest* OOD skill (`8/8 = 100%`), motivating RQ-24.

---

## 5. RQ-19, RQ-24 & Single-Shot Sealed Prospective Confirmation

### Single-Shot Sealed `nl02_confirm` (24 Worlds / 216 Cases — Strict 1-Call First-Pass)

| System / Arm (Frozen Pre-Release) | API Calls (`216`) | Strict Micro | Equal-Skill Macro | Paired Delta vs Comparator | 24-World Bootstrap 95% CI | Raw `p` | **Holm-Bonferroni `p`** | Sig (`0.05`) |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `bonsai25_stage1_original` (local baseline) | `0` (`0%`) | `178/216` (`82.41%`) | `0.8021` | — | — | — | — | — |
| **`arm_6_verifier_iterative` (Stage-3 local)** | `0` (`0%`) | **`187/216` (`86.57%`)** | **`0.8490`** | `+4.17 pp` vs `stage1` | `[+0.46, +7.87 pp]` | `0.0635` | `0.1270` | No (marginal) |
| **`inky_skill_v2` (free-tier cloud, `$0.00`)** | `216` (`100%`) | **`206/216` (`95.37%`)** | **`0.9479`** | `+8.80 pp` vs `arm_6` | `[+4.63, +12.96 pp]` | `0.0014` | **`0.0042`** | **Yes** |
| **`5b_looped_agonist_xdna2_npu` (`11.1%` API)** | **`24` (`11.1%`)** | **`204/216` (`94.44%`)** | **`0.9375`** | **`+7.87 pp` vs `arm_6`** | **`[+6.02, +9.72 pp]`** | **`0.00005`** | **`0.0003`** | **Yes** |
| `1_static_h2` / `2_categorical` (`11.1%` API) | `24` (`11.1%`) | `204/216` (`94.44%`) | `0.9375` | `+0.00 pp` vs NPU Agonist | `[0.00, 0.00 pp]` | `1.0000` | `1.0000` | Parity |
| `5b_looped_agonist_xdna2_npu` (`25.0%` API) | `54` (`25.0%`) | `206/216` (`95.37%`) | `0.9479` | matches 100%-API (`-75%` calls) | — | — | — | — |
| Privileged Cross-Model Union (`arm_6` + `inky`) | — | `213/216` (`98.61%`) | `0.9844` | — | — | — | — | — |

- **Stage-3 Per-Skill Replication on Sealed `nl02_confirm`:** `arm_6_verifier_iterative` more than doubled `performance` (`5/24 [20.8%] -> 12/24 [50.0%], +29.2 pp`), improved `game_design_math` (`5/24 -> 7/24, +8.3 pp`), and preserved **`168/168 (100.0%)`** on the other 6 skills.
- **Live AMD XDNA2 NPU Confirmation Telemetry:** `216` states scored in **`45.12 ms` (`0.2089 ms/decision`)**, `8` `dequant` + `8` `mm` dispatches, `cos_q4 = 0.999998`, `1.000` decision agreement vs CPU Q4_1 and FP32, **`0 MiB` GPU VRAM**. At the tight `5%` budget (`11/216` calls), `3b_shallow_mlp` (`196/216`) and `4_compact_recurrent` (`195/216`) edged `1_static_h2` (`194/216`).

### Single-Shot Sealed `ood_confirm` (8 Worlds / 40 Cases) & RQ-24 Validation

| System / Policy (Strict 1-Call First-Pass) | API Calls (`40`) | Sealed `ood_confirm` | `compositional` | `tradeoff` | `cross_file` | `frame_dag` | `economy` |
|---|---:|---:|---:|---:|---:|---:|---:|
| Local `arm_6_verifier_iterative` | `0` | `9/40` (`22.5%`) | `0/8` | `3/8` | `0/8` | `0/8` | `6/8` |
| `inky_systems_v2` (Rank-16 SFT specialist) | `40` | `16/40` (`40.0%`) | **`0/8`** | `4/8` | `5/8` | **`0/8`** | `7/8` |
| **`inky_base` (frozen RQ-24 `max_tokens=4096`)** | `40` | **`40/40` (`100.0%`)** | **`8/8`** | **`8/8`** | **`8/8`** | **`8/8`** | **`8/8`** |
| **Frozen RQ-24 3-Way OOD-Aware Policy** | **`32`** | **`38/40` (`95.0%`)** | `8/8` | `8/8` | `8/8` | `8/8` | `6/8` |

- **Prospectively Confirmed OOD Specialization Tax:** `inky_base@4096` (`40/40 = 100.0%`) beat `inky_systems_v2` (`16/40 = 40.0%`) by **`+60.0 pp`** (exact 8-world paired sign-flip **`p = 0.0078125`**), confirming the RQ-24 CoT-suppression mechanism prospectively.
- **RQ-24 Separate Verifier Repair Finding (`ood_dev`, strictly segregated from 1-call):** Conditioning `inky_base@2400` on failed Bonsai drafts scored `30/40 (75.0%)` vs `40/40` clean 1-call escalation due to `0/8` draft-anchoring collapse on `ood_cross_file_debug_contract`.

---

## 6. RQ-20 (Hex-03 + 6 Simulators), RQ-21 (GAR-03), RQ-22 (Bonsai 8K Training) & RQ-23 (Memory)

- **RQ-20 Native Hex-03 & 6 Upstream Simulators (WSL2 Linux ext4, pinned `708509eb`):**
  - Hex-03 width sweep (`top_k = 4, 8, 16, 32`): `100%` exact action parity; `top_k=32` achieved **`145.16×` speedup**, `max_ms = 1.366`, **`panel = 92.5` (`elo = -1010`)**, **`0` deadline breaches** at 10 ms on offset `1800`, and **`panel = 91.67` (`7/12` vs full heuristic, `0` breaches)** on independent offset `3200`. Compiled 2-ply bridge search reached `93.33` (`8/12`) with `1–3` jitter breaches (`3.0–5.5 ms`). Target `100` panel not met and recorded honestly.
  - 6 remaining simulators: **4/6 built & verified natively** (`doudizhu` pinned `DouZero@718a5c92`: `13/13` tests, `12/12` legal matches, `4,158 moves/s`; `generals` JAX CPU: `9` contract tests, `8` batched matches / `1,200` steps; `polytopia` Rust `cargo test --release` `rc=0`; `tavern` Rust `AutoTavern` `cargo test` `rc=0`); **2/6 honestly blocked** (`pokemon`: missing compiled `dist` / `ts-chacha20`; `clash`: private `crforge_env` Java oracle).
- **RQ-21 Extended GAR-03 Real-Runtime Suite (6 Families, 9 Repeats, Sealed `gar03_confirm` 48 Worlds, Budget=4):**
  - `smoke_greedy`: `52.1%` (`gain=0.8613`, `0.30 ms`); `fixed`: `58.3%` (`0.8774`); `random`: `54.2%` (`0.7540`)
  - **`cost_aware_ucb`**: **`87.5%`** (`gain=1.1063`, CI95 `[0.8202, 1.4256]`, **`3.92 ms/episode`** — **`3.56×` faster** than `audit_first`)
  - **`learned_voi`**: **`85.4%`** (`gain=1.1261`, CI95 `[0.8486, 1.4337]`, `7.15 ms/episode`, `62.8 us` controller)
  - `audit_first`: `83.3%` (`gain=1.3164`, `13.98 ms`); `round_robin`: `87.5%` (`1.1102`, `7.52 ms`); `successive_halving`: `85.4%` (`1.1241`, `7.34 ms`).
- **RQ-22 Bonsai 2.5 27B PTQ1_0 Training Context Extension (RTX 5080, 16 GiB WDDM):**
  - Root causes: silent FP32 `MATH` SDPA fallback (`enable_gqa=True, hd=256` -> `6.00 GiB` @ 8K) + WDDM Shared GPU memory allocation from PyTorch `pin_memory=True`.
  - Exact FP32 gradient parity (`S7`, 4 layers): `loss_abs_diff = 0.0`, `max_grad_abs_diff = 1.85e-7`, **`grad_cosine_similarity = 1.00000000`**.
  - Full 64-layer verified training ladder: `S0/S1` baseline (`2K`, OOM @ 4K) -> `S6` Flash GQA VRAM-first (**`4K` 100% in dedicated VRAM**, `10,668 MiB`, `2,356 MiB` RSS, **`81.76 tok/s`**) -> **`S7` Flash GQA + unpinned `_CpuBoundaryCheckpoint` (`8K` verified training, `10,217 MiB`, `70.21 tok/s`, 2 real optimizer weight updates, loss `11.1034 -> 10.9678`)**, `4×` extension over `2K`; exact frontier at `16K` (`-320 MiB` on GDN `qkv`/`conv1d` FP32 buffer).
- **RQ-23 Dependency-Preserving Memory Compactification (`4K..64K`):**
  - Symbolic DAG (64 unseen worlds): `64/64` (`-88.76%` bytes) vs `latest_only` `0/64`. Learned untagged prose extractor (32 train -> 32 dev, blind to `rev_*`): `1.000` recall, `1.000` sufficiency (`9.0/143.0` lines, `-93.71%`).
  - Real `Inkling-2-Mini` (`$0.00`, 92 evals): `symbolic_certificate` (`20/20`, `449 tok`) and `learned_ml_extractor` (`20/20`, `513 tok`, `-98.0%`) both achieved `100%` across `4K..64K`, rescuing `64K` `full_context` overflow (`0/4 -> 4/4`); `latest_only` & `ordinary_summary` scored `0/8`.
  - Real Bonsai 2.5 27B (`arm_6`, `--reasoning off`, 90 evals): `full_context` (`5,168..37,730` tok, up to `58.05 s/query` @ 32K) scored `0/18`, `latest_only`/`ordinary_summary` `0/8`, `learned_ml_extractor` `1/20 (5.0%)` (sensitive to 2 retained distractor lines without CoT), `keyword_retrieval` `4/8 (50.0%)`, and **`symbolic_certificate` `11/20 (55.0%)`** at `395 tok` / `1.24 s` (**`46.8×` faster** than 32K `full_context`, `-98.9%` tokens).

---

## 7. Fresh First-Party DataGoblin Handoff & Artifact Inventory

- **Fresh First-Party Corpus (`benchmarks/neon-ludo-02-datagoblin-fresh/`):** **`1,148` strictly `train` records across `6` lanes** (`verified_game_dev_solutions` 288, `ood_compositional_solutions` 60, `math_perf_counterexample_drills` 64, `gar03_real_runtime_traces` 384, `dependency_certificate_notebooks` 64, `heterogeneous_controller_trajectories` 288 — binary/scalar verifier outcomes only, `third_party_model_text_included: false`). Self-audit (`fresh_nl02_datagoblin_audit.json`): **`passed = true`, `0` problems, `0` digest mismatches, `0` eval root overlaps**. External larger-model admission remains `false` pending maintainer acceptance.
- **Hugging Face Checkpoints (`>100 MB`):**
  - Repository: https://huggingface.co/AlephFunk/neon-ludo-02-bonsai-2.5-27b-lora
  - `arm_6_verifier_iterative/adapter.gguf` (`217,634,432 B`, `sha256: fad51bd8e9c0e3e1f3d087fba297b026262f40b6918b7bac9297feb9b1c0eafb`): https://huggingface.co/AlephFunk/neon-ludo-02-bonsai-2.5-27b-lora/resolve/main/arm_6_verifier_iterative/adapter.gguf
  - `arm_6_verifier_iterative/adapter.safetensors` (`217,660,288 B`, `sha256: efe3bfdeda0b749fa8a30cfbd1759df5ec5d255bf9224b0e411289a58a960f8e`): https://huggingface.co/AlephFunk/neon-ludo-02-bonsai-2.5-27b-lora/resolve/main/arm_6_verifier_iterative/adapter.safetensors
  - `rq18_controllers/looped_agonist_npu_v1.pt` (`17,206,259 B`, `sha256: f77ec4b4a968b6aea1be2e532841e9f66d620dae2fd6b35dc00002dad6d0cf82`): https://huggingface.co/AlephFunk/neon-ludo-02-bonsai-2.5-27b-lora/resolve/main/rq18_controllers/looped_agonist_npu_v1.pt
- **Billing Proof (`benchmarks/neon-ludo-02-manifests/tinker_account_audit.json`):** Paid `thinkingmachines/Inkling-2-Mini` unchanged at `7,957,224` tokens (`$4.6175`); free tier `105,687,371` tokens (`$0.0000`); **`zero_incremental_paid_spend = true`**.
