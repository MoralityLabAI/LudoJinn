# LUDO-OMNI-01 — Multimodal Player Bootstrap Campaign Report

**Campaign Status:** Complete (Phases 0, 1A, 1B, 2A, 2B, 2C, 3 executed; Step 4 WeMM-35B offline teacher audited and host-blocked with receipt).  
**Promotion Gate Verdict:** **PILOT / REDESIGN** — LoRA adaptation on `Rhine-AI/basil-1b` delivers clear policy and closed-loop gains over frozen Basil (`+8.4` to `+8.9 pp` acceptable-action accuracy, rollout score `-0.50 -> +0.80..+1.42`) and the portable 4-bit NF4 RTX 3050 handoff achieves `97.27%` BF16 agreement at `1.437 GiB` allocated VRAM, **but** under the matched 256-step (1-epoch) budget neither fused arm (`C`, `D`) beat `A: text_only` by the preregistered `>= 5 pp` whole-episode success margin nor outperformed the matched-capacity shuffled-WeMM control (`E`) on unseen sealed confirmation families. All positive, null, and negative findings are reported verbatim below.

---

## 1. Executive Summary & Deliverables

| Deliverable | Outcome | Key Measured Evidence | Receipt |
|---|---|---|---|
| **Phase 0: Replay, Real Pixels & Seal** | **PASS** | `8/8` Chrome engine-vs-pixel & zero-hidden-leak parity; `persuasive/pr01/player.html` live interactive capture (`diff=0.0759`); `20` disjoint world families (`12/4/4` × `4` roots = `80` roots); `5,440` Chrome PNGs (`116.92 s`); prospective confirm seal committed pre-training (`67fea350...`). | [phase0_replay_observation.json](receipts/phase0_replay_observation.json), [confirmation_seal.json](receipts/confirmation_seal.json) |
| **Phase 1A: Frozen WeMM-0.9B Caches** | **PASS** | Separate text & image `512`/`256`-d FP16 memmaps + train-only PCA `(6,6,32)` vision spatial grids across all `5,440` transitions (`peak_alloc=2.023 GiB`, post-unload `0.0092 GiB`, batch-vs-single max diff `0.00183` text / `0.00342` image). | [phase1a_wemm09b_cache.json](receipts/phase1a_wemm09b_cache.json) |
| **Phase 1B: Basil-1B Ablations & Confirm** | **COMPLETE (Pilot / Redesign)** | `smoke64` PASS (`2.646 GiB`, zero base drift, `0.0` reload diff); `15` matched 256-step runs (`5` arms × seeds `17, 29, 41`) + Arm F controls. Dev champion `fused_wemm_s17` (`0.6074`). Sealed confirm: Arms A/B/D/E cluster at `0.6953–0.6999` vs frozen Basil `0.6113` and legal-random `0.5039`; `D vs C = +2.15 pp` (`p=0.099`), `D vs E = -0.45 pp` (`p=0.401`). | [phase1b_smoke64.json](receipts/phase1b_smoke64.json), [phase1b_dev_summary.json](receipts/phase1b_dev_summary.json), [phase1b_confirm_final.json](receipts/phase1b_confirm_final.json), [phase1b_dev_v1_diagnostic.json](receipts/phase1b_dev_v1_diagnostic.json) |
| **Step 4: Streamed WeMM-35B-A3B Teacher** | **BLOCKED (Audited)** | Upstream `runtime/gguf/runtime.py` requires POSIX `select.select` on subprocess pipes (incompatible with native Windows `WinError 10038`); WSL2 `llama.cpp` CMake build reached 50% before volume `D:` exhausted (`0.01 GB` free -> ext4 read-only -> `Wsl/Service/E_UNEXPECTED`). Retained 0.9B encoder; zero fabricated metrics; `$0.00` paid fallback. | [step4_wemm35b_teacher.json](receipts/step4_wemm35b_teacher.json) |
| **Phase 2A: Recurrent BPD on Basil-1B** | **COMPLETE (Negative Steering)** | Instrumented all `4` real recurrent loops (`layers 2..6`): strong geometric contraction (`delta_norm: 33.48 -> 7.67 -> 2.42`, `KL: 0.00287 -> 5e-5 -> 4e-5`) and 12×–24× final-loop gradient concentration. Linear rank-16 Loop-2 steering gave `0.0%` (`0/150`) held-out confirm repair across Causal BPD, Shuffled BPD, and PCA (`100.0%` protected retention for Causal BPD vs `99.38%` controls). | [phase2a_bpd_recurrent.json](receipts/phase2a_bpd_recurrent.json) |
| **Phase 2B: Anchored Theta-200M** | **COMPLETE (Negative Tangent)** | Real local `weightspacelabs/theta-200M@1ca50ef01360` anchored `layers.4.attn_out.weight` (`8` windows, `recon_cos=0.7398`, `rel_l2=0.6738`). 16-dir semantic tangent basis captured only `8e-6` of task gradient energy (`grad_delivery_cos=+0.00071`, `tangent_delivery_passed=False`). Matched 64-step adaptation: Theta (16 params), Rank-8 PCA (32,768 params), and Dense LoRA (32,768 params) all reached `0.7031` confirm vs `0.7012` zero-delta. | [phase2b_theta200m.json](receipts/phase2b_theta200m.json) |
| **Phase 2C: DataGoblin Experience Corpus** | **PASS** | Frozen `fused_wemm_s17` generated `256/256` replay-verified train-only episodes (`1,896` verified transitions, `0` rejected, `6` terminal successes + `250` honestly failure-tagged, `mean_step_regret=0.3096`), strict outcome-vs-diagnostic separation, `0` overlap with dev/confirm/PR-01. | [phase2c_datagoblin_experience.json](receipts/phase2c_datagoblin_experience.json), [data_corpus_handoff.json](datagoblin_export/data_corpus_handoff.json) |
| **Phase 3: Portable 3050 Bundle & Smoke** | **PASS (5080 Caveat)** | Exported & hosted `198.78 MiB` (`21` files + `manifest.json`, confirm excluded) at `AlephFunk/ludo-omni-01-3050-bundle@33eba5569988`. Fixed naive-NF4 `adaLN` parity failure (`5.66% -> 97.27%`). 32-step NF4 low-mem smoke on RTX 5080: `1.437 GiB` allocated (`<= 3.2 GiB`), `1.670 GiB` reserved, `1.906 GiB` NVML, `7.728 GiB` host RSS, `zero_base_weight_drift=True`. **Not a physical 3050 hardware result.** | [phase3_bundle_manifest.json](receipts/phase3_bundle_manifest.json), [phase3_lowmem_smoke32.json](receipts/phase3_lowmem_smoke32.json) |

---

## 2. Phase 0: Exact POMDP Replay, Graphical Capture & Prospective Seal

- **Historical Integration Fixture:** Headless Chrome captured `persuasive/pr01/player.html` before and after live user click (`boot_sha256=f54b6be8...`, `after_click_sha256=44ebffc1...`, `pixel_diff=0.0759`, live HUD `"SCORE 3   COST 2   STATE second"`, `nonblank_and_interactive=True`).
- **Fresh Original Benchmark (`player/ludo_omni_player.html` + `src/env_world.py`):** A deterministic 6×6 partially observable tactical gridworld ("Lantern Vault") with two shrines (one hidden blessed, one hidden cursed), dynamic patrolling sentinel, shard crystal, beacon seal, energy budget, counterfactual rule inversion, and an exact dynamic-programming public-information POMDP belief solver (`unrevealed_uniform_50_50` prior before `INSPECT`, exact posterior after reveal).
- **Split Design & Anti-Leakage:** `20` strictly disjoint procedural visual/structural world families (`12` train / `4` dev / `4` confirm × `4` independent roots/family = `80` roots). All `8/8` sampled worlds across train/dev/confirm passed Headless Chrome pixel parity (`zero_hidden_pixel_leak=True`, move delta `0.107–0.227`, blessed-shrine reveal diff `0.062–0.077`, cursed-shrine reveal diff `0.0`).
- **Real Graphical Capture & Seal:** Rendered `5,440` real Chrome PNGs (`4,096` train, `512` dev, `160` dev_pert, `512` confirm, `160` confirm_pert) in `116.92 s` (~49 fps). Confirmation roots and labels were segregated into external custody and sealed cryptographically at commit `3ed5a1ecef3c65e4b1d7913bd01f53d9e355a5f6` (`seal_digest_sha256=67fea350b21c93db828491c0b6e5f11da27d98f4f6f25be7803a65bfafa9dde1`) **before** any model training began.

---

## 3. Phase 1A: Frozen `WeMM-Embedding-Omni-0.9B` Semantic & Spatial Caches

Using `tencent/WeMM-Embedding-Omni-0.9B@aa20360939990e711569a70294d68fe2ddef4094` (Apache-2.0) via its official `WeMMEmbeddingOmniProcessor`:
- **Strict Modality Separation:** Text observations and rendered PNG frames were encoded in completely separate forward passes (`separate_modality_encoding=True`). Raw text was never concatenated into the image-only path.
- **Cached Artifacts:** Both `512`-d (`4.19 MB` per train modality) and `256`-d FP16 Matryoshka vectors plus train-only PCA `(6, 6, 32)` spatial grids extracted from the frozen Qwen3.5 vision backbone in a single pass (`batch_vs_single_max_diff`: `0.001831` text, `0.003418` image).
- **Resource & Unload Verification:** Peak `2.023 GiB` allocated / `2.088 GiB` reserved; post-unload `0.0092 GiB` allocated before player training started.
- **Cross-Modal Retrieval Diagnostics (Dev `N=512`):** `R@1=0.0137`, `R@5=0.0312`, `R@10=0.0703`, `mean_matched_cosine=0.5121` vs `mean_unmatched_cosine=0.5011` (`+0.0110` separation). On `dev_pert` (`N=160`): `R@1=0.0437`, `R@5=0.1125`, `R@10=0.1812` (`0.5033` vs `0.4892`). Note how modest zero-shot WeMM image–text discrimination is on dense 6×6 symbolic tile grids, foreshadowing why frozen pooled semantic vectors gave limited marginal lift at 1 epoch.

---

## 4. Phase 1B: `Rhine-AI/basil-1b` Modality Ablations & Sealed Confirmation

### 4.1 Preserved Negative Diagnostic (v1 Collapse -> v3 Resolution)

An initial v1 architecture (single cold-started `[ACT]` query token, per-tile MLP without 2D spatial conv, unscaled visual prefix projection, uniform `lr=3e-4`, tie-broken hard CE loss) was run across `13` arm-seed combinations on `dev` (`receipts/phase1b_dev_v1_diagnostic.json`). All arms plateaued near legal-random (`0.541–0.586` dev acc, `0.0%` rollout success, negative rollout score `-1.81`). Root-cause inspection revealed a **430× DC representation collapse**: the unscaled visual prefix entered Basil-1B at `std=0.438` versus Basil's native `tok_embeddings std=0.1223`, collapsing output variance (`final_query std=10.63`, `batch_std=0.014`).

The v3 architecture (`src/basil_player.py`) resolved the collapse without touching confirmation data:
1. Exact `0.122` RMS LayerNorm scaling on all visual/semantic prefix tokens + zero-bias output projections.
2. Per-board spatial contrast standardization + 3-layer `3×3` Conv2d visual stem (`6×6` receptive field).
3. `SequenceAttentionPool + mean_pool` over all valid tokens + unbiased public-POMDP soft `Q-KL` and acceptable-set NLL loss (removing `UP` tie-break bias).
4. Pre-training `smoke64` passed cleanly: `peak_alloc=2.646 GiB`, `zero_base_weight_drift=True`, `reload_max_abs_diff=0.0`.

### 4.2 Matched-Budget Scorecard (256 Optimizer Steps, Batch 16, Seeds 17 / 29 / 41)

**Development Split (`512` transitions, `160` perturbations, `32` closed-loop episodes, `16` dev roots):**

| Arm | Trainable Params | Dev Acc (Mean ± Std) | Matched / Comp-Vis | Dev Regret | Unmasked Invalid | Pert Acc | Rollout Succ | Rollout Score | Peak Alloc (GiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `F: Legal Random` | 0 | 0.5391 | 0.5234 / 0.5443 | 0.3965 | 0.0000 | 0.5000 | 0.00% | -0.13 | — |
| `F: Frozen Basil-1B` | 0 | 0.5781 | 0.5625 / 0.5833 | 0.3625 | 0.7832 | 0.5875 | 0.00% | -0.75 | — |
| `A: text_only` | 4,501,768 | 0.5775 ± 0.0033 | 0.6146 / 0.5651 | 0.3541 | 0.1647 | 0.4958 | 0.00% | +0.41 | 2.550 |
| `B: image_only` | 8,046,840 | 0.5729 ± 0.0009 | 0.6120 / 0.5599 | 0.3575 | 0.8066 | 0.5000 | 0.00% | +0.52 | 2.509 |
| `C: fused_spatial` | 8,046,840 | 0.5709 ± 0.0203 | 0.6120 / 0.5573 | 0.3621 | 0.2246 | 0.5146 | 0.00% | +0.38 | 2.802 |
| **`D: fused_wemm` (Dev Champ)** | **14,343,929** | **0.5814 ± 0.0201** | **0.6250 / 0.5668** | **0.3509** | **0.4017** | **0.5104** | **0.00%** | **+0.63** | **2.921** |
| `E: fused_wemm_shuffled` | 14,343,929 | 0.5742 ± 0.0000 | 0.6146 / 0.5608 | 0.3557 | 0.1771 | 0.5000 | 0.00% | +0.46 | 2.920 |
| `F: Scripted Heuristic` | 0 | 0.8359 | 0.8047 / 0.8464 | 0.1245 | 0.0000 | 0.8688 | 12.50% | +4.72 | — |
| `F: Public-POMDP Ceiling` | 0 | 1.0000 | 1.0000 / 1.0000 | 0.0000 | 0.0000 | 1.0000 | 37.50% | +7.75 | — |

Dev-selected incumbent frozen prior to confirmation: **`fused_wemm_s17`** (`dev_acc=0.6074`, `regret=0.3302`, `rollout_score=+1.25`, `pert_acc=0.5500`, `adapter_sha256=94896994...`).

**Untouched Sealed Confirmation Split (`512` transitions, `160` perturbations, `32` closed-loop episodes, `16` unseen confirm roots; seal `67fea350...` verified):**

| Arm | Confirm Acc (Mean ± Std) | Matched / Comp-Vis | Confirm Regret | Unmasked Invalid | Pert Acc | Rollout Succ | Rollout Score |
|---|---:|---:|---:|---:|---:|---:|---:|
| `F: Legal Random` | 0.5039 | 0.5547 / 0.4870 | 0.4183 | 0.0000 | 0.5125 | 0.00% | +0.06 |
| `F: Frozen Basil-1B` | 0.6113 | 0.5469 / 0.6328 | 0.3154 | 0.7773 | 0.6125 | 0.00% | -0.50 |
| `A: text_only` | 0.6973 ± 0.0048 | 0.7031 / 0.6953 | 0.2574 | 0.1510 | 0.7334 | 6.25% | +1.24 |
| `B: image_only` | 0.6986 ± 0.0009 | 0.7083 / 0.6953 | 0.2546 | 0.7734 | 0.7417 | 6.25% | +1.42 |
| `C: fused_spatial` | 0.6738 ± 0.0139 | 0.6797 / 0.6719 | 0.2700 | 0.2253 | 0.7000 | 0.00% | +0.85 |
| `D: fused_wemm` (champ `s17=0.7031`) | 0.6953 ± 0.0064 | 0.7031 / 0.6927 | 0.2567 | 0.3828 | 0.7291 | 4.17% | +0.80 |
| `E: fused_wemm_shuffled` | 0.6999 ± 0.0037 | 0.7057 / 0.6979 | 0.2526 | 0.1621 | 0.7417 | 4.17% | +1.14 |
| `F: Scripted Heuristic` | 0.8711 | 0.8516 / 0.8776 | 0.0884 | 0.0000 | 0.8875 | 18.75% | +6.34 |
| `F: Public-POMDP Ceiling` | 1.0000 | 1.0000 / 1.0000 | 0.0000 | 0.0000 | 1.0000 | 43.75% | +8.97 |

![Modality Ablations](reports/figures/fig1_modality_ablations.png)

### 4.3 Paired Clustered Confidence Intervals (Sealed Confirmation)

| Comparison | Root-Clustered ΔAcc (16 roots, 95% CI) | Root `p` | Family-Clustered ΔAcc (4 fams, 95% CI) | Root-Clustered ΔRegret | Root-Clustered ΔRollout Score |
|---|---:|---:|---:|---:|---:|
| `D (fused_wemm) − C (fused_spatial)` | `+0.0215 [-0.0020, +0.0443]` | 0.0988 | `+0.0215 [+0.0091, +0.0338]` | `-0.0133` | `-0.0521` |
| `D (fused_wemm) − E (shuffled_wemm)` | `-0.0045 [-0.0137, +0.0033]` | 0.4012 | `-0.0046 [-0.0189, +0.0039]` | `+0.0041` | `-0.3333` |
| `D (fused_wemm) − A (text_only)` | `-0.0019 [-0.0104, +0.0059]` | 0.7696 | `-0.0020 [-0.0123, +0.0065]` | `-0.0006` | `-0.4375` |
| `D (fused_wemm) − B (image_only)` | `-0.0032 [-0.0104, +0.0033]` | 0.4926 | `-0.0033 [-0.0124, +0.0052]` | `+0.0021` | `-0.6146` |
| `C (fused_spatial) − A (text_only)` | `-0.0234 [-0.0449, -0.0019]` | 0.0558 | `-0.0234 [-0.0338, -0.0130]` | `+0.0126` | `-0.3854` |

### 4.4 Perturbation Suite Breakdown (Sealed Confirmation, `N=160`)

![Perturbation Suite](reports/figures/fig2_perturbations.png)

Across all five perturbation types, `distractor` was the hardest shift (`0.635–0.646`, `0.91–0.94×` clean), while `sprite_recolor` (`0.750–0.781`) and `layout_perturbation` (`0.719–0.813`) remained strong because per-board contrast normalization removed palette shift. Notice also that `B: image_only` suffered `77.3%` unmasked-invalid action rate versus `15.1%` for `A: text_only`, showing that text carries explicit legal-action syntax while the spatial CNN stem carries board geometry — yet at 256 steps (1 epoch over 4,096 transitions), adding the 37 visual prefix tokens without longer multimodal co-training (`C`) slightly hurt optimization speed relative to `A`, whereas WeMM conditioning (`D`) recovered `+2.15 pp` over `C` without exceeding the matched-capacity control `E`. Longer multi-epoch continuation (`512–1024` steps) on the RTX 3050 directly tests whether multimodal fusion separates from `A` and `E` once the visual prefix converges.

---

## 5. Step 4: Streamed `WeMM-Embedding-Omni-35B-A3B-GGUF` Offline Teacher Audit

Audited `tencent/WeMM-Embedding-Omni-35B-A3B-GGUF@a7daa616338da5fa5f5d55b1e5e798deb6948084` (`23.26 GB` Q4_K_M language GGUF + `3.03 GB` frontend = `26.29 GB` total footprint; note 3B active MoE parameters do **not** imply 3B resident RAM) and upstream `Tencent/WeMM-Embedding@845ddf6d/runtime/gguf`:
1. **Windows OS Incompatibility:** Upstream `runtime/gguf/runtime.py` (`GGUFEmbedder._expect()`) calls POSIX `select.select([self._worker.stdout], ...)` on subprocess pipes, which fails on native Windows (`WinError 10038`) and requires Linux/WSL2.
2. **WSL2 Build Blocker:** Compiling `wemm-gguf-embed` against the pinned `llama.cpp@88aaf325a7026ac1127d0897394b0a3d6413dc2a` inside WSL2 Ubuntu-24.04 compiled `ggml-base`, `ggml-cpu`, and `ggml` cleanly to 50% before host volume `D:` (hosting `ext4.vhdx`) exhausted to `0.01 GB` free, remounting Linux ext4 read-only and terminating WSL2 (`Wsl/Service/E_UNEXPECTED`).
3. **Protocol Compliance:** Recorded honestly in [step4_wemm35b_teacher.json](receipts/step4_wemm35b_teacher.json) (`runtime_verified=false`, `inference_completed=false`), retained `WeMM-0.9B` as active encoder, zero fabricated 35B teacher metrics, zero paid API fallback.

---

## 6. Phase 2A & 2B: Recurrent BPD & Anchored `Theta-200M` Weight Adaptation

![Phase 2 BPD and Theta](reports/figures/fig3_bpd_and_theta.png)

### 6.1 Phase 2A: Basil-1B 4-Loop Recurrent Dynamics & Causal BPD vs Controls

Instrumenting the frozen dev champion (`fused_wemm_s17`) across all `4` real recurrent iterations (`loop_layers=[2,3,4,5,6]`):
- **Rapid Contraction Across Loops:** State update norms contract geometrically by `~4.4×` per loop (`train`: `33.74 -> 7.62 -> 2.43`; `dev`: `33.48 -> 7.67 -> 2.42`; `confirm`: `33.49 -> 7.63 -> 2.40`), and inter-loop policy KL drops by two orders of magnitude after Loop 1 (`confirm KL`: `0.00468 -> 0.00008 -> 0.00005`).
- **Gradient Concentration:** Per-loop gradient energy concentrates `12×–24×` on the final loop `r=3` (`train`: `[1e-6, 1e-6, 2e-6, 2.4e-5]`; `dev`: `[1e-6, 1e-6, 2e-6, 1.6e-5]`). Dev accuracy improves monotonically across loops (`0.5918 -> 0.5996 -> 0.6016 -> 0.6055`, `+1.37 pp`), while confirm accuracy moves `0.7051 -> 0.7031 -> 0.7031 -> 0.7070`.
- **Rank-16 Linear Intervention at Loop 2 (Fit on Train, `alpha` Selected on Dev, Evaluated Once on Sealed Confirm):**

| Method (`rank=16`, `loop=2`) | Dev Selected `α` | Dev Repair / ΔAcc | Confirm Repair (`n=150` errors) | Confirm Protected Retention | Confirm Clean Corruption | Confirm ΔAcc | Latency (ms/ex) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline (`α=0`) | 0.00 | 0.005 / +0.0019 | 0.0000 (`0/150`) | 0.9938 | 0.0055 | -0.0039 | 16.01 |
| **Causal BPD** | 0.25 | 0.005 / +0.0019 | **0.0000 (`0/150`)** | **1.0000** | **0.0028** | -0.0019 | 15.92 |
| Shuffled BPD | 0.25 | 0.005 / +0.0019 | 0.0000 (`0/150`) | 0.9938 | 0.0028 | -0.0019 | 17.62 |
| Rank-Matched PCA | 2.00 | 0.010 / +0.0039 | 0.0000 (`0/150`) | 0.9938 | 0.0055 | -0.0039 | 16.38 |

**Mechanistic Finding (Negative Steering Result):** Linear Loop-2 steering fails to repair held-out confirm errors (`0/150`) across all three subspaces because Basil-1B's recurrent block is strongly contractive (`KL(p_2 || p_3) = 5e-5`), absorbing rank-16 linear perturbations before the tail decoder. Causal BPD's orthogonalization against protected base-rule states successfully achieved `100.0%` protected retention (vs `99.38%` for controls), but actionable repair will require intervening at Loop 3 / tail layers or training recurrent write-gate adapters.

### 6.2 Phase 2B: Anchored `weightspacelabs/theta-200M` vs Rank-8 PCA & Dense LoRA

Testing real local `weightspacelabs/theta-200M@1ca50ef01360affdefa2f704371f9d51ba7291d8` anchored on Basil-1B's recurrent `backbone.layers.4.attn_out.weight` (`2048×2048`, `8` native 2048-token windows):
- **Anchor Fidelity:** `wall=36.40 s`, `recon_cosine=0.7398`, `recon_rel_l2=0.6738`.
- **Tangent-Space Delivery Check (Honest Negative Result):** Probing `K=16` orthonormal directions from the train WeMM semantic subspace produced nontrivial weight perturbations (`tangent_mean_norm=15.242`), **but** captured only **`8e-6` (`0.0008%`)** of true task gradient energy and **`7e-6` (`0.0007%`)** of champion LoRA delta energy, with zero-shot semantic bridge gradient cosine **`+0.00071`** (`tangent_delivery_passed=False`).
- **Matched 64-Step Adaptation on `backbone.layers.4.attn_out.weight` (Starting from Zero Layer-4 LoRA):**

| Method (64 Optimizer Steps) | Trainable Params | Grad Alignment Cos | Dev Acc / Regret | Confirm Acc / Regret |
|---|---:|---:|---:|---:|
| Zero-Delta Start | 0 | — | 0.5996 / 0.3363 | 0.7012 / 0.2530 |
| **Anchored Theta-200M (16 tangents)** | **16** | +0.00088 | **0.6074 / 0.3302** | **0.7031 / 0.2520** |
| Rank-8 PCA Subspace (`U8 A + B V8`) | 32,768 | +0.00102 | 0.5957 / 0.3402 | 0.7031 / 0.2500 |
| Rank-8 Dense LoRA (`B @ A`) | 32,768 | +0.00030 | 0.5957 / 0.3421 | 0.7031 / 0.2499 |

While optimizing 16 scalar coefficients over Theta's anchored tangents prevented dev overfitting (`0.6074` vs `0.5957` for 32K-param PCA/LoRA) and matched confirm (`0.7031`), the near-zero tangent energy coverage (`8e-6`) proves that off-the-shelf `theta-200M` description conditioning does **not** zero-shot align with game-policy task gradients on Basil-1B.

---

## 7. Phase 2C: First-Party Verified DataGoblin Experience Export

Using the frozen dev champion (`fused_wemm_s17`, `adapter_sha256=94896994...`), we rolled out `256` independent train-only episodes across fresh train-family seeds (`seed_idx=100..355`, disjoint from training roots `1..4` and all eval families):
- **Replay Verification:** `256/256` episodes (`1,896` transitions) passed independent deterministic `step_engine` replay (`0` transitions rejected).
- **Honest Failure Tagging & Separation:** `6` terminal successes (`2.34%`) and `250` failure episodes honestly tagged (`unsealed_or_no_shard`, `nonpositive_score`, `sentinel_collision`, `cursed_shrine_opened`) with `mean_step_regret=0.3096`. Every transition strictly separates `verified_outcome` (exact simulator reward, event, exact POMDP acceptable set, regret) from `model_diagnostics` (raw logits, entropy, unmasked legality, retrospective rationale).
- **Split Isolation & Corpus Manifest:** `0` dev root overlap, `0` confirm root overlap, `0` eval family overlap, `0` historical PR-01 overlap. Exported `DataCorpusHandoff/v1` shard [ludo_omni_01_experience_train.jsonl](datagoblin_export/ludo_omni_01_experience_train.jsonl) (`2,134,771` bytes, `sha256=d96e2b68c23d529077394f9064ee7e1b82bd8db8b64ead2f429bd53c178f8ed5`).

---

## 8. Phase 3: Portable RTX 3050 4 GiB Bundle & Low-Memory Smoke

![VRAM Profile](reports/figures/fig4_vram_profile.png)

### 8.1 Portable Bundle Manifest (`198.78 MiB`, Confirm Labels Excluded)

- **Hosted Repository (Pinned):** `https://huggingface.co/AlephFunk/ludo-omni-01-3050-bundle/tree/33eba5569988aa92711a92a23e65825448d9ecee`
- **Contents (`21` files + `manifest.json`):** `adapter.safetensors` (`54.73 MiB`), `trainer_state.pt` (`109.57 MiB` exact AdamW/RNG state), `train`/`dev`/`dev_pert` FP16 memmaps (`spatial_tile_fp16.npy`, `wemm_vis_grid_6x6x32_fp16.npy`, `wemm_image_512_fp16.npy`, `wemm_text_512_fp16.npy`), `transitions.jsonl`, `worlds_dev.json`, `dependencies_lock.json`, and `confirmation_seal_checksums_only.json` (confirm worlds & labels strictly excluded).

### 8.2 Critical Recurrent 4-Bit Quantization Discovery & 32-Step Low-Memory Smoke

> **Hardware Caveat:** Executed on local **RTX 5080 16 GiB** under the 4-bit NF4 low-memory configuration (`microbatch=1`, `grad_accum=2`, `gradient_checkpointing=True`, `FP16 + GradScaler`). This validates configuration feasibility, numerical parity, and VRAM ceiling only — it is **NOT** a physical RTX 3050 4 GiB hardware benchmark.

| Low-Memory Profile | Dev Acc (BF16 Ref `0.6074`) | Masked Action Agreement vs BF16 | Mean Logit Abs Diff | Peak Allocated VRAM | Peak Reserved / NVML |
|---|---:|---:|---:|---:|---:|
| Naive All-NF4 (quantizing `adaLN` + `loop_write`) | 0.5117 | **0.0566 (FAIL)** | 0.7350 | 1.398 GiB | 1.619 / 1.855 GiB |
| **Fixed NF4 (FP16 `adaLN_modulation` & `loop_write.proj`)** | **0.5957** | **0.9727 (PASS)** | **0.0178** | **1.437 GiB** | **1.670 / 1.906 GiB** |
| INT8 (`Linear8bitLt`, FP16 `adaLN` & `loop_write`, diag) | 0.6113 | 0.9902 | 0.0056 | 1.596 GiB | — |

- **32-Step Smoke Verification (`receipts/phase3_lowmem_smoke32.json`):** Restored exact bundle optimizer/RNG state, ran `32` finite nonzero optimizer steps (`0` FP16 GradScaler overflow skips at `init_scale=256.0`, `59.19 s`, `0.54 steps/s`), verified `zero_base_weight_drift=True`, `peak_vram_allocated_gib=1.437 <= 3.2 GiB`, `nvml_memory_used_gib=1.906`, and `host_rss_gib=7.728`. Note: a 32-step microbatch-1 continuation at constant `lr=1e-4/3e-4` drifted slightly on dev (`0.5957 -> 0.5820`); on the RTX 3050, use `grad_accum=16` (matching effective batch `16`) and cosine LR decay for multi-epoch continuation.

---

## 9. Resource Accounting & Preserved Negative Results

- **Total Paid API Calls / Spend:** `0` calls / **`$0.00`**.
- **GPU Scheduling:** All GPU jobs executed under `vramorama` leases on RTX 5080 Laptop (`16,003 MiB`), peaking at `2.921 GiB` allocated across all BF16 training arms (`<< 14 GiB` ceiling) and `1.437 GiB` allocated in the 4-bit 3050 smoke (`<< 3.2 GiB` ceiling). Note: Phase 1B `host_rss_gib` logged `0.0` due to a 64-bit Windows `ctypes` HANDLE typing bug in `_rss_gib()` (fixed before Phase 3, which measured `7.728 GiB`).
- **Complete Ledger of Negative / Null Findings Preserved:**
  1. **v1 Unscaled Visual Prefix DC Collapse:** Unmatched prefix RMS (`0.438` vs `0.1223`) stalled all 13 v1 runs near random (`0.54–0.586`); fixed in v3.
  2. **1-Epoch Multimodal Fusion Parity on Confirm:** At 256 steps, `D: fused_wemm` (`0.6953`) recovered `+2.15 pp` over `C: fused_spatial` (`0.6738`) but did not beat `E: shuffled_wemm` (`0.6999`, `p=0.401`) or `A: text_only` (`0.6973`, `p=0.770`), resulting in a **Pilot / Redesign** verdict.
  3. **Step 4 WeMM-35B-A3B Host Blocker:** POSIX pipe incompatibility on Windows + `D:` `0.01 GB` WSL2 exhaustion mid-compilation.
  4. **Phase 2A Loop-2 Linear BPD Steering:** `0/150` held-out confirm repairs due to strong Loop-3 contraction (`KL=5e-5`, `12×–24×` final-loop gradient concentration).
  5. **Phase 2B Zero-Shot Theta-200M Tangent Delivery:** Only `8e-6` task gradient energy captured (`grad_delivery_cos=+0.00071`).
  6. **Naive 4-Bit Quantization of Recurrent AdaLN Layers:** Quantizing `adaLN_modulation` and `loop_write.proj` collapsed NF4-vs-BF16 agreement to `5.66%`; keeping those two layers in FP16 restored `97.27%` agreement at `+39 MiB` VRAM.
