# LUDO-OMNI-01 — Multimodal Player Bootstrap (RTX 5080 → Portable RTX 3050 Continuation)

Self-contained implementation, receipts, plots, DataGoblin first-party experience corpus, and portable RTX 3050 4 GiB continuation manifest for the preregistered **LUDO-OMNI-01** protocol ([PROTOCOL.md](PROTOCOL.md)).

- **Full Campaign Report:** [REPORT.md](REPORT.md)
- **Preregistered Protocol:** [PROTOCOL.md](PROTOCOL.md)
- **Portable RTX 3050 4 GiB Bundle (198.78 MiB, Hosted on Hugging Face):**
  - Repository tree (pinned): `https://huggingface.co/AlephFunk/ludo-omni-01-3050-bundle/tree/33eba5569988aa92711a92a23e65825448d9ecee`
  - Raw manifest: `https://huggingface.co/AlephFunk/ludo-omni-01-3050-bundle/resolve/33eba5569988aa92711a92a23e65825448d9ecee/manifest.json`
- **External API Spend:** `$0.00` (100% local open-weight models and first-party procedural synthetic worlds).

## Pinned Model & Code Revisions

| Component | Repository / Model ID | Pinned Revision | License |
|---|---|---|---|
| Player Backbone (~1B recurrent) | `Rhine-AI/basil-1b` | `4a6f256d268118832c62fa6e27aa2df9c3d3bd75` | Apache-2.0 |
| Frozen Semantic Encoder | `tencent/WeMM-Embedding-Omni-0.9B` | `aa20360939990e711569a70294d68fe2ddef4094` | Apache-2.0 |
| Optional 35B Teacher (Audited / Host-Blocked) | `tencent/WeMM-Embedding-Omni-35B-A3B-GGUF` | `a7daa616338da5fa5f5d55b1e5e798deb6948084` | Apache-2.0 |
| Anchored Weight-Space Decoder | `weightspacelabs/theta-200M` | `1ca50ef01360affdefa2f704371f9d51ba7291d8` | Open weights |
| Portable 3050 Continuation Bundle | `AlephFunk/ludo-omni-01-3050-bundle` | `33eba5569988aa92711a92a23e65825448d9ecee` | Apache-2.0 |
| Confirmation Seal Digest (SHA-256) | `receipts/confirmation_seal.json` | `67fea350b21c93db828491c0b6e5f11da27d98f4f6f25be7803a65bfafa9dde1` | Confirm labels excluded |

## Repository Layout

```text
research/ludo-omni-01/
├── PROTOCOL.md                     # Preregistered protocol (pinned pre-training)
├── README.md                       # Reproduction & RTX 3050 continuation guide
├── REPORT.md                       # Full empirical report, CIs, negative results & blockers
├── player/
│   └── ludo_omni_player.html       # Deterministic real HTML5 Canvas graphical game client
├── src/
│   ├── env_world.py                # Exact POMDP simulator, 20 disjoint world families, belief solver
│   ├── renderer.py                 # Headless Chrome pixel capture, engine-vs-pixel parity, tile features
│   ├── dataset_builder.py          # Phase 0 dataset generation & prospective confirmation sealing
│   ├── wemm_encoder.py             # Phase 1A frozen WeMM-0.9B separate text/image & spatial PCA cache
│   ├── basil_backbone.py           # Exact Rhine-AI/basil-1b 4-loop recurrent transformer + hooks
│   ├── basil_player.py             # Portable LoRA + RMS-matched multimodal prefix + 4-bit NF4 profile
│   ├── eval_metrics.py             # Transition metrics, closed-loop rollouts, root/family cluster CIs
│   ├── train_eval.py               # Phase 1B smoke64, 5-arm x 3-seed ablations, Arm F, sealed confirm
│   ├── wemm35b_teacher.py          # Step 4 WeMM-35B-A3B offline teacher harness (Linux/WSL2)
│   ├── bpd_theta.py                # Phase 2A recurrent BPD vs shuffled/PCA & Phase 2B anchored Theta-200M
│   ├── experience_export.py        # Phase 2C 256-episode replay-verified DataGoblin experience generator
│   ├── bundle_3050.py              # Phase 3 portable 3050 bundle exporter, verifier & 32-step NF4 smoke
│   └── make_plots.py               # Reproducible figure generator directly from receipts/
├── datagoblin_export/
│   ├── data_corpus_handoff.json    # DataCorpusHandoff/v1 manifest (0 eval overlap)
│   └── ludo_omni_01_experience_train.jsonl  # 256 replay-verified train-only episodes (1,896 transitions)
├── receipts/                       # All Phase 0, 1A, 1B, Step 4, 2A, 2B, 2C, 3 JSON receipts & PNG proofs
├── reports/figures/                # Generated publication figures (fig1..fig4)
└── tests/
    └── test_ludo_omni_01.py        # CPU-only unit, POMDP parity, receipt, DataGoblin & leak-audit CI suite
```

## Quick Verification (CPU-Only CI)

From the repository root:

```bash
pytest -v tests research/ludo-omni-01/tests/test_ludo_omni_01.py
```

## Resuming on an RTX 3050 4 GiB Machine

1. **Clone at the verified commit SHA** and install the locked dependencies (`torch`, `transformers`, `safetensors`, `bitsandbytes`, `tokenizers`, `numpy`, `scipy`, `pillow`, `huggingface_hub`, `pytest`).
2. **Download the pinned base player and portable 3050 bundle** (no WeMM encoder or 35B teacher required on the 3050):

```bash
python -c "
from huggingface_hub import snapshot_download
snapshot_download('Rhine-AI/basil-1b', revision='4a6f256d268118832c62fa6e27aa2df9c3d3bd75', local_dir='./models/basil-1b')
snapshot_download('AlephFunk/ludo-omni-01-3050-bundle', revision='33eba5569988aa92711a92a23e65825448d9ecee', local_dir='./bundle_3050')
"
```

3. **Verify every SHA-256 checksum before touching the GPU:**

```bash
PYTHONPATH=research/ludo-omni-01 python -m src.bundle_3050 \
  --mode verify_bundle \
  --bundle-dir ./bundle_3050
```

4. **Run the 32-step 4-bit NF4 low-memory continuation smoke test** (microbatch `1`, grad accumulation `2`, gradient checkpointing `True`, FP16 + GradScaler, `adaLN_modulation` and `loop_write.proj` preserved in FP16):

```bash
PYTHONPATH=research/ludo-omni-01 python -m src.bundle_3050 \
  --mode smoke32_lowmem \
  --basil-dir ./models/basil-1b \
  --bundle-dir ./bundle_3050 \
  --receipts-dir ./receipts_3050 \
  --device cuda
```

> **Critical Recurrent Quantization Note:** Do **not** quantize Basil-1B's `adaLN_modulation` or `loop_write.proj` layers to 4-bit NF4. Doing so compounds modulation noise across the 4 recurrent loops and collapses BF16 action agreement from `97.27%` down to `5.66%`. Keeping those two layers in FP16 (implemented in `src/basil_player.py`) achieves `97.27%` masked action agreement (`mean_logit_abs_diff = 0.0178`) at `1.437 GiB` peak allocated VRAM (`1.906 GiB` NVML).

## End-to-End 5080 Reproduction Commands

```bash
# Phase 0: Real Chrome rendering, engine-vs-pixel parity, and confirmation seal
PYTHONPATH=research/ludo-omni-01 python -m src.dataset_builder \
  --work-dir ./work_lo01 --receipts-dir research/ludo-omni-01/receipts \
  --custody-file ./confirm_custody.json --pr01-html persuasive/pr01/player.html

# Phase 1A: Frozen WeMM-Embedding-Omni-0.9B separate text/image caches + train-only vision spatial PCA
PYTHONPATH=research/ludo-omni-01 python -m src.wemm_encoder \
  --model-dir ./models/wemm-omni-0.9b --work-dir ./work_lo01 \
  --receipts-dir research/ludo-omni-01/receipts --device cuda --batch-size 8

# Phase 1B: Smoke-64 -> 5-arm x 3-seed matched ablations -> One untouched sealed confirmation readout
PYTHONPATH=research/ludo-omni-01 python -m src.train_eval --mode smoke64 \
  --basil-dir ./models/basil-1b --work-dir ./work_lo01 --receipts-dir research/ludo-omni-01/receipts
PYTHONPATH=research/ludo-omni-01 python -m src.train_eval --mode train_dev \
  --basil-dir ./models/basil-1b --work-dir ./work_lo01 --receipts-dir research/ludo-omni-01/receipts
PYTHONPATH=research/ludo-omni-01 python -m src.train_eval --mode confirm_sealed \
  --basil-dir ./models/basil-1b --work-dir ./work_lo01 --receipts-dir research/ludo-omni-01/receipts

# Phase 2A/2B: Recurrent BPD vs Shuffled/PCA & Anchored Theta-200M vs PCA/LoRA
PYTHONPATH=research/ludo-omni-01 python -m src.bpd_theta \
  --basil-dir ./models/basil-1b --theta-ckpt-dir ./models/theta-200M \
  --theta-src-dir ./theta-upstream/src --work-dir ./work_lo01 \
  --receipts-dir research/ludo-omni-01/receipts

# Phase 2C: First-party replay-verified 256-episode DataGoblin experience corpus
PYTHONPATH=research/ludo-omni-01 python -m src.experience_export \
  --basil-dir ./models/basil-1b --work-dir ./work_lo01 \
  --receipts-dir research/ludo-omni-01/receipts \
  --export-dir research/ludo-omni-01/datagoblin_export --episodes 256

# Phase 3: Portable 3050 bundle export & 32-step low-memory smoke + plots
PYTHONPATH=research/ludo-omni-01 python -m src.bundle_3050 --mode export_and_smoke \
  --basil-dir ./models/basil-1b --work-dir ./work_lo01 --bundle-dir ./work_lo01/bundle_3050 \
  --receipts-dir research/ludo-omni-01/receipts
PYTHONPATH=research/ludo-omni-01 python -m src.make_plots \
  --receipts-dir research/ludo-omni-01/receipts --figures-dir research/ludo-omni-01/reports/figures
```
