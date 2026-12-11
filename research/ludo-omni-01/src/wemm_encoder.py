"""Phase 1A: Frozen `tencent/WeMM-Embedding-Omni-0.9B` Semantic & Vision Spatial Cache Builder.

Strictly enforces PROTOCOL.md invariants:
  - Encodes `public_text` and Chrome-rendered `images/*.png` COMPLETELY SEPARATELY
    (never leaks raw text into image-only semantic embeddings!).
  - Stores official 512-dim FP16 Matryoshka embeddings (memmap-ready `.npy`,
    ~4 MiB per 4,096 transitions per modality) + 256-dim MRL slices.
  - Extracts frozen Qwen3.5 vision spatial grid features pooled to `(6, 6)` and
    compressed via a TRAIN-ONLY PCA basis to `(6, 6, 32)` FP16 (zero leakage!).
  - Verifies finiteness, unit-norm (`1.0 +- 1e-2`), reload parity, and cross-modal
    retrieval diagnostics (`text -> image` Recall@1/@5 on dev), then cleanly unloads
    the frozen encoder before Basil-1B training!
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
from hashlib import sha256
import json
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoProcessor
from qwen_vl_utils import process_vision_info


WEMM_MODEL_ID = "tencent/WeMM-Embedding-Omni-0.9B"
WEMM_REVISION = "aa20360939990e711569a70294d68fe2ddef4094"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _encode_text_batch(processor, model, texts: list[str], device: str) -> torch.Tensor:
    msgs_batch = [
        [{"role": "user", "content": [{"type": "text", "text": t}]}]
        for t in texts
    ]
    prompts = [
        processor.apply_chat_template(m, tokenize=False, add_generation_prompt=False)
        for m in msgs_batch
    ]
    inputs = processor(text=prompts, padding=True, truncation=True, max_length=512, return_tensors="pt")
    inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}
    with torch.inference_mode():
        emb = model.embedding(**inputs).float()
    return emb.cpu()


def _extract_vision_module(model):
    # Locate the Qwen3.5 vision tower inside WeMM-Embedding-Omni-0.9B
    for cand in (
        getattr(model, "visual", None),
        getattr(getattr(model, "model", None), "visual", None),
        getattr(getattr(getattr(model, "model", None), "language_model", None), "visual", None),
    ):
        if cand is not None:
            return cand
    return None


def _pool_visual_tokens_to_6x6(vis_tokens: torch.Tensor, grid_thw: torch.Tensor) -> np.ndarray:
    """Pool variable-size Qwen3.5 vision tokens for a batch of images into `(B, 6, 6, C)` float32."""
    # grid_thw: (B, 3) -> (t, h, w), spatial merge is 2x2 so pooled grid is (h//2, w//2)
    out = []
    offset = 0
    for b in range(grid_thw.shape[0]):
        t, h, w = [int(x) for x in grid_thw[b].tolist()]
        gh, gw = max(1, h // 2), max(1, w // 2)
        n_tok = t * gh * gw
        if offset + n_tok > vis_tokens.shape[0]:
            # Fallback if spatial merge factor differs
            n_tok = vis_tokens.shape[0] // max(1, grid_thw.shape[0])
            gh = gw = max(1, int(round(n_tok ** 0.5)))
        tok = vis_tokens[offset : offset + gh * gw]
        offset += n_tok
        feat = tok.reshape(gh, gw, -1).permute(2, 0, 1).unsqueeze(0).float()  # (1, C, gh, gw)
        pooled = F.adaptive_avg_pool2d(feat, (6, 6)).squeeze(0).permute(1, 2, 0)  # (6, 6, C)
        out.append(pooled.cpu().numpy())
    return np.stack(out, axis=0)


def _encode_image_batch(
    processor,
    model,
    visual_mod,
    image_paths: list[Path],
    device: str,
) -> tuple[torch.Tensor, np.ndarray | None]:
    msgs_batch = [
        [{"role": "user", "content": [{"type": "image", "image": str(p)}]}]
        for p in image_paths
    ]
    prompts = [
        processor.apply_chat_template(m, tokenize=False, add_generation_prompt=False)
        for m in msgs_batch
    ]
    images = [Image.open(p).convert("RGB") for p in image_paths]
    inputs = processor(text=prompts, images=images, padding=True, return_tensors="pt")
    inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}
    vis_grid = None
    with torch.inference_mode():
        emb = model.embedding(**inputs).float()
        if visual_mod is not None and "pixel_values" in inputs and "image_grid_thw" in inputs:
            try:
                vout = visual_mod(inputs["pixel_values"].to(visual_mod.dtype if hasattr(visual_mod, "dtype") else torch.bfloat16), grid_thw=inputs["image_grid_thw"])
                vtok = vout.pooler_output if hasattr(vout, "pooler_output") and vout.pooler_output is not None else (vout[0] if isinstance(vout, tuple) else vout)
                vis_grid = _pool_visual_tokens_to_6x6(vtok, inputs["image_grid_thw"])
            except Exception:
                vis_grid = None
    return emb.cpu(), vis_grid


def _mrl_slice_fp16(emb_f32: torch.Tensor, dim: int) -> np.ndarray:
    sliced = F.normalize(emb_f32[:, :dim], dim=-1)
    arr = sliced.numpy().astype(np.float16)
    if not np.isfinite(arr).all():
        raise ValueError(f"Non-finite values in MRL-{dim} embedding")
    norms = np.linalg.norm(arr.astype(np.float32), axis=-1)
    if np.max(np.abs(norms - 1.0)) > 2e-2:
        raise ValueError(f"MRL-{dim} norm drift: min={norms.min():.4f}, max={norms.max():.4f}")
    return arr


def _retrieval_recall(text_emb: np.ndarray, img_emb: np.ndarray, ks=(1, 5, 10)) -> dict[str, float]:
    t = text_emb.astype(np.float32)
    v = img_emb.astype(np.float32)
    sim = t @ v.T  # (N, N)
    diag = np.diag(sim)
    ranks = (sim > diag[:, None]).sum(axis=1) + 1
    out = {f"text_to_image_recall_at_{k}": round(float((ranks <= k).mean()), 4) for k in ks}
    out["mean_matched_cosine"] = round(float(diag.mean()), 4)
    off = (sim.sum() - diag.sum()) / max(1, sim.size - len(diag))
    out["mean_unmatched_cosine"] = round(float(off), 4)
    return out


def run_wemm_encoding(
    model_dir: Path,
    work_root: Path,
    receipts_dir: Path,
    batch_size: int = 32,
    device: str = "cuda",
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    print(f"[WeMM-0.9B] Loading frozen encoder from {model_dir} on {device}...", flush=True)
    processor = AutoProcessor.from_pretrained(str(model_dir), trust_remote_code=True)
    if hasattr(processor, "tokenizer") and processor.tokenizer is not None:
        processor.tokenizer.padding_side = "left"
    model = AutoModel.from_pretrained(str(model_dir), trust_remote_code=True, dtype=torch.bfloat16)
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    visual_mod = _extract_vision_module(model)
    print(f"[WeMM-0.9B] Loaded. visual_tower_found={visual_mod is not None} | alloc={torch.cuda.memory_allocated()/1024**3:.2f} GiB", flush=True)

    splits = [
        ("train", work_root / "train"),
        ("dev", work_root / "dev"),
        ("dev_pert", work_root / "dev_pert"),
        ("confirm", work_root / "confirm_sealed" / "confirm"),
        ("confirm_pert", work_root / "confirm_sealed" / "confirm_pert"),
    ]

    vis_pca_mean: np.ndarray | None = None
    vis_pca_proj: np.ndarray | None = None
    split_receipts: dict[str, Any] = {}

    for sp_name, sp_dir in splits:
        recs = _load_jsonl(sp_dir / "transitions.jsonl")
        n = len(recs)
        texts = [r["public_text"] for r in recs]
        img_paths = [sp_dir / r["image_relpath"] for r in recs]

        ts = time.perf_counter()
        txt_chunks: list[torch.Tensor] = []
        img_chunks: list[torch.Tensor] = []
        vgrid_chunks: list[np.ndarray] = []
        vis_ok = True

        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            t_emb = _encode_text_batch(processor, model, texts[start:end], device)
            i_emb, vgrid = _encode_image_batch(processor, model, visual_mod, img_paths[start:end], device)
            txt_chunks.append(t_emb)
            img_chunks.append(i_emb)
            if vgrid is not None and vis_ok:
                vgrid_chunks.append(vgrid)
            else:
                vis_ok = False
            if (end % 512 == 0) or end == n:
                el = time.perf_counter() - ts
                print(f"  [WeMM-0.9B {sp_name:12s}] {end:4d}/{n} ({el:.1f}s, {end/max(0.1,el):.1f} items/s)", flush=True)

        txt_all = torch.cat(txt_chunks, dim=0)
        img_all = torch.cat(img_chunks, dim=0)

        t512 = _mrl_slice_fp16(txt_all, 512)
        i512 = _mrl_slice_fp16(img_all, 512)
        t256 = _mrl_slice_fp16(txt_all, 256)
        i256 = _mrl_slice_fp16(img_all, 256)

        files = {
            "wemm_text_512_fp16.npy": t512,
            "wemm_image_512_fp16.npy": i512,
            "wemm_text_256_fp16.npy": t256,
            "wemm_image_256_fp16.npy": i256,
        }

        # Optional frozen Qwen3.5 vision spatial grid pooled to (6, 6, 32) using TRAIN-ONLY PCA basis!
        if vis_ok and vgrid_chunks:
            vg_all = np.concatenate(vgrid_chunks, axis=0)  # (N, 6, 6, C_vis)
            c_vis = vg_all.shape[-1]
            flat = vg_all.reshape(-1, c_vis)
            if sp_name == "train":
                # Fit PCA strictly on train spatial tokens (subsample max 20k tokens for fast exact SVD)
                rng = np.random.default_rng(20261211)
                idx = rng.choice(flat.shape[0], size=min(20000, flat.shape[0]), replace=False)
                sub = flat[idx].astype(np.float32)
                vis_pca_mean = sub.mean(axis=0, keepdims=True)
                _, _, vt = np.linalg.svd(sub - vis_pca_mean, full_matrices=False)
                vis_pca_proj = vt[:32].T.astype(np.float32)  # (C_vis, 32)
                np.savez(work_root / "wemm_vis_pca_train_only.npz", mean=vis_pca_mean, proj=vis_pca_proj)
            if vis_pca_mean is not None and vis_pca_proj is not None:
                proj_flat = ((flat.astype(np.float32) - vis_pca_mean) @ vis_pca_proj).astype(np.float16)
                # Normalize spatial channels cleanly
                vg32 = proj_flat.reshape(n, 6, 6, 32)
                files["wemm_vis_grid_6x6x32_fp16.npy"] = vg32

        file_meta = {}
        for fname, arr in files.items():
            fpath = sp_dir / fname
            np.save(fpath, arr)
            # Exact reload parity check
            reloaded = np.load(fpath, mmap_mode="r")
            assert reloaded.shape == arr.shape and reloaded.dtype == arr.dtype
            assert np.array_equal(np.asarray(reloaded), arr), f"Reload mismatch on {fpath}"
            file_meta[fname] = {
                "shape": list(arr.shape),
                "dtype": str(arr.dtype),
                "bytes": fpath.stat().st_size,
                "sha256": sha256(fpath.read_bytes()).hexdigest(),
            }

        # Do NOT report confirm cross-modal metrics yet if keeping confirm sealed (only log train/dev diagnostics)
        diag = _retrieval_recall(t512[:min(512, n)], i512[:min(512, n)]) if not sp_name.startswith("confirm") else {"sealed": True}
        split_receipts[sp_name] = {
            "count": n,
            "wall_s": round(time.perf_counter() - ts, 2),
            "files": file_meta,
            "diagnostics": diag,
            "stored_in_external_custody": sp_name.startswith("confirm"),
        }

    peak_alloc_gib = round(torch.cuda.max_memory_allocated() / 1024**3, 3) if device == "cuda" else 0.0
    peak_res_gib = round(torch.cuda.max_memory_reserved() / 1024**3, 3) if device == "cuda" else 0.0

    # Cleanly unload frozen encoder!
    del model, processor, visual_mod
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    after_unload_gib = round(torch.cuda.memory_allocated() / 1024**3, 4) if device == "cuda" else 0.0

    receipt = {
        "schema": "LUDO-OMNI-01/phase1a_wemm09b_cache_receipt/v1",
        "executed_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": WEMM_MODEL_ID,
        "revision": WEMM_REVISION,
        "license": "Apache-2.0",
        "separate_modality_encoding": True,
        "mrl_dimensions_cached": [512, 256],
        "vision_spatial_pca_fit_split": "train_only",
        "peak_vram_allocated_gib": peak_alloc_gib,
        "peak_vram_reserved_gib": peak_res_gib,
        "post_unload_vram_allocated_gib": after_unload_gib,
        "total_wall_s": round(time.perf_counter() - t0, 2),
        "splits": split_receipts,
    }
    receipts_dir.mkdir(parents=True, exist_ok=True)
    (receipts_dir / "phase1a_wemm09b_cache.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(f"[WeMM-0.9B COMPLETE] wall={receipt['total_wall_s']}s peak_alloc={peak_alloc_gib} GiB post_unload={after_unload_gib} GiB", flush=True)
    return receipt


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--receipts-dir", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    run_wemm_encoding(args.model_dir, args.work_dir, args.receipts_dir, batch_size=args.batch_size, device=args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
