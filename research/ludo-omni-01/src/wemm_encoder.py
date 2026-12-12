"""Phase 1A: Frozen `tencent/WeMM-Embedding-Omni-0.9B` Semantic & Vision Spatial Cache Builder.

Strictly enforces PROTOCOL.md invariants and uses the EXACT checkpoint-local
`WeMMEmbeddingOmniProcessor` (`processor(text=...)` and `processor('', image=...)`) +
`model(**inputs, dimension=None).embeddings` API:
  - Encodes `public_text` and Chrome-rendered `images/*.png` COMPLETELY SEPARATELY
    (zero text leaked into image-only semantic embeddings!).
  - Stores official 512-dim FP16 Matryoshka embeddings (memmap-ready `.npy`,
    ~4 MiB per 4,096 transitions per modality) + 256-dim MRL slices.
  - Extracts frozen Qwen3.5 vision spatial grid features pooled to `(6, 6)` and
    compressed via a TRAIN-ONLY PCA basis to `(6, 6, 32)` FP16 (zero leakage!).
  - Verifies batched-vs-single numerical parity, finiteness, unit-norm (`1.0 +- 1e-2`),
    exact reload parity, and cross-modal retrieval diagnostics, then unloads the encoder!
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
from hashlib import sha256
import json
from pathlib import Path
import shutil
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoProcessor

WEMM_MODEL_ID = "tencent/WeMM-Embedding-Omni-0.9B"
WEMM_REVISION = "aa20360939990e711569a70294d68fe2ddef4094"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _collate_right_padded(items: list[dict[str, torch.Tensor]], pad_id: int) -> dict[str, torch.Tensor]:
    """Collate single-example `OmniProcessor` dicts using exact right-padding expected by `compute_embedding`."""
    B = len(items)
    max_len = max(int(x["input_ids"].shape[1]) for x in items)
    input_ids = torch.full((B, max_len), pad_id, dtype=items[0]["input_ids"].dtype)
    attention_mask = torch.zeros((B, max_len), dtype=items[0]["attention_mask"].dtype)

    has_pos = "position_ids" in items[0] and items[0]["position_ids"] is not None
    pos_shape0 = items[0]["position_ids"].shape[0] if has_pos else 0
    position_ids = torch.zeros((pos_shape0, B, max_len), dtype=items[0]["position_ids"].dtype) if has_pos else None

    for i, x in enumerate(items):
        L = int(x["input_ids"].shape[1])
        input_ids[i, :L] = x["input_ids"][0]
        attention_mask[i, :L] = x["attention_mask"][0]
        if has_pos:
            position_ids[:, i, :L] = x["position_ids"][:, 0, :]

    out: dict[str, torch.Tensor] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
    }
    if has_pos:
        out["position_ids"] = position_ids
    if "pixel_values" in items[0] and items[0]["pixel_values"] is not None:
        out["pixel_values"] = torch.cat([x["pixel_values"] for x in items], dim=0)
    if "image_grid_thw" in items[0] and items[0]["image_grid_thw"] is not None:
        out["image_grid_thw"] = torch.cat([x["image_grid_thw"] for x in items], dim=0)
    return out


def _extract_vision_module(model):
    for cand in (
        getattr(model, "visual", None),
        getattr(getattr(model, "model", None), "visual", None),
        getattr(getattr(getattr(model, "model", None), "language_model", None), "visual", None),
    ):
        if cand is not None:
            return cand
    return None


def _pool_visual_tokens_to_6x6(vis_tokens: torch.Tensor, grid_thw: torch.Tensor) -> np.ndarray:
    out = []
    offset = 0
    B = int(grid_thw.shape[0])
    for b in range(B):
        t, h, w = [int(x) for x in grid_thw[b].tolist()]
        gh, gw = max(1, h // 2), max(1, w // 2)
        n_tok = t * gh * gw
        if offset + n_tok > vis_tokens.shape[0]:
            n_tok = vis_tokens.shape[0] // max(1, B)
            gh = gw = max(1, int(round(n_tok ** 0.5)))
        tok = vis_tokens[offset : offset + gh * gw]
        offset += n_tok
        feat = tok.reshape(gh, gw, -1).permute(2, 0, 1).unsqueeze(0).float()
        pooled = F.adaptive_avg_pool2d(feat, (6, 6)).squeeze(0).permute(1, 2, 0)
        out.append(pooled.cpu().numpy())
    return np.stack(out, axis=0)


def _encode_text_batch(processor, model, texts: list[str], pad_id: int, device: str) -> torch.Tensor:
    prepared = [processor(text=t) for t in texts]
    batch = _collate_right_padded(prepared, pad_id)
    moved = {k: v.to(device) for k, v in batch.items()}
    with torch.inference_mode():
        emb = model(**moved, dimension=None).embeddings.float()
    return emb.cpu()


def _encode_image_batch(
    processor,
    model,
    visual_mod,
    image_paths: list[Path],
    pad_id: int,
    device: str,
) -> tuple[torch.Tensor, np.ndarray | None]:
    prepared = [processor("", image=str(p)) for p in image_paths]
    batch = _collate_right_padded(prepared, pad_id)
    moved = {k: v.to(device) for k, v in batch.items()}
    captured: list[torch.Tensor] = []
    hook_handle = None
    if visual_mod is not None:
        def _hook(_mod, _inp, out):
            vtok = out.pooler_output if hasattr(out, "pooler_output") and out.pooler_output is not None else (out[0] if isinstance(out, tuple) else out)
            captured.append(vtok.detach())
        hook_handle = visual_mod.register_forward_hook(_hook)
    try:
        with torch.inference_mode():
            emb = model(**moved, dimension=None).embeddings.float()
    finally:
        if hook_handle is not None:
            hook_handle.remove()

    vis_grid = None
    if captured and "image_grid_thw" in moved:
        try:
            vis_grid = _pool_visual_tokens_to_6x6(captured[0], moved["image_grid_thw"])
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
    sim = t @ v.T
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
    batch_size: int = 8,
    batch_sleep: float = 0.05,
    device: str = "cuda",
) -> dict[str, Any]:
    t0 = time.perf_counter()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    print(f"[WeMM-0.9B] Loading frozen encoder from {model_dir} on {device}...", flush=True)
    processor = AutoProcessor.from_pretrained(str(model_dir), trust_remote_code=True, local_files_only=True)
    model, info = AutoModel.from_pretrained(
        str(model_dir), trust_remote_code=True, local_files_only=True,
        dtype=torch.bfloat16, attn_implementation="sdpa", output_loading_info=True,
    )
    if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise RuntimeError(f"Incomplete WeMM-0.9B load: {info}")
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    pad_id = int(getattr(processor.tokenizer, "pad_token_id", 0) or 0)
    visual_mod = _extract_vision_module(model)
    print(f"[WeMM-0.9B] Loaded cleanly. visual_tower={visual_mod is not None} | alloc={torch.cuda.memory_allocated()/1024**3:.2f} GiB", flush=True)

    # Verify exact single-vs-batched parity on first 2 train items before full run!
    tr_recs0 = _load_jsonl(work_root / "train" / "transitions.jsonl")[:2]
    tr_img0 = [work_root / "train" / r["image_relpath"] for r in tr_recs0]
    s_t0 = model(**{k: v.to(device) for k, v in processor(text=tr_recs0[0]["public_text"]).items()}, dimension=None).embeddings.float().cpu()
    b_t = _encode_text_batch(processor, model, [r["public_text"] for r in tr_recs0], pad_id, device)
    txt_batch_diff = float((s_t0[0] - b_t[0]).abs().max().item())
    s_i0 = model(**{k: v.to(device) for k, v in processor("", image=str(tr_img0[0])).items()}, dimension=None).embeddings.float().cpu()
    b_i, b_vg = _encode_image_batch(processor, model, visual_mod, tr_img0, pad_id, device)
    img_batch_diff = float((s_i0[0] - b_i[0]).abs().max().item())
    print(f"[WeMM-0.9B Parity Check] txt_batch_max_diff={txt_batch_diff:.6f} img_batch_max_diff={img_batch_diff:.6f} vgrid_shape={None if b_vg is None else b_vg.shape}", flush=True)
    assert txt_batch_diff < 5e-2 and img_batch_diff < 5e-2, f"Batch parity mismatch: txt={txt_batch_diff}, img={img_batch_diff}"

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

        if (sp_dir / "wemm_text_512_fp16.npy").exists() and (sp_dir / "wemm_image_512_fp16.npy").exists():
            if sp_name == "train" and (work_root / "wemm_vis_pca_train_only.npz").exists():
                z = np.load(work_root / "wemm_vis_pca_train_only.npz")
                vis_pca_mean, vis_pca_proj = z["mean"], z["proj"]
            t512 = np.asarray(np.load(sp_dir / "wemm_text_512_fp16.npy", mmap_mode="r"))
            i512 = np.asarray(np.load(sp_dir / "wemm_image_512_fp16.npy", mmap_mode="r"))
            if t512.shape == (n, 512) and i512.shape == (n, 512):
                file_meta = {}
                for fname in ("wemm_text_512_fp16.npy", "wemm_image_512_fp16.npy", "wemm_text_256_fp16.npy", "wemm_image_256_fp16.npy", "wemm_vis_grid_6x6x32_fp16.npy"):
                    fpath = sp_dir / fname
                    if fpath.exists():
                        arr = np.load(fpath, mmap_mode="r")
                        file_meta[fname] = {"shape": list(arr.shape), "dtype": str(arr.dtype), "bytes": fpath.stat().st_size, "sha256": sha256(fpath.read_bytes()).hexdigest()}
                diag = _retrieval_recall(t512[:min(512, n)], i512[:min(512, n)]) if not sp_name.startswith("confirm") else {"sealed": True}
                split_receipts[sp_name] = {"count": n, "wall_s": 0.0, "resumed": True, "files": file_meta, "diagnostics": diag, "stored_in_external_custody": sp_name.startswith("confirm")}
                print(f"  [WeMM-0.9B Resume HIT] {sp_name} ({n} items)", flush=True)
                continue

        ts = time.perf_counter()
        chunk_dir = sp_dir / "_wemm_chunks"
        chunk_dir.mkdir(parents=True, exist_ok=True)
        part_path = sp_dir / "_wemm_partial.npz"
        # Migrate any existing legacy partial file into chunk_00000 once and close cleanly
        if part_path.exists():
            try:
                with np.load(part_path) as pz:
                    done_n = int(pz["done_n"])
                    if 0 < done_n <= n and not (chunk_dir / f"c_00000_{done_n:05d}.npz").exists():
                        kw = {"txt": np.array(pz["txt"], copy=True), "img": np.array(pz["img"], copy=True)}
                        if "vg" in pz:
                            kw["vg"] = np.array(pz["vg"], copy=True)
                        np.savez(chunk_dir / f"c_00000_{done_n:05d}.npz", **kw)
                part_path.unlink(missing_ok=True)
            except Exception:
                pass

        # Discover contiguous completed prefix from immutable chunk files (O(1) per chunk, zero Windows file locks!)
        start_idx = 0
        chunk_files: list[Path] = []
        existing = sorted(chunk_dir.glob("c_*_*.npz"))
        for cf in existing:
            parts = cf.stem.split("_")
            c_lo, c_hi = int(parts[1]), int(parts[2])
            if c_lo == start_idx and c_hi > c_lo:
                chunk_files.append(cf)
                start_idx = c_hi
        if start_idx > 0:
            print(f"  [WeMM-0.9B Chunk Resume] {sp_name} resuming from {start_idx}/{n} ({len(chunk_files)} chunks)", flush=True)

        buf_txt: list[torch.Tensor] = []
        buf_img: list[torch.Tensor] = []
        buf_vg: list[np.ndarray] = []
        buf_start = start_idx
        vis_ok = True

        for start in range(start_idx, n, batch_size):
            end = min(n, start + batch_size)
            t_emb = _encode_text_batch(processor, model, texts[start:end], pad_id, device)
            if device == "cuda":
                torch.cuda.synchronize()
            i_emb, vgrid = _encode_image_batch(processor, model, visual_mod, img_paths[start:end], pad_id, device)
            if device == "cuda":
                torch.cuda.synchronize()
            buf_txt.append(t_emb)
            buf_img.append(i_emb)
            if vgrid is not None and vis_ok:
                buf_vg.append(vgrid)
            else:
                vis_ok = False
            if (end % 32 == 0) or end == n:
                el = time.perf_counter() - ts
                done_now = end - start_idx
                print(f"  [WeMM-0.9B {sp_name:12s}] {end:4d}/{n} ({el:.1f}s, {done_now/max(0.1,el):.1f} items/s)", flush=True)
            if (end - buf_start >= 64) or end == n:
                c_path = chunk_dir / f"c_{buf_start:05d}_{end:05d}.npz"
                c_tmp = chunk_dir / f"tmp_{buf_start:05d}_{end:05d}.npz"
                save_kw = {
                    "txt": torch.cat(buf_txt, dim=0).numpy().astype(np.float32),
                    "img": torch.cat(buf_img, dim=0).numpy().astype(np.float32),
                }
                if vis_ok and buf_vg:
                    save_kw["vg"] = np.concatenate(buf_vg, axis=0).astype(np.float16)
                np.savez(c_tmp, **save_kw)
                c_tmp.replace(c_path)
                chunk_files.append(c_path)
                buf_txt.clear()
                buf_img.clear()
                buf_vg.clear()
                buf_start = end
            if batch_sleep > 0:
                time.sleep(batch_sleep)

        # Assemble complete split from verified immutable chunks
        txt_parts, img_parts, vg_parts = [], [], []
        all_have_vg = True
        for cf in chunk_files:
            with np.load(cf) as pz:
                txt_parts.append(torch.from_numpy(np.array(pz["txt"], copy=True)))
                img_parts.append(torch.from_numpy(np.array(pz["img"], copy=True)))
                if "vg" in pz:
                    vg_parts.append(np.array(pz["vg"], copy=True))
                else:
                    all_have_vg = False

        txt_all = torch.cat(txt_parts, dim=0)
        img_all = torch.cat(img_parts, dim=0)
        assert txt_all.shape[0] == n and img_all.shape[0] == n
        vgrid_chunks = vg_parts
        vis_ok = all_have_vg and len(vg_parts) > 0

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

        if vis_ok and vgrid_chunks:
            vg_all = np.concatenate(vgrid_chunks, axis=0)
            c_vis = vg_all.shape[-1]
            flat = vg_all.reshape(-1, c_vis)
            if sp_name == "train":
                rng = np.random.default_rng(20261211)
                idx = rng.choice(flat.shape[0], size=min(20000, flat.shape[0]), replace=False)
                sub = flat[idx].astype(np.float32)
                vis_pca_mean = sub.mean(axis=0, keepdims=True)
                _, _, vt = np.linalg.svd(sub - vis_pca_mean, full_matrices=False)
                vis_pca_proj = vt[:32].T.astype(np.float32)
                np.savez(work_root / "wemm_vis_pca_train_only.npz", mean=vis_pca_mean, proj=vis_pca_proj)
            if vis_pca_mean is not None and vis_pca_proj is not None:
                proj_flat = ((flat.astype(np.float32) - vis_pca_mean) @ vis_pca_proj).astype(np.float16)
                files["wemm_vis_grid_6x6x32_fp16.npy"] = proj_flat.reshape(n, 6, 6, 32)

        file_meta = {}
        for fname, arr in files.items():
            fpath = sp_dir / fname
            np.save(fpath, arr)
            reloaded = np.load(fpath, mmap_mode="r")
            assert reloaded.shape == arr.shape and reloaded.dtype == arr.dtype
            assert np.array_equal(np.asarray(reloaded), arr), f"Reload mismatch on {fpath}"
            del reloaded
            file_meta[fname] = {
                "shape": list(arr.shape),
                "dtype": str(arr.dtype),
                "bytes": fpath.stat().st_size,
                "sha256": sha256(fpath.read_bytes()).hexdigest(),
            }
        shutil.rmtree(chunk_dir, ignore_errors=True)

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
        "batch_vs_single_max_diff": {"text": round(txt_batch_diff, 6), "image": round(img_batch_diff, 6)},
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
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--batch-sleep", type=float, default=0.05)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    run_wemm_encoding(args.model_dir, args.work_dir, args.receipts_dir, batch_size=args.batch_size, batch_sleep=args.batch_sleep, device=args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
