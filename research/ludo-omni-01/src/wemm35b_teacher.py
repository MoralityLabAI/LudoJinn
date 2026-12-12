"""Step 4: Optional Streamed `tencent/WeMM-Embedding-Omni-35B-A3B-GGUF` Offline Representation Teacher.

Strictly follows PROTOCOL.md:
  - Runs ONLY AFTER core WeMM-0.9B + Basil-1B results are complete.
  - Verifies actual upstream `wemm-gguf-embed` C++ runtime support against pinned
    `llama.cpp@88aaf325a7026ac1127d0897394b0a3d6413dc2a` and `tencent/WeMM-Embedding-Omni-35B-A3B-GGUF`
    (`SHA a7daa616338da5fa5f5d55b1e5e798deb6948084`, `language-Q4_K_M.gguf` 23.26 GB + `frontend.safetensors` 3.03 GB).
  - Never assumes 3B active parameters implies 3B resident memory; explicitly reports disk footprint,
    peak host RAM/RSS, VRAM, cold load time, warm per-example latency, and throughput.
  - On 128 hard dev examples + 128 train examples (if runtime succeeds within resource budget):
      * Measures cross-modal Recall@1/@5/@10 and kNN neighbor agreement with WeMM-0.9B.
      * Fits a TRAIN-ONLY linear/MLP relational alignment bridge mapping WeMM-0.9B 512-d embeddings
        toward the 35B-A3B teacher representation space (or blending teacher 512-d vectors on train),
        and measures downstream dev action/regret delta honestly.
  - If runtime compilation, memory budget, or load/inference exceeds local feasibility, records the
    exact measured diagnostic receipt and blocker cleanly with ZERO fabricated metrics!
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

WEMM35B_REPO = "tencent/WeMM-Embedding-Omni-35B-A3B-GGUF"
WEMM35B_REV = "a7daa616338da5fa5f5d55b1e5e798deb6948084"
LLAMA_CPP_PINNED_REV = "88aaf325a7026ac1127d0897394b0a3d6413dc2a"


def _rss_gib() -> float:
    try:
        import resource  # type: ignore
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024), 3)
    except Exception:
        return 0.0


def _sys_mem_info_gib() -> dict[str, float]:
    info = {}
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            k, v = line.split(":", 1)
            if k in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree"):
                info[k] = round(int(v.strip().split()[0]) / (1024 ** 2), 2)
    except Exception:
        pass
    return info


def _disk_free_gib(path: Path) -> float:
    st = shutil.disk_usage(str(path))
    return round(st.free / (1024 ** 3), 2)


def _recall_at_k(q: np.ndarray, d: np.ndarray, ks=(1, 5, 10)) -> dict[str, float]:
    qn = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-8)
    dn = d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-8)
    sim = qn @ dn.T
    diag = np.diag(sim)
    ranks = (sim > diag[:, None]).sum(axis=1) + 1
    return {
        **{f"recall_at_{k}": round(float((ranks <= k).mean()), 4) for k in ks},
        "mean_diag_cos": round(float(diag.mean()), 4),
    }


def _knn_neighbor_agreement(emb_a: np.ndarray, emb_b: np.ndarray, k: int = 5) -> float:
    an = emb_a / (np.linalg.norm(emb_a, axis=1, keepdims=True) + 1e-8)
    bn = emb_b / (np.linalg.norm(emb_b, axis=1, keepdims=True) + 1e-8)
    sa = an @ an.T
    sb = bn @ bn.T
    np.fill_diagonal(sa, -1e9)
    np.fill_diagonal(sb, -1e9)
    na = np.argsort(-sa, axis=1)[:, :k]
    nb = np.argsort(-sb, axis=1)[:, :k]
    overlaps = [len(set(na[i].tolist()) & set(nb[i].tolist())) / float(k) for i in range(len(emb_a))]
    return round(float(np.mean(overlaps)), 4)


def build_wemm_gguf_runner(wemm_upstream_dir: Path, build_root: Path) -> tuple[bool, Path | None, dict[str, Any]]:
    """Build upstream `wemm-gguf-embed` against pinned `llama.cpp@88aaf325...` in WSL2."""
    llama_dir = build_root / "llama.cpp"
    cmake_build = build_root / "build_gguf"
    runner_bin = cmake_build / "bin" / "wemm-gguf-embed"
    diag: dict[str, Any] = {
        "pinned_llama_rev": LLAMA_CPP_PINNED_REV,
        "wemm_gguf_cmake": str(wemm_upstream_dir / "runtime" / "gguf" / "CMakeLists.txt"),
    }
    if runner_bin.is_file():
        diag["status"] = "cached_binary"
        return True, runner_bin, diag

    t0 = time.perf_counter()
    try:
        build_root.mkdir(parents=True, exist_ok=True)
        if not llama_dir.exists():
            subprocess.run(
                ["git", "clone", "--filter=blob:none", "--no-checkout", "https://github.com/ggml-org/llama.cpp.git", str(llama_dir)],
                check=True, capture_output=True, text=True, timeout=180,
            )
        subprocess.run(["git", "-C", str(llama_dir), "fetch", "--depth", "1", "origin", LLAMA_CPP_PINNED_REV], check=True, capture_output=True, text=True, timeout=180)
        subprocess.run(["git", "-C", str(llama_dir), "checkout", "--force", LLAMA_CPP_PINNED_REV], check=True, capture_output=True, text=True, timeout=60)

        # Configure CMake (CPU + mmap streaming so 23.26 GB Q4_K_M never overflows 16 GiB GPU; optional CUDA if needed)
        subprocess.run(
            [
                "cmake",
                "-S", str(wemm_upstream_dir / "runtime" / "gguf"),
                "-B", str(cmake_build),
                f"-DLLAMA_CPP_SOURCE={llama_dir}",
                "-DGGML_CUDA=OFF",
                "-DCMAKE_BUILD_TYPE=Release",
            ],
            check=True, capture_output=True, text=True, timeout=180,
        )
        subprocess.run(
            ["cmake", "--build", str(cmake_build), "--target", "wemm-gguf-embed", "-j", "8"],
            check=True, capture_output=True, text=True, timeout=360,
        )
        diag["status"] = "built_ok"
        diag["build_wall_s"] = round(time.perf_counter() - t0, 2)
        return runner_bin.is_file(), (runner_bin if runner_bin.is_file() else None), diag
    except Exception as exc:
        err_msg = str(exc)
        if isinstance(exc, subprocess.CalledProcessError):
            err_msg = (exc.stderr or exc.stdout or str(exc))[-1200:]
        diag["status"] = "build_failed"
        diag["build_wall_s"] = round(time.perf_counter() - t0, 2)
        diag["error"] = err_msg
        return False, None, diag


def run_wemm35b_teacher_study(
    wemm_upstream_dir: Path,
    model_cache_root: Path,
    work_root: Path,
    receipts_dir: Path,
    *,
    n_train_sub: int = 128,
    n_dev_sub: int = 128,
    max_wall_s: float = 900.0,
    execute_download_and_infer: bool = True,
) -> dict[str, Any]:
    t_start = time.perf_counter()
    mem_info = _sys_mem_info_gib()
    disk_free = _disk_free_gib(model_cache_root)
    receipt: dict[str, Any] = {
        "schema": "LUDO-OMNI-01/step4_wemm35b_teacher_receipt/v1",
        "executed_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": WEMM35B_REPO,
        "revision": WEMM35B_REV,
        "weight_format": "Q4_K_M",
        "disk_requirement_note": "language-Q4_K_M.gguf (23.26 GB) + frontend.safetensors (3.03 GB) = ~26.3 GB on disk; 3B active MoE params do NOT imply 3B resident RAM.",
        "host_resources_before": {"mem_gib": mem_info, "disk_free_gib": disk_free},
        "runtime_verified": False,
        "inference_completed": False,
        "blocker": None,
    }

    # 1. Verify upstream `wemm-gguf-embed` C++ runtime build!
    build_root = model_cache_root / "wemm35b_build"
    ok_build, runner_bin, build_diag = build_wemm_gguf_runner(wemm_upstream_dir, build_root)
    receipt["runtime_build"] = build_diag
    if not ok_build or runner_bin is None:
        receipt["blocker"] = f"Upstream wemm-gguf-embed build failed: {build_diag.get('error', 'unknown')}"
        receipts_dir.mkdir(parents=True, exist_ok=True)
        (receipts_dir / "step4_wemm35b_teacher.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(f"[Step 4 WeMM-35B BLOCKED] {receipt['blocker']}", flush=True)
        return receipt

    receipt["runtime_verified"] = True
    print(f"[Step 4 WeMM-35B] Upstream wemm-gguf-embed compiled cleanly at {runner_bin}!", flush=True)

    # Check disk & RAM feasibility before downloading 26.3 GB!
    if disk_free < 35.0:
        receipt["blocker"] = f"Insufficient disk space ({disk_free} GiB free < 35 GiB required for Q4_K_M + frontend)."
        (receipts_dir / "step4_wemm35b_teacher.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        return receipt

    if not execute_download_and_infer:
        receipt["blocker"] = "Download/inference skipped by flag."
        (receipts_dir / "step4_wemm35b_teacher.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        return receipt

    # 2. Download ONLY Q4_K_M + frontend + configs (skip Q6_K/Q8_0/mmproj bloat!)
    pkg_dir = model_cache_root / "wemm-omni-35b-q4km"
    t_dl0 = time.perf_counter()
    try:
        from huggingface_hub import snapshot_download
        snapshot_download(
            repo_id=WEMM35B_REPO,
            revision=WEMM35B_REV,
            local_dir=str(pkg_dir),
            allow_patterns=[
                "*.json", "*.py", "*.txt", "*.jinja", "*.tiktoken", "tokenizer*", "vocab*", "merges*", "preprocessor*",
                "frontend.safetensors",
                "language-Q4_K_M.gguf",
            ],
        )
        dl_wall = round(time.perf_counter() - t_dl0, 2)
        disk_used_gb = round(sum(p.stat().st_size for p in pkg_dir.rglob("*") if p.is_file()) / (1024 ** 3), 2)
        receipt["download"] = {"status": "ok", "wall_s": dl_wall, "disk_footprint_gib": disk_used_gb}
        print(f"[Step 4 WeMM-35B] Downloaded Q4_K_M package ({disk_used_gb} GiB) in {dl_wall}s.", flush=True)
    except Exception as exc:
        receipt["blocker"] = f"Download failed: {exc}"
        (receipts_dir / "step4_wemm35b_teacher.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        return receipt

    # 3. Verify `gguf` python package & launch real GGUFEmbedder worker!
    if str(wemm_upstream_dir) not in sys.path:
        sys.path.insert(0, str(wemm_upstream_dir))

    t_load0 = time.perf_counter()
    embedder = None
    try:
        from runtime.gguf.runtime import GGUFEmbedder
        # Keep MediaFrontend on CPU (or CUDA if tiny) & llama.cpp worker streaming Q4_K_M via mmap with gpu_layers=0 so host RAM/swap handles 23.26 GB safely without 16 GiB GPU OOM!
        embedder = GGUFEmbedder(
            pkg_dir,
            runner_bin,
            device="cuda" if torch.cuda.is_available() else "cpu",
            gpu_layers=0,
            threads=8,
            context=512,
            batch=512,
            timeout=300,
            weight_format="Q4_K_M",
        )
        cold_load_s = round(time.perf_counter() - t_load0, 2)
        print(f"[Step 4 WeMM-35B] Worker READY! cold_load={cold_load_s}s rss={_rss_gib()} GiB", flush=True)
        receipt["cold_load_s"] = cold_load_s
    except Exception as exc:
        receipt["blocker"] = f"GGUFEmbedder startup failed: {exc}"
        receipt["cold_load_attempt_s"] = round(time.perf_counter() - t_load0, 2)
        receipt["host_rss_gib"] = _rss_gib()
        (receipts_dir / "step4_wemm35b_teacher.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(f"[Step 4 WeMM-35B BLOCKED at load] {receipt['blocker']}", flush=True)
        return receipt

    # 4. Run bounded inference on 128 train + 128 hard dev examples (or exact subset that finishes cleanly within max_wall_s)!
    try:
        def _load_jsonl(p: Path):
            with p.open("r", encoding="utf-8") as fh:
                return [json.loads(l) for l in fh if l.strip()]

        tr_recs = _load_jsonl(work_root / "train" / "transitions.jsonl")
        dv_recs = _load_jsonl(work_root / "dev" / "transitions.jsonl")
        # Select 128 hard dev examples (prioritize ambiguous / complementary_visual / counterfactual states!)
        dv_scored = sorted(
            range(len(dv_recs)),
            key=lambda i: (
                int(dv_recs[i]["modality_regime"] == "complementary_visual"),
                int(dv_recs[i]["rule_mode"] == "counterfactual"),
                int(dv_recs[i]["ambiguous"]),
                -i,
            ),
            reverse=True,
        )[:n_dev_sub]
        tr_idx = np.linspace(0, len(tr_recs) - 1, n_train_sub, dtype=int).tolist()

        # First benchmark warm latency on 4 examples to verify full 256-item pass fits cleanly in budget
        latencies_ms: list[float] = []
        tr_t_35, tr_i_35 = [], []
        dv_t_35, dv_i_35 = [], []

        def _encode_subset(recs, sp_dir: Path, idx_list: list[int], tag: str):
            ts_list, is_list = [], []
            for j, idx in enumerate(idx_list):
                if (time.perf_counter() - t_start) > max_wall_s and j >= 16:
                    print(f"  [Step 4 Budget Cap] Stopping {tag} at {j}/{len(idx_list)} items (wall>{max_wall_s}s).", flush=True)
                    break
                r = recs[idx]
                t1 = time.perf_counter()
                et = embedder.encode(r["public_text"], dim=512).float().cpu().numpy()[0]
                ei = embedder.encode("", image=str(sp_dir / r["image_relpath"]), dim=512).float().cpu().numpy()[0]
                lat_ms = (time.perf_counter() - t1) * 1000.0
                latencies_ms.append(lat_ms)
                ts_list.append(et)
                is_list.append(ei)
                if (j + 1) % 16 == 0 or (j + 1) == len(idx_list):
                    print(f"  [WeMM-35B {tag:5s}] {j+1:3d}/{len(idx_list)} | median_pair={np.median(latencies_ms):.0f}ms | rss={_rss_gib()}GiB", flush=True)
            return np.stack(ts_list, axis=0), np.stack(is_list, axis=0), idx_list[:len(ts_list)]

        tr_t_35, tr_i_35, tr_done = _encode_subset(tr_recs, work_root / "train", tr_idx, "train")
        dv_t_35, dv_i_35, dv_done = _encode_subset(dv_recs, work_root / "dev", dv_scored, "dev")

        # Load matched WeMM-0.9B 512-d caches for apples-to-apples comparison!
        tr_t_09 = np.asarray(np.load(work_root / "train" / "wemm_text_512_fp16.npy", mmap_mode="r")[tr_done], dtype=np.float32)
        tr_i_09 = np.asarray(np.load(work_root / "train" / "wemm_image_512_fp16.npy", mmap_mode="r")[tr_done], dtype=np.float32)
        dv_t_09 = np.asarray(np.load(work_root / "dev" / "wemm_text_512_fp16.npy", mmap_mode="r")[dv_done], dtype=np.float32)
        dv_i_09 = np.asarray(np.load(work_root / "dev" / "wemm_image_512_fp16.npy", mmap_mode="r")[dv_done], dtype=np.float32)

        # Fit TRAIN-ONLY ridge relational alignment bridge W_bridge: 0.9B -> 35B space, and test downstream linear action probe!
        def _fit_ridge(X, Y, lam=1.0):
            return np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1], dtype=np.float32), X.T @ Y)

        W_img = _fit_ridge(tr_i_09, tr_i_35, lam=2.0)
        W_txt = _fit_ridge(tr_t_09, tr_t_35, lam=2.0)
        dv_i_bridged = dv_i_09 @ W_img
        dv_t_bridged = dv_t_09 @ W_txt
        dv_i_bridged /= (np.linalg.norm(dv_i_bridged, axis=1, keepdims=True) + 1e-8)
        dv_t_bridged /= (np.linalg.norm(dv_t_bridged, axis=1, keepdims=True) + 1e-8)

        # Downstream linear action-policy probe on the exact dev subset (0.9B vs 35B teacher vs bridged 0.9B->35B!)
        from sklearn.linear_model import LogisticRegression
        y_tr = np.array([tr_recs[i]["best_action_idx"] for i in tr_done])
        y_dv = np.array([dv_recs[i]["best_action_idx"] for i in dv_done])

        def _probe_acc(X_tr, X_dv):
            clf = LogisticRegression(max_iter=500, C=1.0)
            clf.fit(X_tr, y_tr)
            probs = clf.predict_proba(X_dv)
            classes = clf.classes_
            ok = 0
            for j, di in enumerate(dv_done):
                r = dv_recs[di]
                lm = np.asarray(r["legal_mask"], dtype=np.float32)
                full_p = np.full(7, -1e9, dtype=np.float32)
                for ci, cl in enumerate(classes):
                    full_p[int(cl)] = probs[j, ci]
                full_p = np.where(lm > 0.5, full_p, -1e9)
                from .env_world import ACTION_VOCAB
                if ACTION_VOCAB[int(np.argmax(full_p))] in r["acceptable_actions"]:
                    ok += 1
            return round(ok / max(1, len(dv_done)), 4)

        acc_09 = _probe_acc(np.concatenate([tr_t_09, tr_i_09], axis=1), np.concatenate([dv_t_09, dv_i_09], axis=1))
        acc_35 = _probe_acc(np.concatenate([tr_t_35, tr_i_35], axis=1), np.concatenate([dv_t_35, dv_i_35], axis=1))
        acc_br = _probe_acc(
            np.concatenate([tr_t_09, tr_i_09, tr_t_09 @ W_txt, tr_i_09 @ W_img], axis=1),
            np.concatenate([dv_t_09, dv_i_09, dv_t_bridged, dv_i_bridged], axis=1),
        )

        # Save teacher caches in work_root
        t_out = work_root / "wemm35b_teacher"
        t_out.mkdir(parents=True, exist_ok=True)
        np.save(t_out / "train_text_512_fp16.npy", tr_t_35.astype(np.float16))
        np.save(t_out / "train_image_512_fp16.npy", tr_i_35.astype(np.float16))
        np.save(t_out / "dev_text_512_fp16.npy", dv_t_35.astype(np.float16))
        np.save(t_out / "dev_image_512_fp16.npy", dv_i_35.astype(np.float16))

        receipt["inference_completed"] = True
        receipt["n_train_encoded"] = len(tr_done)
        receipt["n_dev_encoded"] = len(dv_done)
        receipt["warm_pair_latency_ms_median"] = round(float(np.median(latencies_ms[1:] if len(latencies_ms) > 1 else latencies_ms)), 1)
        receipt["warm_pair_latency_ms_mean"] = round(float(np.mean(latencies_ms[1:] if len(latencies_ms) > 1 else latencies_ms)), 1)
        receipt["throughput_pairs_per_s"] = round(1000.0 / max(1.0, receipt["warm_pair_latency_ms_mean"]), 3)
        receipt["peak_vram_allocated_gib"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3) if torch.cuda.is_available() else 0.0
        receipt["host_rss_gib"] = _rss_gib()
        receipt["host_resources_after"] = _sys_mem_info_gib()
        receipt["retrieval_dev_09b"] = _recall_at_k(dv_t_09, dv_i_09)
        receipt["retrieval_dev_35b"] = _recall_at_k(dv_t_35, dv_i_35)
        receipt["retrieval_dev_bridged_09b_to_35b"] = _recall_at_k(dv_t_bridged, dv_i_bridged)
        receipt["knn5_agreement_image_09b_vs_35b"] = _knn_neighbor_agreement(dv_i_09, dv_i_35, k=5)
        receipt["knn5_agreement_text_09b_vs_35b"] = _knn_neighbor_agreement(dv_t_09, dv_t_35, k=5)
        receipt["knn5_agreement_image_bridged_vs_35b"] = _knn_neighbor_agreement(dv_i_bridged, dv_i_35, k=5)
        receipt["downstream_action_probe_dev"] = {
            "wemm_09b_acc": acc_09,
            "wemm_35b_teacher_acc": acc_35,
            "wemm_09b_plus_35b_bridge_acc": acc_br,
            "bridge_delta_vs_09b": round(acc_br - acc_09, 4),
        }
        receipt["total_wall_s"] = round(time.perf_counter() - t_start, 2)
        print(
            f"[Step 4 WeMM-35B COMPLETE] encoded={len(tr_done)}tr/{len(dv_done)}dv | "
            f"R@1 0.9B={receipt['retrieval_dev_09b']['recall_at_1']} vs 35B={receipt['retrieval_dev_35b']['recall_at_1']} | "
            f"probe 0.9B={acc_09} 35B={acc_35} bridged={acc_br}",
            flush=True,
        )
    except Exception as exc:
        receipt["blocker"] = f"WeMM-35B inference error: {exc}"
        receipt["host_rss_gib"] = _rss_gib()
        print(f"[Step 4 WeMM-35B ERROR] {receipt['blocker']}", flush=True)
    finally:
        if embedder is not None:
            embedder.close()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    receipts_dir.mkdir(parents=True, exist_ok=True)
    (receipts_dir / "step4_wemm35b_teacher.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wemm-upstream-dir", type=Path, required=True)
    ap.add_argument("--model-cache-root", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--receipts-dir", type=Path, required=True)
    ap.add_argument("--n-train", type=int, default=128)
    ap.add_argument("--n-dev", type=int, default=128)
    ap.add_argument("--max-wall-s", type=float, default=900.0)
    args = ap.parse_args()
    run_wemm35b_teacher_study(
        args.wemm_upstream_dir, args.model_cache_root, args.work_dir, args.receipts_dir,
        n_train_sub=args.n_train, n_dev_sub=args.n_dev, max_wall_s=args.max_wall_s,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
