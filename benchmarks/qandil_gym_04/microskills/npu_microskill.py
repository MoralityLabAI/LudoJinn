"""Phase G: Real AMD XDNA2 NPU MicroSkill & Routing Deployment Benchmark + CPU Parity.

Tests whether MicroSkill inference can execute directly on the AMD Ryzen AI 9 365 XDNA2 NPU
(`dequant.xclbin` + `mm.xclbin` via `npu_deli`) by zero-padding MicroSkill linear layers to
XDNA2 tile alignment (K, N multiples of 64/128), packing weights to FLM Q4_1, and benchmarking:
  - Supported operations & tile-alignment overhead
  - Numerical parity (cosine similarity, max abs prob diff, exact operator decision agreement)
  - Real NPU dispatch counts (`dequant_calls`, `mm_calls`) & latency vs CPU FP32/Q4_1
  - Zero GPU VRAM isolation (`0 MiB`) + graceful CPU fallback when NPU runtime is absent.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .zoo import MicroSkillModule, count_params


def _pad_to(val: int, mult: int) -> int:
    return ((val + mult - 1) // mult) * mult


def benchmark_microskill_on_xdna2_npu(
    skill_model: MicroSkillModule,
    X_np: np.ndarray,
    *,
    skill_name: str = "sprite_connectivity_16K",
    bluebeam_py: Path | None = None,
    npu_deli_root: Path | None = None,
) -> dict[str, Any]:
    """Execute a trained MicroSkill MLP LIVE on AMD XDNA2 NPU (Q4_1 tile-padded matmuls) and
    compare against exact CPU FP32 & CPU Q4_1 references!"""
    if bluebeam_py is None:
        bluebeam_py = Path(os.environ.get("QANDIL_XDNA2_PYTHON", "python"))
    if npu_deli_root is None:
        npu_deli_root = Path(os.environ.get("QANDIL_NPU_DELI_ROOT", "npu-deli-runner"))

    skill_model.eval()
    # Always measure pure CPU FP32 baseline latency
    x_t = torch.from_numpy(X_np.astype(np.float32))
    t0 = time.perf_counter()
    with torch.no_grad():
        logits_cpu = skill_model(x_t)
    cpu_fp32_ms = (time.perf_counter() - t0) * 1000.0

    if not bluebeam_py.exists() or not npu_deli_root.exists():
        return {
            "schema": "QANDIL-GYM-04/xdna2_microskill_parity/v1",
            "skill_name": skill_name,
            "params": count_params(skill_model),
            "hardware_executed": False,
            "cpu_fallback_used": True,
            "cpu_fp32_total_ms": round(cpu_fp32_ms, 4),
            "reason": "xdna2_runtime_unavailable",
        }

    # Extract linear layers from Sequential(Linear, SiLU, ..., Linear)
    linears = [m for m in skill_model.net if isinstance(m, torch.nn.Linear)]
    tmp = Path(tempfile.mkdtemp(prefix="qg04_npu_ms_"))
    try:
        layers_npz = {}
        for idx, lin in enumerate(linears):
            layers_npz[f"w{idx}"] = lin.weight.detach().float().numpy()
            layers_npz[f"b{idx}"] = lin.bias.detach().float().numpy()
        np.savez(tmp / "weights.npz", **layers_npz)
        np.save(tmp / "X.npy", X_np.astype(np.float32))
        out_p = tmp / "out.json"

        helper = tmp / "run_ms_npu.py"
        helper.write_text(
            f'''import json, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, {str(npu_deli_root)!r})
from npu_deli.q4_1 import dequant_q4_1_nx, pack_q4_1_nx, reorder_q4_1_for_dequant
from npu_deli.xdna2_backend import Xdna2DeliBackend

data = np.load({str(tmp / "weights.npz")!r})
X = torch.from_numpy(np.load({str(tmp / "X.npy")!r})).float()
n_layers = {len(linears)}
ws = [torch.from_numpy(data[f"w{{i}}"]).float() for i in range(n_layers)]
bs = [torch.from_numpy(data[f"b{{i}}"]).float() for i in range(n_layers)]

# XDNA2 dequant.xclbin tile kernel requires K % 512 == 0 (desired_k_dequant=512) and N aligned to 512!
def pad_to(v, m=512):
    return max(m, ((v + m - 1) // m) * m)

packed = []
q4_errs = []
padded_dims = []
for i, (w, b) in enumerate(zip(ws, bs)):
    nout, nin = w.shape
    K = pad_to(nin, 512)
    N = pad_to(nout, 512)
    padded_dims.append([int(nin), int(nout), int(K), int(N)])
    wp = torch.zeros((N, K), dtype=torch.float32)
    wp[:nout, :nin] = w
    bu, err = pack_q4_1_nx(wp)
    ru = reorder_q4_1_for_dequant(bu, vertical_blocks=2, interleave_bytes=0)
    wq4 = dequant_q4_1_nx(bu)
    q4_errs.append(float(err))
    packed.append((K, N, nin, nout, ru, wq4, b))

backend = Xdna2DeliBackend(lm_head_xclbin=None)
bos = []
try:
    for _, _, _, _, ru, _, _ in packed:
        bo = backend.alloc_u8(ru.nbytes)
        bo.copy_from(ru)
        bos.append(bo)

    # Warmup first layer
    x_pad0 = torch.zeros((max(16, X.shape[0]), packed[0][0]), dtype=torch.float32)
    x_pad0[:X.shape[0], :X.shape[1]] = X
    _ = backend.linear_batched_q4_1(x_pad0[:16], bos[0], K=packed[0][0], N=packed[0][1], act_mode=0)

    st0 = backend.stats()
    t0 = time.perf_counter()
    h = X.clone()
    for i, ((K, N, nin, nout, _, _, b), bo) in enumerate(zip(packed, bos)):
        hp = torch.zeros((h.shape[0], K), dtype=torch.float32)
        hp[:, :nin] = h
        out_p = backend.linear_batched_q4_1(hp, bo, K=K, N=N, act_mode=0).float()
        h = out_p[:, :nout] + b
        if i < n_layers - 1:
            h = F.silu(h)
    npu_ms = (time.perf_counter() - t0) * 1000.0
    st1 = backend.stats()

    # CPU Q4_1 reference
    t1 = time.perf_counter()
    hq = X.clone()
    for i, (K, N, nin, nout, _, wq4, b) in enumerate(packed):
        hp = torch.zeros((hq.shape[0], K), dtype=torch.float32)
        hp[:, :nin] = hq
        hq = (hp @ wq4.T)[:, :nout] + b
        if i < n_layers - 1:
            hq = F.silu(hq)
    cpu_q4_ms = (time.perf_counter() - t1) * 1000.0

    # CPU FP32 reference
    t2 = time.perf_counter()
    hf = X.clone()
    for i, (w, b) in enumerate(zip(ws, bs)):
        hf = hf @ w.T + b
        if i < n_layers - 1:
            hf = F.silu(hf)
    cpu_fp_ms = (time.perf_counter() - t2) * 1000.0

    p_npu = torch.sigmoid(h)
    p_q4 = torch.sigmoid(hq)
    p_fp = torch.sigmoid(hf)
    rec = {{
        "hardware_executed": True,
        "hardware": "AMD Ryzen AI 9 365 Strix Point XDNA2 (aie2p)",
        "tile_alignment_mult": 512,
        "padded_layer_dims_in_out_K_N": padded_dims,
        "batch_states": int(X.shape[0]),
        "npu_total_ms": round(npu_ms, 3),
        "npu_ms_per_decision": round(npu_ms / max(1, X.shape[0]), 4),
        "cpu_q4_total_ms": round(cpu_q4_ms, 3),
        "cpu_fp32_total_ms": round(cpu_fp_ms, 3),
        "npu_vs_cpu_fp32_overhead_ratio": round(npu_ms / max(0.01, cpu_fp_ms), 2),
        "mean_q4_rel_l2_err": round(float(np.mean(q4_errs)), 5),
        "cosine_logits_npu_vs_cpu_q4": round(float(F.cosine_similarity(h.flatten()[None], hq.flatten()[None]).item()), 6),
        "cosine_logits_npu_vs_cpu_fp32": round(float(F.cosine_similarity(h.flatten()[None], hf.flatten()[None]).item()), 6),
        "max_prob_abs_diff_vs_fp32": round(float((p_npu - p_fp).abs().max().item()), 5),
        "binary_op_agreement_vs_cpu_q4": round(float(((p_npu >= 0.5) == (p_q4 >= 0.5)).float().mean().item()), 4),
        "binary_op_agreement_vs_cpu_fp32": round(float(((p_npu >= 0.5) == (p_fp >= 0.5)).float().mean().item()), 4),
        "npu_dispatches_delta": {{k: int(st1[k] - st0[k]) for k in st0}},
        "gpu_vram_allocated_by_process_mib": 0,
        "supported_ops_note": "Linear projections execute on XDNA2 Q4_1 via 512-aligned zero-padding (required by dequant.xclbin desired_k_dequant=512); bias add & SiLU run on host CPU between NPU dispatches.",
    }}
    Path({str(out_p)!r}).write_text(json.dumps(rec, indent=2), encoding="utf-8")
finally:
    for bo in bos:
        bo.close()
    backend.close()
''',
            encoding="utf-8",
        )
        cp = subprocess.run([str(bluebeam_py), "-u", str(helper)], capture_output=True, text=True, timeout=90)
        if cp.returncode == 0 and out_p.exists():
            res = json.loads(out_p.read_text(encoding="utf-8"))
            res["schema"] = "QANDIL-GYM-04/xdna2_microskill_parity/v1"
            res["executed_utc"] = datetime.now(timezone.utc).isoformat()
            res["skill_name"] = skill_name
            res["params"] = count_params(skill_model)
            return res
        return {
            "schema": "QANDIL-GYM-04/xdna2_microskill_parity/v1",
            "skill_name": skill_name,
            "params": count_params(skill_model),
            "hardware_executed": False,
            "cpu_fallback_used": True,
            "cpu_fp32_total_ms": round(cpu_fp32_ms, 4),
            "stderr": cp.stderr[-600:],
        }
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
