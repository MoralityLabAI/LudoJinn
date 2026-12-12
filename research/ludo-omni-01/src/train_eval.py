"""Phase 1B: Matched-Budget Training & Evaluation Suite for `Rhine-AI/basil-1b` Modality Ablations.

Modes:
  - `smoke64`: 64-transition pre-training smoke (VRAM/RSS/tok/s, finite grads, zero base drift, reload parity).
  - `train_dev`: Train Arms A/B/C/D/E across seeds [17, 29, 41] for 256 matched optimizer steps (resumable!),
                 evaluate Arm F controls + all trained arms on `dev`, `dev_pert`, and closed-loop `dev` rollouts,
                 and freeze the dev-selected incumbent adapter BEFORE touching sealed confirmation!
  - `confirm_sealed`: Verify `confirmation_seal.json`, then run ONE untouched readout of all frozen arms on
                      sealed `confirm` (512 transitions), `confirm_pert` (160), and 32 closed-loop episodes,
                      computing family-/root-clustered paired 95% CIs & sign-flip p-values.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from .basil_player import (
    BASIL_MODEL_ID,
    BASIL_REVISION,
    BasilMultimodalPlayer,
    build_basil_player,
    compute_base_weight_digest,
    load_base_basil_model,
)
from .env_world import ACTION_TO_IDX, ACTION_VOCAB, sha256_json, solve_public_pomdp_q_values
from .eval_metrics import (
    evaluate_closed_loop_rollouts,
    evaluate_transition_predictions,
    paired_cluster_bootstrap_ci,
    render_state_png_bytes_fast,
    scripted_greedy_heuristic_policy,
    scripted_random_legal_policy,
)
from .renderer import extract_spatial_tile_features

ARMS_TRAINABLE = ("text_only", "image_only", "fused_spatial", "fused_wemm", "fused_wemm_shuffled")
SEEDS = (17, 29, 41)


def _rss_gib() -> float:
    try:
        import resource  # type: ignore
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024), 3)
    except ImportError:
        try:
            import ctypes
            from ctypes import wintypes

            class _PMC(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pmc = _PMC()
            pmc.cb = ctypes.sizeof(_PMC)
            k32 = ctypes.windll.kernel32
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi = ctypes.windll.psapi
            psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(_PMC), wintypes.DWORD]
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            h = k32.GetCurrentProcess()
            if psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
                return round(pmc.PeakWorkingSetSize / (1024 ** 3), 3)
        except Exception:
            pass
        return 0.0


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


class CachedSplitData:
    """Memory-mapped split loader with optional label-independent split-internal WeMM permutation (Arm E)."""

    def __init__(self, split_dir: Path, *, shuffle_wemm_seed: int | None = None):
        self.split_dir = split_dir
        self.records = _load_jsonl(split_dir / "transitions.jsonl")
        self.n = len(self.records)
        self.spatial_pix = np.load(split_dir / "spatial_tile_fp16.npy", mmap_mode="r")
        vgrid_p = split_dir / "wemm_vis_grid_6x6x32_fp16.npy"
        self.spatial_vgrid = np.load(vgrid_p, mmap_mode="r") if vgrid_p.exists() else None
        self.wemm_img = np.load(split_dir / "wemm_image_512_fp16.npy", mmap_mode="r")
        self.wemm_txt = np.load(split_dir / "wemm_text_512_fp16.npy", mmap_mode="r")
        self.wemm_perm: np.ndarray | None = None
        if shuffle_wemm_seed is not None:
            # Label-independent split-internal permutation (Arm E causal control!)
            rng = np.random.default_rng(int(shuffle_wemm_seed))
            perm = rng.permutation(self.n)
            # Ensure virtually no fixed points
            if self.n > 1:
                fixed = np.where(perm == np.arange(self.n))[0]
                for fi in fixed:
                    sw = (fi + 1) % self.n
                    perm[fi], perm[sw] = perm[sw], perm[fi]
            self.wemm_perm = perm

        self.legal_masks = np.array([r["legal_mask"] for r in self.records], dtype=np.float32)
        self.best_idx = np.array([r["best_action_idx"] for r in self.records], dtype=np.int64)
        self.q_matrix = np.full((self.n, len(ACTION_VOCAB)), -1e4, dtype=np.float32)
        for i, r in enumerate(self.records):
            for a, qv in r["q_values"].items():
                self.q_matrix[i, ACTION_TO_IDX[a]] = float(qv)

    def get_batch(self, indices: np.ndarray, device: str = "cuda") -> dict[str, Any]:
        texts = [self.records[int(i)]["public_text"] for i in indices]
        sp = torch.from_numpy(np.array(self.spatial_pix[indices], copy=True)).to(device)
        vg = torch.from_numpy(np.array(self.spatial_vgrid[indices], copy=True)).to(device) if self.spatial_vgrid is not None else None
        w_idx = self.wemm_perm[indices] if self.wemm_perm is not None else indices
        wi = torch.from_numpy(np.array(self.wemm_img[w_idx], copy=True)).to(device)
        wt = torch.from_numpy(np.array(self.wemm_txt[w_idx], copy=True)).to(device)
        return {
            "texts": texts,
            "spatial_pix": sp,
            "spatial_vgrid": vg,
            "wemm_img": wi,
            "wemm_txt": wt,
            "legal_mask": torch.from_numpy(self.legal_masks[indices]).to(device),
            "best_idx": torch.from_numpy(self.best_idx[indices]).to(device),
            "q_matrix": torch.from_numpy(self.q_matrix[indices]).to(device),
        }


def compute_policy_loss(
    logits: torch.Tensor,       # (B, 7)
    legal_mask: torch.Tensor,   # (B, 7) in {0,1}
    best_idx: torch.Tensor,     # (B,)
    q_matrix: torch.Tensor,     # (B, 7)
) -> torch.Tensor:
    """Unbiased exact public-POMDP policy loss:
      1. Soft Q-distribution KL over all legal actions (temp=0.35 -> equal weight on tied optimal actions,
         eliminating arbitrary ACTION_VOCAB tie-break bias toward UP!).
      2. Multi-optimal acceptable-set NLL (`-log sum_{a: v*-Q(a)<=0.25} p(a)`).
      3. Mild illegal-action probability mass suppression on unmasked logits."""
    masked_logits = logits.masked_fill(legal_mask < 0.5, -1e4)
    log_p = F.log_softmax(masked_logits, dim=-1)
    p_legal = F.softmax(masked_logits, dim=-1)

    q_masked = q_matrix.masked_fill(legal_mask < 0.5, -1e4)
    v_star = q_masked.max(dim=-1, keepdim=True).values
    # Exact tie-unbiased Q target over legal actions
    q_prob = F.softmax((q_masked - v_star) / 0.35, dim=-1)
    kl_loss = F.kl_div(log_p, q_prob, reduction="batchmean")

    # Multi-optimal acceptable-set NLL: rewards putting probability mass on ANY public-POMDP optimal action!
    acc_mask = ((v_star - q_masked) <= 0.251) & (legal_mask > 0.5)
    acc_prob_sum = (p_legal * acc_mask.float()).sum(dim=-1).clamp(min=1e-6)
    acc_nll = -acc_prob_sum.log().mean()

    raw_probs = F.softmax(logits, dim=-1)
    illegal_mass = (raw_probs * (1.0 - legal_mask)).sum(dim=-1).mean()
    return kl_loss + 0.50 * acc_nll + 0.25 * illegal_mass


@torch.inference_mode()
def predict_split_logits(
    player: BasilMultimodalPlayer,
    data: CachedSplitData,
    *,
    batch_size: int = 32,
    device: str = "cuda",
    noise_seed: int = 1337,
) -> np.ndarray:
    player.eval()
    all_logits: list[np.ndarray] = []
    for start in range(0, data.n, batch_size):
        idx = np.arange(start, min(data.n, start + batch_size))
        b = data.get_batch(idx, device=device)
        tok, valid = player.encode_texts(b["texts"], device=device)
        with torch.amp.autocast("cuda", dtype=player.compute_dtype):
            logits = player(
                tok, valid,
                spatial_pix=b["spatial_pix"],
                spatial_vgrid=b["spatial_vgrid"],
                wemm_img=b["wemm_img"],
                wemm_txt=b["wemm_txt"],
                noise_seed=noise_seed,
            )
        all_logits.append(logits.float().cpu().numpy())
    return np.concatenate(all_logits, axis=0)


class LiveRolloutFeatureProvider:
    """Provides spatial & WeMM features during closed-loop interactive rollouts.
    Checks exact split cache first; for novel visited states, renders exact pixels live via
    `render_state_png_bytes_fast` and looks up nearest same-root cached WeMM/vgrid frame (or
    uses an optional inference-only WeMM encoder if explicitly provided — NEVER during training!)."""

    def __init__(self, split_data: CachedSplitData, *, shuffled_wemm: bool = False):
        self.data = split_data
        self.shuffled_wemm = shuffled_wemm
        # Build per-root lookup of (state_sig -> idx) and per-root spatial arrays (strictly within this split!)
        self.by_sig: dict[tuple, int] = {}
        self.by_root_indices: dict[str, list[int]] = {}
        for i, r in enumerate(split_data.records):
            st = r["simulator_state"]
            sig = (
                r["root_id"], st["rule_mode"], int(st["px"]), int(st["py"]), int(st["turn"]),
                int(st["energy"]), int(st["shards"]), int(st["crystals_mask"]), int(st["shrines_mask"]), bool(st["revealed"]),
            )
            self.by_sig[sig] = i
            self.by_root_indices.setdefault(r["root_id"], []).append(i)
        self.exact_hits = 0
        self.nearest_hits = 0

    def get_features(self, world: dict[str, Any], state: dict[str, Any], pub_obs: dict[str, Any]) -> dict[str, np.ndarray]:
        png = render_state_png_bytes_fast(pub_obs["public_render_state"], perturbation="clean")
        sp_live = extract_spatial_tile_features(png)  # (6, 6, 12) fp16
        sig = (
            world["root_id"], state["rule_mode"], int(state["px"]), int(state["py"]), int(state["turn"]),
            int(state["energy"]), int(state["shards"]), int(state["crystals_mask"]), int(state["shrines_mask"]), bool(state["revealed"]),
        )
        idx = self.by_sig.get(sig)
        if idx is not None:
            self.exact_hits += 1
        else:
            self.nearest_hits += 1
            cand_idxs = self.by_root_indices[world["root_id"]]
            cands_sp = np.asarray(self.data.spatial_pix[cand_idxs], dtype=np.float32).reshape(len(cand_idxs), -1)
            q_sp = sp_live.astype(np.float32).reshape(1, -1)
            best_j = int(np.argmin(np.sum((cands_sp - q_sp) ** 2, axis=1)))
            idx = cand_idxs[best_j]

        w_idx = int(self.data.wemm_perm[idx]) if (self.shuffled_wemm and self.data.wemm_perm is not None) else idx
        vg = np.array(self.data.spatial_vgrid[idx], copy=True) if self.data.spatial_vgrid is not None else None
        return {
            "spatial_pix": sp_live,
            "spatial_vgrid": vg,
            "wemm_img": np.array(self.data.wemm_img[w_idx], copy=True),
            "wemm_txt": np.array(self.data.wemm_txt[w_idx], copy=True),
        }


def run_player_closed_loop_rollouts(
    player: BasilMultimodalPlayer,
    worlds: list[dict[str, Any]],
    split_data: CachedSplitData,
    *,
    device: str = "cuda",
    shuffled_wemm: bool = False,
) -> dict[str, Any]:
    player.eval()
    feat_prov = LiveRolloutFeatureProvider(split_data, shuffled_wemm=shuffled_wemm)

    @torch.inference_mode()
    def _act(world, state, pub_obs):
        f = feat_prov.get_features(world, state, pub_obs)
        tok, valid = player.encode_texts([pub_obs["public_text"]], device=device)
        sp = torch.from_numpy(f["spatial_pix"][None]).to(device)
        vg = torch.from_numpy(f["spatial_vgrid"][None]).to(device) if f["spatial_vgrid"] is not None else None
        wi = torch.from_numpy(f["wemm_img"][None]).to(device)
        wt = torch.from_numpy(f["wemm_txt"][None]).to(device)
        with torch.amp.autocast("cuda", dtype=player.compute_dtype):
            logits = player(tok, valid, spatial_pix=sp, spatial_vgrid=vg, wemm_img=wi, wemm_txt=wt, noise_seed=1337)[0].float().cpu().numpy()
        leg_mask = np.asarray(pub_obs["legal_mask"], dtype=np.float32)
        raw_pred = int(np.argmax(logits))
        was_invalid = bool(leg_mask[raw_pred] < 0.5)
        masked = np.where(leg_mask > 0.5, logits, -1e9)
        chosen = ACTION_VOCAB[int(np.argmax(masked))]
        return chosen, was_invalid

    res = evaluate_closed_loop_rollouts(worlds, _act)
    res["rollout_cache_exact_hits"] = feat_prov.exact_hits
    res["rollout_cache_nearest_hits"] = feat_prov.nearest_hits
    return res


@torch.inference_mode()
def evaluate_arm_f_controls(
    basil_dir: Path,
    worlds: list[dict[str, Any]],
    split_data: CachedSplitData,
    pert_data: CachedSplitData,
    *,
    device: str = "cuda",
) -> dict[str, Any]:
    """Evaluate Arm F controls: Frozen Basil-1B zero-shot LM + random legal + greedy heuristic + POMDP ceiling."""
    out: dict[str, Any] = {}

    # 1. Scripted legal random
    rng = random.Random(20261211)
    rand_logits = np.zeros((split_data.n, len(ACTION_VOCAB)), dtype=np.float32)
    for i, r in enumerate(split_data.records):
        rand_logits[i] = rng.random() * 0.01
        chosen = rng.choice(r["legal_actions"])
        rand_logits[i, ACTION_TO_IDX[chosen]] = 5.0
    rand_pert_logits = np.zeros((pert_data.n, len(ACTION_VOCAB)), dtype=np.float32)
    for i, r in enumerate(pert_data.records):
        chosen = rng.choice(r["legal_actions"])
        rand_pert_logits[i, ACTION_TO_IDX[chosen]] = 5.0
    out["F_scripted_legal_random"] = {
        "transitions": evaluate_transition_predictions(split_data.records, rand_logits),
        "perturbations": evaluate_transition_predictions(pert_data.records, rand_pert_logits),
        "rollouts": evaluate_closed_loop_rollouts(worlds, lambda w, st, pub: (scripted_random_legal_policy(w, st, rng), False)),
    }

    # 2. Scripted greedy heuristic
    by_root = {w["root_id"]: w for w in worlds}
    heur_logits = np.full((split_data.n, len(ACTION_VOCAB)), -5.0, dtype=np.float32)
    for i, r in enumerate(split_data.records):
        act = scripted_greedy_heuristic_policy(by_root[r["root_id"]], r["simulator_state"])
        heur_logits[i, ACTION_TO_IDX[act]] = 5.0
    heur_pert_logits = np.full((pert_data.n, len(ACTION_VOCAB)), -5.0, dtype=np.float32)
    for i, r in enumerate(pert_data.records):
        act = scripted_greedy_heuristic_policy(by_root[r["root_id"]], r["simulator_state"])
        heur_pert_logits[i, ACTION_TO_IDX[act]] = 5.0
    out["F_scripted_heuristic"] = {
        "transitions": evaluate_transition_predictions(split_data.records, heur_logits),
        "perturbations": evaluate_transition_predictions(pert_data.records, heur_pert_logits),
        "rollouts": evaluate_closed_loop_rollouts(worlds, lambda w, st, pub: (scripted_greedy_heuristic_policy(w, st), False)),
    }

    # 3. Exact public-information POMDP optimal ceiling
    opt_logits = split_data.q_matrix.copy()
    opt_pert_logits = pert_data.q_matrix.copy()
    out["F_scripted_pomdp_ceiling"] = {
        "transitions": evaluate_transition_predictions(split_data.records, opt_logits),
        "perturbations": evaluate_transition_predictions(pert_data.records, opt_pert_logits),
        "rollouts": evaluate_closed_loop_rollouts(worlds, lambda w, st, pub: (solve_public_pomdp_q_values(w, st)["best_action"], False)),
    }

    # 4. Frozen Base Basil-1B zero-shot LM action scoring (ZERO fine-tuning!)
    basil, tok = load_base_basil_model(basil_dir, device=device, quantize_4bit=False, compute_dtype=torch.bfloat16)
    basil.eval()
    action_first_tok = [tok.encode_text(a)[0] for a in ACTION_VOCAB]

    def _score_frozen_texts(texts: list[str]) -> np.ndarray:
        res_chunks = []
        pad_id = tok.pad_id
        for start in range(0, len(texts), 32):
            batch_t = [t + " Optimal action:" for t in texts[start : start + 32]]
            seqs = [tok.encode_text(t)[:120] for t in batch_t]
            ml = max(len(s) for s in seqs)
            ids = torch.full((len(seqs), ml), pad_id, dtype=torch.long, device=device)
            valid = torch.zeros((len(seqs), ml), dtype=torch.bool, device=device)
            last_idx = []
            for bi, s in enumerate(seqs):
                ids[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                valid[bi, : len(s)] = True
                last_idx.append(len(s) - 1)
            B, S = ids.shape
            pos = torch.arange(S, device=device).unsqueeze(0).expand(B, S)
            attn_mask = valid[:, None, None, :].expand(B, 1, S, S)
            sigma = torch.zeros((B, 1), device=device, dtype=torch.float32)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = basil.backbone.tok_embeddings(ids)
                cond = basil.backbone.conditioning(sigma).expand(B, S, -1)
                h_out = basil.backbone(h, pos, cond, attn_mask, n_loops=4, noise_seed=1337)
                pooled = h_out[torch.arange(B, device=device), torch.tensor(last_idx, device=device)]
                lm_logits = basil.backbone.output(pooled)
                act_logits = lm_logits[:, action_first_tok].float().cpu().numpy()
            res_chunks.append(act_logits)
        return np.concatenate(res_chunks, axis=0)

    fz_logits = _score_frozen_texts([r["public_text"] for r in split_data.records])
    fz_pert_logits = _score_frozen_texts([r["public_text"] for r in pert_data.records])

    def _frozen_act(w, st, pub):
        sc = _score_frozen_texts([pub["public_text"]])[0]
        lm = np.asarray(pub["legal_mask"], dtype=np.float32)
        was_inv = bool(lm[int(np.argmax(sc))] < 0.5)
        chosen = ACTION_VOCAB[int(np.argmax(np.where(lm > 0.5, sc, -1e9)))]
        return chosen, was_inv

    out["F_frozen_basil"] = {
        "transitions": evaluate_transition_predictions(split_data.records, fz_logits),
        "perturbations": evaluate_transition_predictions(pert_data.records, fz_pert_logits),
        "rollouts": evaluate_closed_loop_rollouts(worlds, _frozen_act),
    }

    del basil
    gc.collect()
    torch.cuda.empty_cache()
    return out


def run_smoke64(basil_dir: Path, work_root: Path, receipts_dir: Path, device: str = "cuda") -> dict[str, Any]:
    """Pre-training 64-transition smoke on RTX 5080 verifying VRAM, grads, zero base drift, and reload parity."""
    _seed_everything(17)
    train_data = CachedSplitData(work_root / "train")
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    player = build_basil_player(
        basil_dir, arm="fused_wemm", lora_r=8, lora_alpha=16.0,
        use_vgrid=(train_data.spatial_vgrid is not None),
        quantize_4bit=False, compute_dtype=torch.bfloat16,
        gradient_checkpointing=True, n_loops=4, device=device,
    )
    base_digest_pre = compute_base_weight_digest(player.basil)
    # Run smoke64 with differential projector/LoRA LR matching train_dev
    lora_params = [p for n, p in player.named_parameters() if p.requires_grad and ("lora_A" in n or "lora_B" in n)]
    head_params = [p for n, p in player.named_parameters() if p.requires_grad and not ("lora_A" in n or "lora_B" in n)]
    opt = torch.optim.AdamW([{"params": lora_params, "lr": 3e-4}, {"params": head_params, "lr": 9e-4}], weight_decay=0.01)

    losses: list[float] = []
    grad_norms: list[float] = []
    total_tokens = 0
    sub_idx = np.arange(64)
    player.train()
    for step in range(8):
        batch_idx = sub_idx[(step * 8) % 64 : (step * 8) % 64 + 8]
        b = train_data.get_batch(batch_idx, device=device)
        tok, valid = player.encode_texts(b["texts"], device=device)
        total_tokens += int(valid.sum().item()) + 42 * len(batch_idx)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = player(
                tok, valid,
                spatial_pix=b["spatial_pix"], spatial_vgrid=b["spatial_vgrid"],
                wemm_img=b["wemm_img"], wemm_txt=b["wemm_txt"],
                noise_seed=1000 + step,
            )
            loss = compute_policy_loss(logits, b["legal_mask"], b["best_idx"], b["q_matrix"])
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_([p for p in player.parameters() if p.requires_grad], 1.0).item())
        assert math.isfinite(gn) and gn > 0.0, f"Invalid grad norm: {gn}"
        opt.step()
        losses.append(round(float(loss.item()), 4))
        grad_norms.append(round(gn, 4))

    wall_s = time.perf_counter() - t0
    base_digest_post = compute_base_weight_digest(player.basil)
    assert base_digest_pre == base_digest_post, "CRITICAL: Base Basil-1B weights drifted during LoRA training!"

    # Adapter save & exact reload parity test
    smoke_ckpt = work_root / "checkpoints" / "smoke64_tmp"
    save_meta = player.save_adapter(smoke_ckpt, meta={"smoke": True})
    player.eval()
    b0 = train_data.get_batch(np.arange(8), device=device)
    tok0, val0 = player.encode_texts(b0["texts"], device=device)
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        ref_logits = player(tok0, val0, spatial_pix=b0["spatial_pix"], spatial_vgrid=b0["spatial_vgrid"], wemm_img=b0["wemm_img"], wemm_txt=b0["wemm_txt"], noise_seed=1337).float().cpu()

    # Zero trainable weights then reload from safetensors and confirm exact parity!
    with torch.no_grad():
        for p in player.parameters():
            if p.requires_grad:
                p.zero_()
    player.load_adapter(smoke_ckpt)
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        rel_logits = player(tok0, val0, spatial_pix=b0["spatial_pix"], spatial_vgrid=b0["spatial_vgrid"], wemm_img=b0["wemm_img"], wemm_txt=b0["wemm_txt"], noise_seed=1337).float().cpu()
    max_reload_diff = float((ref_logits - rel_logits).abs().max().item())
    assert max_reload_diff < 1e-4, f"Adapter reload parity failed: max_diff={max_reload_diff}"

    receipt = {
        "schema": "LUDO-OMNI-01/phase1b_smoke64_receipt/v1",
        "executed_utc": datetime.now(timezone.utc).isoformat(),
        "base_model_id": BASIL_MODEL_ID,
        "base_revision": BASIL_REVISION,
        "arm": "fused_wemm",
        "n_transitions": 64,
        "steps": 8,
        "batch_size": 8,
        "trainable_params": player.trainable_parameter_count(),
        "total_params": player.total_parameter_count(),
        "losses": losses,
        "grad_norms": grad_norms,
        "all_grads_finite_nonzero": True,
        "base_weight_digest_pre": base_digest_pre,
        "base_weight_digest_post": base_digest_post,
        "zero_base_weight_drift": (base_digest_pre == base_digest_post),
        "reload_max_abs_diff": round(max_reload_diff, 7),
        "adapter_bytes": save_meta["adapter_bytes"],
        "peak_vram_allocated_gib": round(torch.cuda.max_memory_allocated() / 1024**3, 3),
        "peak_vram_reserved_gib": round(torch.cuda.max_memory_reserved() / 1024**3, 3),
        "host_rss_gib": _rss_gib(),
        "wall_s": round(wall_s, 2),
        "steps_per_s": round(8 / max(0.01, wall_s), 2),
        "tokens_per_s": round(total_tokens / max(0.01, wall_s), 1),
    }
    receipts_dir.mkdir(parents=True, exist_ok=True)
    (receipts_dir / "phase1b_smoke64.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(
        f"[Smoke-64 PASS] losses={losses[0]}->{losses[-1]} peak_alloc={receipt['peak_vram_allocated_gib']} GiB "
        f"zero_drift={receipt['zero_base_weight_drift']} reload_diff={receipt['reload_max_abs_diff']}",
        flush=True,
    )
    del player, opt
    gc.collect()
    torch.cuda.empty_cache()
    return receipt


def train_single_arm_seed(
    basil_dir: Path,
    work_root: Path,
    arm: str,
    seed: int,
    *,
    steps: int = 256,
    batch_size: int = 16,
    lr: float = 2.5e-4,
    step_sleep: float = 0.01,
    device: str = "cuda",
) -> dict[str, Any]:
    ckpt_dir = work_root / "checkpoints" / f"{arm}_s{seed}"
    eval_path = ckpt_dir / "dev_eval.json"
    if eval_path.exists() and (ckpt_dir / "adapter.safetensors").exists():
        print(f"  [Resume HIT] {arm} seed={seed} already complete.", flush=True)
        return json.loads(eval_path.read_text(encoding="utf-8"))

    _seed_everything(seed)
    shuf_seed = (7700 + seed) if arm == "fused_wemm_shuffled" else None
    train_data = CachedSplitData(work_root / "train", shuffle_wemm_seed=shuf_seed)
    dev_data = CachedSplitData(work_root / "dev", shuffle_wemm_seed=(8800 + seed) if arm == "fused_wemm_shuffled" else None)
    dev_pert_data = CachedSplitData(work_root / "dev_pert", shuffle_wemm_seed=(9900 + seed) if arm == "fused_wemm_shuffled" else None)
    dev_worlds = json.loads((work_root / "worlds_dev.json").read_text(encoding="utf-8"))

    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    player = build_basil_player(
        basil_dir, arm=arm, lora_r=8, lora_alpha=16.0,
        use_vgrid=(train_data.spatial_vgrid is not None),
        quantize_4bit=False, compute_dtype=torch.bfloat16,
        gradient_checkpointing=True, n_loops=4, device=device,
    )
    base_digest_pre = compute_base_weight_digest(player.basil)

    lora_params = [p for n, p in player.named_parameters() if p.requires_grad and ("lora_A" in n or "lora_B" in n)]
    head_params = [p for n, p in player.named_parameters() if p.requires_grad and not ("lora_A" in n or "lora_B" in n)]
    trainable = lora_params + head_params
    opt = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": lr},
            {"params": head_params, "lr": lr * 2.5},
        ],
        weight_decay=0.01,
    )

    def _lr_mult(step_i: int) -> float:
        warmup = 16
        if step_i < warmup:
            return float(step_i + 1) / warmup
        prog = (step_i - warmup) / max(1, steps - warmup)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_mult)
    rng = np.random.default_rng(seed * 1009 + 7)
    order = rng.permutation(train_data.n)
    cursor = 0
    total_tokens = 0
    loss_hist: list[float] = []
    start_step = 0

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    partial_p = ckpt_dir / "_partial_state.pt"
    if partial_p.exists():
        try:
            st_p = torch.load(partial_p, map_location="cpu", weights_only=False)
            player.load_state_dict(st_p["adapter"], strict=False)
            opt.load_state_dict(st_p["opt"])
            for ov in opt.state.values():
                for ok, oval in ov.items():
                    if torch.is_tensor(oval):
                        ov[ok] = oval.to(device)
            sched.load_state_dict(st_p["sched"])
            start_step = int(st_p["step"])
            cursor = int(st_p["cursor"])
            order = st_p["order"]
            loss_hist = list(st_p["loss_hist"])
            total_tokens = int(st_p["total_tokens"])
            print(f"  [Partial Resume] {arm} s={seed} from step {start_step}/{steps}", flush=True)
        except Exception:
            start_step = 0

    player.train()
    micro_bs = min(8, batch_size)
    grad_accum = max(1, batch_size // micro_bs)
    for step in range(start_step, steps):
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for acc_i in range(grad_accum):
            if cursor + micro_bs > train_data.n:
                order = rng.permutation(train_data.n)
                cursor = 0
            b_idx = order[cursor : cursor + micro_bs]
            cursor += micro_bs

            b = train_data.get_batch(b_idx, device=device)
            tok, valid = player.encode_texts(b["texts"], device=device)
            total_tokens += int(valid.sum().item()) + (41 if player.use_wemm else (36 if player.use_spatial else 0)) * micro_bs

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = player(
                    tok, valid,
                    spatial_pix=b["spatial_pix"], spatial_vgrid=b["spatial_vgrid"],
                    wemm_img=b["wemm_img"], wemm_txt=b["wemm_txt"],
                    noise_seed=seed * 10000 + step * 10 + acc_i,
                )
                loss = compute_policy_loss(logits, b["legal_mask"], b["best_idx"], b["q_matrix"]) / float(grad_accum)
            loss.backward()
            step_loss += float(loss.item())
            if device == "cuda":
                torch.cuda.synchronize()
        gn = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
        assert math.isfinite(gn), f"Non-finite grad at {arm} s{seed} step {step}"
        opt.step()
        sched.step()
        loss_hist.append(step_loss)
        if (step + 1) % 64 == 0 and (step + 1) < steps:
            tmp_pt = ckpt_dir / "_partial_state.tmp.pt"
            torch.save(
                {
                    "adapter": player.adapter_state_dict(),
                    "opt": opt.state_dict(),
                    "sched": sched.state_dict(),
                    "step": step + 1,
                    "cursor": cursor,
                    "order": order,
                    "loss_hist": loss_hist,
                    "total_tokens": total_tokens,
                },
                tmp_pt,
            )
            tmp_pt.replace(partial_p)
            print(f"    [{arm:19s} s={seed}] step {step+1:3d}/{steps} loss={np.mean(loss_hist[-16:]):.4f}", flush=True)
        if step_sleep > 0:
            time.sleep(step_sleep)
    if partial_p.exists():
        partial_p.unlink()

    train_wall = time.perf_counter() - t0
    base_digest_post = compute_base_weight_digest(player.basil)
    assert base_digest_pre == base_digest_post, "Base weights drifted!"

    # Save portable adapter + optimizer/scheduler/RNG state for resumable 3050 continuation!
    adapter_cfg = player.save_adapter(
        ckpt_dir,
        meta={"seed": seed, "steps": steps, "batch_size": batch_size, "lr": lr},
    )
    torch.save(
        {
            "optimizer": opt.state_dict(),
            "scheduler": sched.state_dict(),
            "step": steps,
            "seed": seed,
            "torch_rng": torch.get_rng_state(),
            "numpy_rng": rng.bit_generator.state,
        },
        ckpt_dir / "trainer_state.pt",
    )

    # Evaluate on dev, dev_pert, and 32 closed-loop dev episodes!
    dev_logits = predict_split_logits(player, dev_data, device=device)
    dev_pert_logits = predict_split_logits(player, dev_pert_data, device=device)
    dev_trans_eval = evaluate_transition_predictions(dev_data.records, dev_logits)
    dev_pert_eval = evaluate_transition_predictions(dev_pert_data.records, dev_pert_logits)
    dev_rollout_eval = run_player_closed_loop_rollouts(
        player, dev_worlds, dev_data, device=device, shuffled_wemm=(arm == "fused_wemm_shuffled")
    )

    peak_alloc = round(torch.cuda.max_memory_allocated() / 1024**3, 3)
    peak_res = round(torch.cuda.max_memory_reserved() / 1024**3, 3)

    res = {
        "arm": arm,
        "seed": seed,
        "steps": steps,
        "batch_size": batch_size,
        "lr": lr,
        "trainable_params": player.trainable_parameter_count(),
        "adapter_sha256": adapter_cfg["adapter_sha256"],
        "adapter_bytes": adapter_cfg["adapter_bytes"],
        "zero_base_weight_drift": True,
        "train_loss_first16": round(float(np.mean(loss_hist[:16])), 4),
        "train_loss_last16": round(float(np.mean(loss_hist[-16:])), 4),
        "train_wall_s": round(train_wall, 2),
        "steps_per_s": round(steps / max(0.01, train_wall), 2),
        "tokens_per_s": round(total_tokens / max(0.01, train_wall), 1),
        "peak_vram_allocated_gib": peak_alloc,
        "peak_vram_reserved_gib": peak_res,
        "host_rss_gib": _rss_gib(),
        "dev_transitions": dev_trans_eval,
        "dev_perturbations": dev_pert_eval,
        "dev_rollouts": dev_rollout_eval,
    }
    eval_path.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(
        f"  [DONE {arm:19s} s={seed}] loss={res['train_loss_first16']}->{res['train_loss_last16']} | "
        f"dev_acc={dev_trans_eval['overall']['legal_action_acc']:.4f} reg={dev_trans_eval['overall']['mean_regret']:.4f} | "
        f"roll_succ={dev_rollout_eval['terminal_success_rate']:.3f} score={dev_rollout_eval['mean_episode_score']:.2f} | "
        f"pert_acc={dev_pert_eval['overall']['legal_action_acc']:.4f} | peak={peak_alloc}GiB ({train_wall:.1f}s)",
        flush=True,
    )

    del player, opt, sched
    gc.collect()
    torch.cuda.empty_cache()
    return res


def _summarize_arm_across_seeds(runs: list[dict[str, Any]], prefix: str = "dev") -> dict[str, Any]:
    trans_key = f"{prefix}_transitions"
    pert_key = f"{prefix}_perturbations"
    roll_key = f"{prefix}_rollouts"
    return {
        "n_seeds": len(runs),
        "trainable_params": runs[0]["trainable_params"],
        "legal_action_acc_mean": round(float(np.mean([r[trans_key]["overall"]["legal_action_acc"] for r in runs])), 4),
        "legal_action_acc_std": round(float(np.std([r[trans_key]["overall"]["legal_action_acc"] for r in runs])), 4),
        "matched_info_acc_mean": round(float(np.mean([r[trans_key]["by_regime"]["matched_info"]["legal_action_acc"] for r in runs])), 4),
        "complementary_visual_acc_mean": round(float(np.mean([r[trans_key]["by_regime"]["complementary_visual"]["legal_action_acc"] for r in runs])), 4),
        "mean_regret_mean": round(float(np.mean([r[trans_key]["overall"]["mean_regret"] for r in runs])), 4),
        "unmasked_invalid_rate_mean": round(float(np.mean([r[trans_key]["overall"]["unmasked_invalid_rate"] for r in runs])), 4),
        "pert_acc_mean": round(float(np.mean([r[pert_key]["overall"]["legal_action_acc"] for r in runs])), 4),
        "pert_regret_mean": round(float(np.mean([r[pert_key]["overall"]["mean_regret"] for r in runs])), 4),
        "rollout_success_mean": round(float(np.mean([r[roll_key]["terminal_success_rate"] for r in runs])), 4),
        "rollout_score_mean": round(float(np.mean([r[roll_key]["mean_episode_score"] for r in runs])), 4),
        "rollout_step_regret_mean": round(float(np.mean([r[roll_key]["mean_step_regret"] for r in runs])), 4),
        "peak_vram_allocated_gib_max": round(float(max(r.get("peak_vram_allocated_gib", 0.0) for r in runs)), 3),
    }


def _avg_root_metric(runs: list[dict[str, Any]], section: str, metric: str) -> dict[str, float]:
    roots = sorted(runs[0][section]["by_root"].keys())
    return {rid: float(np.mean([r[section]["by_root"][rid][metric] for r in runs])) for rid in roots}


def _avg_family_metric(runs: list[dict[str, Any]], section: str, metric: str) -> dict[str, float]:
    fams = sorted(runs[0][section]["by_family"].keys())
    return {fid: float(np.mean([r[section]["by_family"][fid][metric] for r in runs])) for fid in fams}


def run_train_dev(basil_dir: Path, work_root: Path, receipts_dir: Path, steps: int = 256, device: str = "cuda") -> dict[str, Any]:
    dev_data = CachedSplitData(work_root / "dev")
    dev_pert_data = CachedSplitData(work_root / "dev_pert")
    dev_worlds = json.loads((work_root / "worlds_dev.json").read_text(encoding="utf-8"))

    arm_f_cache = work_root / "checkpoints" / "arm_f_dev.json"
    if arm_f_cache.exists():
        arm_f = json.loads(arm_f_cache.read_text(encoding="utf-8"))
    else:
        print("[Phase 1B] Evaluating Arm F controls on dev...", flush=True)
        arm_f = evaluate_arm_f_controls(basil_dir, dev_worlds, dev_data, dev_pert_data, device=device)
        arm_f_cache.parent.mkdir(parents=True, exist_ok=True)
        arm_f_cache.write_text(json.dumps(arm_f, indent=2) + "\n", encoding="utf-8")

    all_runs: dict[str, list[dict[str, Any]]] = {}
    for arm in ARMS_TRAINABLE:
        all_runs[arm] = []
        for seed in SEEDS:
            r = train_single_arm_seed(basil_dir, work_root, arm, seed, steps=steps, device=device)
            all_runs[arm].append(r)

    summary_by_arm = {arm: _summarize_arm_across_seeds(runs, "dev") for arm, runs in all_runs.items()}

    # Select best trainable arm & best individual checkpoint strictly on DEV!
    # Primary criterion: highest dev legal_action_acc, tie-break lowest dev mean_regret, highest rollout success
    best_arm = max(
        ARMS_TRAINABLE,
        key=lambda a: (
            summary_by_arm[a]["legal_action_acc_mean"],
            -summary_by_arm[a]["mean_regret_mean"],
            summary_by_arm[a]["rollout_success_mean"],
        ),
    )
    best_seed_run = max(
        all_runs[best_arm],
        key=lambda r: (
            r["dev_transitions"]["overall"]["legal_action_acc"],
            -r["dev_transitions"]["overall"]["mean_regret"],
            r["dev_rollouts"]["terminal_success_rate"],
        ),
    )

    paired_dev = {}
    for a1, a2 in (("fused_wemm", "text_only"), ("fused_wemm", "image_only"), ("fused_wemm", "fused_spatial"), ("fused_wemm", "fused_wemm_shuffled"), ("fused_spatial", "text_only")):
        paired_dev[f"{a1}_vs_{a2}"] = {
            "root_clustered_acc": paired_cluster_bootstrap_ci(
                _avg_root_metric(all_runs[a1], "dev_transitions", "legal_action_acc"),
                _avg_root_metric(all_runs[a2], "dev_transitions", "legal_action_acc"),
            ),
            "family_clustered_acc": paired_cluster_bootstrap_ci(
                _avg_family_metric(all_runs[a1], "dev_transitions", "legal_action_acc"),
                _avg_family_metric(all_runs[a2], "dev_transitions", "legal_action_acc"),
            ),
            "root_clustered_regret": paired_cluster_bootstrap_ci(
                _avg_root_metric(all_runs[a1], "dev_transitions", "mean_regret"),
                _avg_root_metric(all_runs[a2], "dev_transitions", "mean_regret"),
            ),
            "root_clustered_rollout_score": paired_cluster_bootstrap_ci(
                _avg_root_metric(all_runs[a1], "dev_rollouts", "mean_score"),
                _avg_root_metric(all_runs[a2], "dev_rollouts", "mean_score"),
            ),
        }

    doc = {
        "schema": "LUDO-OMNI-01/phase1b_dev_summary/v1",
        "executed_utc": datetime.now(timezone.utc).isoformat(),
        "base_model_id": BASIL_MODEL_ID,
        "base_revision": BASIL_REVISION,
        "steps_per_arm_seed": steps,
        "seeds": list(SEEDS),
        "dev_selected_best_arm": best_arm,
        "dev_selected_best_checkpoint": f"{best_arm}_s{best_seed_run['seed']}",
        "dev_selected_adapter_sha256": best_seed_run["adapter_sha256"],
        "summary_by_arm": summary_by_arm,
        "arm_f_controls": {
            k: {
                "transitions": v["transitions"]["overall"],
                "by_regime": v["transitions"]["by_regime"],
                "perturbations": v["perturbations"]["overall"],
                "rollouts": {rk: rv for rk, rv in v["rollouts"].items() if rk != "by_root"},
            }
            for k, v in arm_f.items()
        },
        "paired_dev_comparisons": paired_dev,
        "runs": all_runs,
    }
    receipts_dir.mkdir(parents=True, exist_ok=True)
    (receipts_dir / "phase1b_dev_summary.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print(f"\n[Phase 1B DEV COMPLETE] Selected frozen champion: {doc['dev_selected_best_checkpoint']}", flush=True)
    return doc


def run_confirm_sealed(basil_dir: Path, work_root: Path, receipts_dir: Path, device: str = "cuda") -> dict[str, Any]:
    """ONE untouched readout on sealed confirmation split AFTER verifying `confirmation_seal.json`!"""
    seal = json.loads((receipts_dir / "confirmation_seal.json").read_text(encoding="utf-8"))
    conf_worlds = json.loads((work_root / "confirm_sealed" / "worlds_confirm.json").read_text(encoding="utf-8"))
    # Verify exact SHA-256 seal integrity BEFORE reading confirmation!
    computed_commits = [
        {
            "root_id": w["root_id"],
            "family_id": w["family_id"],
            "seed_commitment": w["seed_commitment"],
            "world_sha256": sha256_json(w),
        }
        for w in conf_worlds
    ]
    assert sha256_json(computed_commits) == seal["seal_digest_sha256"], "SEAL MISMATCH on confirmation worlds!"
    print(f"[Confirm Seal VERIFIED] digest={seal['seal_digest_sha256'][:16]}...", flush=True)

    conf_data_clean = CachedSplitData(work_root / "confirm_sealed" / "confirm")
    conf_pert_clean = CachedSplitData(work_root / "confirm_sealed" / "confirm_pert")

    arm_f = evaluate_arm_f_controls(basil_dir, conf_worlds, conf_data_clean, conf_pert_clean, device=device)

    all_confirm: dict[str, list[dict[str, Any]]] = {}
    for arm in ARMS_TRAINABLE:
        all_confirm[arm] = []
        for seed in SEEDS:
            ckpt_dir = work_root / "checkpoints" / f"{arm}_s{seed}"
            shuf_c = (11100 + seed) if arm == "fused_wemm_shuffled" else None
            shuf_p = (12200 + seed) if arm == "fused_wemm_shuffled" else None
            cdata = CachedSplitData(work_root / "confirm_sealed" / "confirm", shuffle_wemm_seed=shuf_c)
            pdata = CachedSplitData(work_root / "confirm_sealed" / "confirm_pert", shuffle_wemm_seed=shuf_p)

            player = build_basil_player(
                basil_dir, arm=arm, lora_r=8, lora_alpha=16.0,
                use_vgrid=(cdata.spatial_vgrid is not None),
                quantize_4bit=False, compute_dtype=torch.bfloat16,
                gradient_checkpointing=False, n_loops=4, device=device,
            )
            player.load_adapter(ckpt_dir)
            c_logits = predict_split_logits(player, cdata, device=device)
            p_logits = predict_split_logits(player, pdata, device=device)
            c_eval = evaluate_transition_predictions(cdata.records, c_logits)
            p_eval = evaluate_transition_predictions(pdata.records, p_logits)
            r_eval = run_player_closed_loop_rollouts(
                player, conf_worlds, cdata, device=device, shuffled_wemm=(arm == "fused_wemm_shuffled")
            )
            all_confirm[arm].append({
                "arm": arm,
                "seed": seed,
                "trainable_params": player.trainable_parameter_count(),
                "confirm_transitions": c_eval,
                "confirm_perturbations": p_eval,
                "confirm_rollouts": r_eval,
            })
            print(
                f"  [SEALED CONFIRM {arm:19s} s={seed}] acc={c_eval['overall']['legal_action_acc']:.4f} "
                f"reg={c_eval['overall']['mean_regret']:.4f} roll_succ={r_eval['terminal_success_rate']:.3f} "
                f"pert_acc={p_eval['overall']['legal_action_acc']:.4f}",
                flush=True,
            )
            del player
            gc.collect()
            torch.cuda.empty_cache()

    summary_by_arm = {arm: _summarize_arm_across_seeds(runs, "confirm") for arm, runs in all_confirm.items()}
    paired_confirm = {}
    for a1, a2 in (("fused_wemm", "text_only"), ("fused_wemm", "image_only"), ("fused_wemm", "fused_spatial"), ("fused_wemm", "fused_wemm_shuffled"), ("fused_spatial", "text_only"), ("fused_spatial", "image_only")):
        paired_confirm[f"{a1}_vs_{a2}"] = {
            "root_clustered_acc": paired_cluster_bootstrap_ci(
                _avg_root_metric(all_confirm[a1], "confirm_transitions", "legal_action_acc"),
                _avg_root_metric(all_confirm[a2], "confirm_transitions", "legal_action_acc"),
            ),
            "family_clustered_acc": paired_cluster_bootstrap_ci(
                _avg_family_metric(all_confirm[a1], "confirm_transitions", "legal_action_acc"),
                _avg_family_metric(all_confirm[a2], "confirm_transitions", "legal_action_acc"),
            ),
            "root_clustered_regret": paired_cluster_bootstrap_ci(
                _avg_root_metric(all_confirm[a1], "confirm_transitions", "mean_regret"),
                _avg_root_metric(all_confirm[a2], "confirm_transitions", "mean_regret"),
            ),
            "root_clustered_rollout_score": paired_cluster_bootstrap_ci(
                _avg_root_metric(all_confirm[a1], "confirm_rollouts", "mean_score"),
                _avg_root_metric(all_confirm[a2], "confirm_rollouts", "mean_score"),
            ),
        }

    # Per-perturbation breakdown (mean across seeds) for each arm
    pert_breakdown = {}
    for arm, runs in all_confirm.items():
        kinds = sorted(runs[0]["confirm_perturbations"]["by_perturbation"].keys())
        clean_acc = summary_by_arm[arm]["legal_action_acc_mean"]
        pert_breakdown[arm] = {
            pk: {
                "legal_action_acc_mean": round(float(np.mean([r["confirm_perturbations"]["by_perturbation"][pk]["legal_action_acc"] for r in runs])), 4),
                "mean_regret_mean": round(float(np.mean([r["confirm_perturbations"]["by_perturbation"][pk]["mean_regret"] for r in runs])), 4),
                "recovery_ratio_vs_clean": round(float(np.mean([r["confirm_perturbations"]["by_perturbation"][pk]["legal_action_acc"] for r in runs])) / max(1e-6, clean_acc), 4),
            }
            for pk in kinds
        }

    doc = {
        "schema": "LUDO-OMNI-01/phase1b_confirm_final/v1",
        "executed_utc": datetime.now(timezone.utc).isoformat(),
        "seal_digest_verified": seal["seal_digest_sha256"],
        "confirm_roots": len(conf_worlds),
        "confirm_transitions": conf_data_clean.n,
        "confirm_perturbations": conf_pert_clean.n,
        "summary_by_arm": summary_by_arm,
        "perturbation_breakdown_by_arm": pert_breakdown,
        "arm_f_controls": {
            k: {
                "transitions": v["transitions"]["overall"],
                "by_regime": v["transitions"]["by_regime"],
                "perturbations": v["perturbations"]["overall"],
                "rollouts": {rk: rv for rk, rv in v["rollouts"].items() if rk != "by_root"},
            }
            for k, v in arm_f.items()
        },
        "paired_confirm_comparisons": paired_confirm,
        "runs": all_confirm,
    }
    (receipts_dir / "phase1b_confirm_final.json").write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    print("\n[Phase 1B SEALED CONFIRM READOUT COMPLETE]", flush=True)
    return doc


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("smoke64", "train_dev", "confirm_sealed"), required=True)
    ap.add_argument("--basil-dir", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--receipts-dir", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=256)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    if args.mode == "smoke64":
        run_smoke64(args.basil_dir, args.work_dir, args.receipts_dir, device=args.device)
    elif args.mode == "train_dev":
        run_train_dev(args.basil_dir, args.work_dir, args.receipts_dir, steps=args.steps, device=args.device)
    elif args.mode == "confirm_sealed":
        run_confirm_sealed(args.basil_dir, args.work_dir, args.receipts_dir, device=args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
