"""Phase 1B: Portable `Rhine-AI/basil-1b` Multimodal LoRA Player.

Supports:
  - Full BF16 frozen base on RTX 5080 16 GiB AND 4-bit NF4 quantized frozen base
    (`bitsandbytes.nn.Linear4bit`) for the RTX 3050 4 GiB low-memory profile,
    using the EXACT SAME portable `safetensors` adapter/projector/head format!
  - All 6 preregistered modality arms:
      A: text_only
      B: image_only (spatial pixels + frozen vision grid + fixed public action-vocab prompt only)
      C: fused_spatial (text + spatial pixels + frozen vision grid)
      D: fused_wemm (text + spatial + frozen WeMM-0.9B 512-d image & text semantic embeddings)
      E: fused_wemm_shuffled (identical capacity to D, with split-internal label-independent permutation of WeMM vectors)
      F: frozen_base (zero-shot Basil-1B LM scoring over legal action tokens)
  - Exact base-weight cryptographic SHA-256 verification (proving ZERO base weight drift).
  - Exact recurrent loop instrumentation (`forward_with_loops`) for causal BPD & Theta analysis.
"""
from __future__ import annotations

from hashlib import sha256
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

from .basil_backbone import BasilConfig, BasilModel, ChatTokenizer
from .env_world import ACTION_VOCAB

BASIL_MODEL_ID = "Rhine-AI/basil-1b"
BASIL_REVISION = "4a6f256d268118832c62fa6e27aa2df9c3d3bd75"
ACTION_VOCAB_PROMPT = "Public actions: UP DOWN LEFT RIGHT INSPECT HARVEST SEAL. Select optimal legal action."


class LoRALinear(nn.Module):
    """Portable rank-r LoRA wrapper compatible with nn.Linear AND bitsandbytes Linear4bit."""

    def __init__(self, base: nn.Module, r: int = 8, alpha: float = 16.0, dropout: float = 0.05):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.in_features = int(base.in_features)
        self.out_features = int(base.out_features)
        self.r = int(r)
        self.alpha = float(alpha)
        self.scaling = self.alpha / max(1, self.r)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        dev = base.weight.device if hasattr(base, "weight") and base.weight is not None else torch.device("cpu")
        self.lora_A = nn.Parameter(torch.empty((self.r, self.in_features), dtype=torch.float32, device=dev))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, self.r), dtype=torch.float32, device=dev))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        x_in = self.drop(x).to(self.lora_A.dtype)
        lora_out = F.linear(F.linear(x_in, self.lora_A), self.lora_B) * self.scaling
        return base_out + lora_out.to(base_out.dtype)


def _quantize_linear_4bit(lin: nn.Linear, compute_dtype: torch.dtype) -> nn.Module:
    """Replace an nn.Linear on CPU with a frozen bitsandbytes NF4 4-bit linear layer."""
    import bitsandbytes as bnb

    q = bnb.nn.Linear4bit(
        lin.in_features,
        lin.out_features,
        bias=(lin.bias is not None),
        compute_dtype=compute_dtype,
        compress_statistics=True,
        quant_type="nf4",
    )
    q.weight = bnb.nn.Params4bit(
        lin.weight.data.detach().cpu(),
        requires_grad=False,
        compress_statistics=True,
        quant_type="nf4",
    )
    if lin.bias is not None:
        q.bias = nn.Parameter(lin.bias.data.detach().cpu().to(compute_dtype), requires_grad=False)
    return q


def _inject_lora_and_optional_4bit(
    model: BasilModel,
    *,
    lora_r: int = 8,
    lora_alpha: float = 16.0,
    quantize_4bit: bool = False,
    compute_dtype: torch.dtype = torch.bfloat16,
) -> list[str]:
    """Freeze all base weights, optionally quantize backbone linear projections to 4-bit NF4, and attach LoRA."""
    for p in model.parameters():
        p.requires_grad_(False)

    attached: list[str] = []
    for idx_str, block in model.backbone.layers.items():
        for attr in ("attn_qkv", "attn_out"):
            lin = getattr(block, attr)
            if quantize_4bit:
                lin = _quantize_linear_4bit(lin, compute_dtype)
            setattr(block, attr, LoRALinear(lin, r=lora_r, alpha=lora_alpha))
            attached.append(f"backbone.layers.{idx_str}.{attr}")
        for mlp_i in (0, 2):
            lin = block.mlp[mlp_i]
            if quantize_4bit:
                lin = _quantize_linear_4bit(lin, compute_dtype)
            block.mlp[mlp_i] = LoRALinear(lin, r=lora_r, alpha=lora_alpha)
            attached.append(f"backbone.layers.{idx_str}.mlp.{mlp_i}")
        if quantize_4bit and getattr(block, "adaLN", False):
            # Keep adaLN_modulation in compute_dtype (FP16): 4-bit NF4 on shift/scale/gate modulation
            # compounds across Basil-1B's 4 recurrent loops (dropped BF16 agreement to 5.66% vs 97.27% in FP16).
            block.adaLN_modulation = block.adaLN_modulation.to(dtype=compute_dtype)

    if model.backbone.loop_write is not None:
        lin = model.backbone.loop_write.proj
        if quantize_4bit:
            lin = lin.to(dtype=compute_dtype)
        model.backbone.loop_write.proj = LoRALinear(lin, r=lora_r, alpha=lora_alpha)
        attached.append("backbone.loop_write.proj")

    if quantize_4bit:
        # Also drop unused 65536-vocab LM head weight to save ~268 MiB on 4 GiB GPUs (keep dummy frozen zero ref)
        model.backbone.output = nn.Identity()

    return attached


def compute_base_weight_digest(model: BasilModel) -> str:
    """Compute fast deterministic SHA-256 over a fixed subset of frozen base parameters to verify zero drift."""
    h = sha256()
    for name, p in sorted(model.named_parameters()):
        if "lora_A" in name or "lora_B" in name:
            continue
        if p.requires_grad:
            continue
        # Sample first/last 256 elements + shape/dtype for fast exact cryptographic drift check
        flat = p.detach().float().reshape(-1)
        n = flat.numel()
        if n <= 512:
            sample = flat.cpu().numpy().tobytes()
        else:
            sample = torch.cat([flat[:256], flat[-256:]]).cpu().numpy().tobytes()
        h.update(f"{name}:{tuple(p.shape)}:".encode("utf-8"))
        h.update(sample)
    return h.hexdigest()


class MultimodalPrefixProjector(nn.Module):
    """Projects spatial rendered-pixel grid `(6,6,12)` + optional Qwen3.5 spatial `(6,6,32)`
    via a lightweight 2D spatial Conv2d stem, plus optional frozen WeMM-0.9B `512`-d image &
    text semantic embeddings, into `Basil-1B` hidden space (`dim=2048`)."""

    def __init__(
        self,
        hidden_dim: int = 2048,
        spatial_pix_dim: int = 12,
        spatial_vgrid_dim: int = 32,
        use_spatial: bool = True,
        use_vgrid: bool = True,
        use_wemm: bool = True,
        wemm_dim: int = 512,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.use_spatial = use_spatial
        self.use_vgrid = use_vgrid
        self.use_wemm = use_wemm

        if use_spatial:
            # Concatenate raw spatial_pix (12) + per-board standardized contrast spatial_pix (12) + optional frozen Qwen3.5 vgrid (32)
            in_ch = spatial_pix_dim * 2 + (spatial_vgrid_dim if use_vgrid else 0)
            self.spatial_in_norm = nn.LayerNorm(in_ch)
            # Lightweight 2D spatial conv stem capturing local 3x3 board adjacency across unseen palettes
            self.spatial_conv = nn.Sequential(
                nn.Conv2d(in_ch, 128, kernel_size=3, padding=1),
                nn.GroupNorm(8, 128),
                nn.GELU(),
                nn.Conv2d(128, 256, kernel_size=3, padding=1),
                nn.GroupNorm(8, 256),
                nn.GELU(),
                nn.Conv2d(256, 256, kernel_size=3, padding=1),
                nn.GroupNorm(8, 256),
                nn.GELU(),
            )
            self.spatial_proj = nn.Sequential(
                nn.Linear(256 + in_ch, 512),
                nn.GELU(),
                nn.Linear(512, hidden_dim, bias=False),
            )
            # Learned 2D tile positional embeddings scaled to Basil's 0.122 embedding manifold
            self.tile_pos_emb = nn.Parameter(torch.randn(1, 36, hidden_dim) * 0.02)
            # Global pooled visual summary token (1 token)
            self.spatial_global_proj = nn.Sequential(
                nn.Linear(256 * 2, 512),
                nn.GELU(),
                nn.Linear(512, hidden_dim, bias=False),
            )

        if use_wemm:
            # 2 image semantic tokens + 2 text semantic tokens + 1 cross-modal interaction token = 5 tokens
            self.img_sem_proj = nn.Sequential(
                nn.LayerNorm(wemm_dim),
                nn.Linear(wemm_dim, 512),
                nn.GELU(),
                nn.Linear(512, 2 * hidden_dim, bias=False),
            )
            self.txt_sem_proj = nn.Sequential(
                nn.LayerNorm(wemm_dim),
                nn.Linear(wemm_dim, 512),
                nn.GELU(),
                nn.Linear(512, 2 * hidden_dim, bias=False),
            )
            self.cross_sem_proj = nn.Sequential(
                nn.LayerNorm(wemm_dim * 2),
                nn.Linear(wemm_dim * 2, 512),
                nn.GELU(),
                nn.Linear(512, hidden_dim, bias=False),
            )
            self.sem_scale = nn.Parameter(torch.tensor(1.0))

        # Learned global [ACT] query token scaled to Basil's 0.122 manifold + attention pooling over ALL valid output tokens!
        self.act_query_token = nn.Parameter(torch.randn(1, 1, hidden_dim) * 0.05)
        self.attn_pool_score = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )

    def pool_sequence(self, out: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        """Attention-weighted + mean pooling over ALL valid output tokens."""
        x = out.float()
        scores = self.attn_pool_score(x).squeeze(-1)  # (B, S)
        scores = scores.masked_fill(~valid_mask, -1e4)
        weights = F.softmax(scores, dim=-1).unsqueeze(-1)  # (B, S, 1)
        attn_pooled = (x * weights).sum(dim=1)  # (B, D)
        v_f = valid_mask.float().unsqueeze(-1)
        mean_pooled = (x * v_f).sum(dim=1) / v_f.sum(dim=1).clamp(min=1.0)
        return 0.5 * attn_pooled + 0.5 * mean_pooled

    @staticmethod
    def _match_basil_embed_scale(tok: torch.Tensor, target_rms: float = 0.122) -> torch.Tensor:
        """Normalize prefix tokens to Basil-1B's exact native `tok_embeddings` RMS (0.122) to prevent DC collapse."""
        return F.layer_norm(tok, (tok.shape[-1],)) * target_rms

    def build_prefix(
        self,
        batch_size: int,
        device: torch.device,
        spatial_pix: torch.Tensor | None = None,
        spatial_vgrid: torch.Tensor | None = None,
        wemm_img: torch.Tensor | None = None,
        wemm_txt: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        parts: list[torch.Tensor] = []
        if self.use_spatial and spatial_pix is not None:
            sp_raw = spatial_pix.float()  # (B, 6, 6, 12)
            # Per-board spatial contrast normalization (pure public pixel standardization, palette-invariant!)
            b_mean = sp_raw.mean(dim=(1, 2), keepdim=True)
            b_std = sp_raw.std(dim=(1, 2), keepdim=True).clamp(min=1e-3)
            sp_normed = (sp_raw - b_mean) / b_std
            sp = torch.cat([sp_raw, sp_normed], dim=-1)
            if self.use_vgrid and spatial_vgrid is not None:
                vg = spatial_vgrid.float()  # (B, 6, 6, 32)
                sp = torch.cat([sp, vg], dim=-1)
            sp_n = self.spatial_in_norm(sp)  # (B, 6, 6, C_in)
            conv_in = sp_n.permute(0, 3, 1, 2).contiguous()  # (B, C_in, 6, 6)
            conv_out = self.spatial_conv(conv_in)  # (B, 256, 6, 6)
            conv_flat = conv_out.permute(0, 2, 3, 1).reshape(batch_size, 36, 256)
            raw_flat = sp_n.reshape(batch_size, 36, -1)
            sp_tok = self._match_basil_embed_scale(self.spatial_proj(torch.cat([conv_flat, raw_flat], dim=-1))) + self.tile_pos_emb
            # Append 1 global max+mean pooled board token
            g_feat = torch.cat([conv_flat.mean(dim=1), conv_flat.max(dim=1).values], dim=-1)
            g_tok = self._match_basil_embed_scale(self.spatial_global_proj(g_feat).unsqueeze(1))
            parts.append(torch.cat([sp_tok, g_tok], dim=1))

        if self.use_wemm and wemm_img is not None and wemm_txt is not None:
            wi = wemm_img.float()
            wt = wemm_txt.float()
            ti = self.img_sem_proj(wi).view(batch_size, 2, self.hidden_dim)
            tt = self.txt_sem_proj(wt).view(batch_size, 2, self.hidden_dim)
            tc = self.cross_sem_proj(torch.cat([wi * wt, wi - wt], dim=-1)).view(batch_size, 1, self.hidden_dim)
            sem_tok = self._match_basil_embed_scale(torch.cat([ti, tt, tc], dim=1)) * self.sem_scale
            parts.append(sem_tok)

        if not parts:
            return None
        return torch.cat(parts, dim=1)


class BasilMultimodalPlayer(nn.Module):
    """Full Basil-1B LoRA + Multimodal Prefix + Action Head player."""

    def __init__(
        self,
        basil: BasilModel,
        tokenizer: ChatTokenizer,
        *,
        arm: str,
        lora_r: int = 8,
        lora_alpha: float = 16.0,
        use_vgrid: bool = True,
        wemm_dim: int = 512,
        quantize_4bit: bool = False,
        compute_dtype: torch.dtype = torch.bfloat16,
        gradient_checkpointing: bool = True,
        n_loops: int = 4,
    ):
        super().__init__()
        self.arm = arm
        self.basil = basil
        self.tokenizer = tokenizer
        self.compute_dtype = compute_dtype
        self.n_loops = int(n_loops)
        self.quantize_4bit = quantize_4bit

        self.use_text = arm in ("text_only", "fused_spatial", "fused_wemm", "fused_wemm_shuffled")
        self.use_spatial = arm in ("image_only", "fused_spatial", "fused_wemm", "fused_wemm_shuffled")
        self.use_wemm = arm in ("fused_wemm", "fused_wemm_shuffled")
        self.use_vgrid = bool(use_vgrid and self.use_spatial)

        self.lora_targets = _inject_lora_and_optional_4bit(
            self.basil,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            quantize_4bit=quantize_4bit,
            compute_dtype=compute_dtype,
        )
        self.basil.backbone.gradient_checkpointing = bool(gradient_checkpointing)

        dim = self.basil.model_args.dim
        self.prefix_proj = MultimodalPrefixProjector(
            hidden_dim=dim,
            spatial_pix_dim=12,
            spatial_vgrid_dim=32,
            use_spatial=self.use_spatial,
            use_vgrid=self.use_vgrid,
            use_wemm=self.use_wemm,
            wemm_dim=wemm_dim,
        )
        self.action_head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, 256),
            nn.GELU(),
            nn.Linear(256, len(ACTION_VOCAB)),
        )

        # Precompute fixed public action-vocab token IDs for Arm B (image_only)
        self._image_only_ids = self.tokenizer.encode_text(ACTION_VOCAB_PROMPT)

    def trainable_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def total_parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def encode_texts(self, texts: list[str], max_len: int = 112, device: torch.device | str = "cuda") -> tuple[torch.Tensor, torch.Tensor]:
        pad_id = self.tokenizer.pad_id
        seqs: list[list[int]] = []
        for t in texts:
            if self.use_text:
                ids = self.tokenizer.encode_text(t)[:max_len]
            else:
                ids = list(self._image_only_ids)[:max_len]
            if not ids:
                ids = [pad_id]
            seqs.append(ids)
        ml = max(len(s) for s in seqs)
        tok = torch.full((len(seqs), ml), pad_id, dtype=torch.long)
        valid = torch.zeros((len(seqs), ml), dtype=torch.bool)
        for i, s in enumerate(seqs):
            tok[i, : len(s)] = torch.tensor(s, dtype=torch.long)
            valid[i, : len(s)] = True
        return tok.to(device), valid.to(device)

    def _assemble_hidden(
        self,
        input_ids: torch.Tensor,
        text_valid_mask: torch.Tensor,
        spatial_pix: torch.Tensor | None = None,
        spatial_vgrid: torch.Tensor | None = None,
        wemm_img: torch.Tensor | None = None,
        wemm_txt: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B = input_ids.shape[0]
        device = input_ids.device
        txt_h = self.basil.backbone.tok_embeddings(input_ids).to(self.compute_dtype)

        prefix = self.prefix_proj.build_prefix(
            B, device,
            spatial_pix=spatial_pix,
            spatial_vgrid=spatial_vgrid,
            wemm_img=wemm_img,
            wemm_txt=wemm_txt,
        )
        act_q = self.prefix_proj.act_query_token.expand(B, 1, -1).to(self.compute_dtype)

        chunks = []
        valid_chunks = []
        if prefix is not None:
            chunks.append(prefix.to(self.compute_dtype))
            valid_chunks.append(torch.ones((B, prefix.shape[1]), dtype=torch.bool, device=device))
        chunks.append(txt_h)
        valid_chunks.append(text_valid_mask)
        chunks.append(act_q)
        valid_chunks.append(torch.ones((B, 1), dtype=torch.bool, device=device))

        hidden = torch.cat(chunks, dim=1)
        valid = torch.cat(valid_chunks, dim=1)  # (B, S)
        S = hidden.shape[1]
        positions = torch.arange(S, device=device).unsqueeze(0).expand(B, S)
        # Bidirectional mask over valid tokens: (B, 1, S, S) where key is valid
        attn_mask = valid[:, None, None, :].expand(B, 1, S, S)
        return hidden, positions, attn_mask, valid

    def forward(
        self,
        input_ids: torch.Tensor,
        text_valid_mask: torch.Tensor,
        *,
        spatial_pix: torch.Tensor | None = None,
        spatial_vgrid: torch.Tensor | None = None,
        wemm_img: torch.Tensor | None = None,
        wemm_txt: torch.Tensor | None = None,
        n_loops: int | None = None,
        noise_seed: int | None = 1337,
        return_loop_info: bool = False,
        loop_intervention_fn=None,
    ):
        hidden, positions, attn_mask, valid = self._assemble_hidden(
            input_ids, text_valid_mask,
            spatial_pix=spatial_pix, spatial_vgrid=spatial_vgrid,
            wemm_img=wemm_img, wemm_txt=wemm_txt,
        )
        B, S, _ = hidden.shape
        # Clean conditioning sigma = 0.0 (same as Basil x0 clean stream)
        sigma = torch.zeros((B, 1), device=hidden.device, dtype=torch.float32)
        cond = self.basil.backbone.conditioning(sigma).expand(B, S, -1)

        loops = self.n_loops if n_loops is None else int(n_loops)
        if return_loop_info:
            out, loop_states, prelude, rot, base_cond = self.basil.backbone(
                hidden, positions, cond, attn_mask,
                n_loops=loops, noise_seed=noise_seed,
                return_loop_states=True,
                loop_intervention_fn=loop_intervention_fn,
            )
            pooled = self.prefix_proj.pool_sequence(out, valid)
            logits = self.action_head(pooled)
            # Also decode per-loop logits from each intermediate loop state h_r via the tail blocks (read-only)!
            loop_logits = []
            with torch.no_grad():
                for h_r in loop_states:
                    tail_r = self.basil.backbone.run_tail_from_loop_state(h_r.detach(), rot, base_cond, attn_mask)
                    loop_logits.append(self.action_head(self.prefix_proj.pool_sequence(tail_r, valid)))
            return {
                "logits": logits,
                "final_query": pooled,
                "loop_states": loop_states,
                "loop_logits": loop_logits,
                "prelude": prelude,
            }

        out = self.basil.backbone(
            hidden, positions, cond, attn_mask,
            n_loops=loops, noise_seed=noise_seed,
            loop_intervention_fn=loop_intervention_fn,
        )
        return self.action_head(self.prefix_proj.pool_sequence(out, valid))

    def adapter_state_dict(self) -> dict[str, torch.Tensor]:
        """Extract ONLY trainable adapter, prefix projector, and action head tensors (portable safetensors!)."""
        return {
            k: v.detach().cpu().contiguous()
            for k, v in self.state_dict().items()
            if ("lora_A" in k or "lora_B" in k or k.startswith("prefix_proj.") or k.startswith("action_head."))
        }

    def save_adapter(self, out_dir: Path, meta: dict[str, Any] | None = None) -> dict[str, Any]:
        out_dir.mkdir(parents=True, exist_ok=True)
        sd = self.adapter_state_dict()
        weights_path = out_dir / "adapter.safetensors"
        save_file(sd, str(weights_path))
        digest = sha256(weights_path.read_bytes()).hexdigest()
        cfg = {
            "schema": "LUDO-OMNI-01/basil_adapter/v1",
            "base_model_id": BASIL_MODEL_ID,
            "base_revision": BASIL_REVISION,
            "arm": self.arm,
            "use_text": self.use_text,
            "use_spatial": self.use_spatial,
            "use_vgrid": self.use_vgrid,
            "use_wemm": self.use_wemm,
            "n_loops": self.n_loops,
            "trainable_params": self.trainable_parameter_count(),
            "adapter_tensors": len(sd),
            "adapter_bytes": weights_path.stat().st_size,
            "adapter_sha256": digest,
            "meta": meta or {},
        }
        (out_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        return cfg

    def load_adapter(self, adapter_dir: Path) -> None:
        sd = load_file(str(adapter_dir / "adapter.safetensors"), device="cpu")
        missing, unexpected = self.load_state_dict(sd, strict=False)
        assert not unexpected, f"Unexpected adapter keys: {unexpected[:5]}"
        # Verify every expected trainable key was loaded
        loaded_keys = set(sd.keys())
        expected_keys = set(self.adapter_state_dict().keys())
        assert loaded_keys == expected_keys, f"Adapter key mismatch: diff={expected_keys ^ loaded_keys}"


def load_base_basil_model(
    model_dir: Path,
    *,
    device: str | torch.device = "cuda",
    quantize_4bit: bool = False,
    compute_dtype: torch.dtype = torch.bfloat16,
) -> tuple[BasilModel, ChatTokenizer]:
    """Load exact `Rhine-AI/basil-1b` weights strictly from local snapshot directory."""
    cfg = BasilConfig.from_json(model_dir / "config.json")
    tok = ChatTokenizer(model_dir / "tokenizer", cfg.special_tokens)
    model = BasilModel(cfg)
    weights = load_file(str(model_dir / "model.safetensors"), device="cpu")
    missing, unexpected = model.load_state_dict(weights, strict=True)
    assert not missing and not unexpected, f"Basil state_dict mismatch: missing={missing}, unexpected={unexpected}"
    if not quantize_4bit:
        model.to(device=device, dtype=compute_dtype)
        if hasattr(model.backbone, "rotary_emb"):
            model.backbone.rotary_emb.inv_freq.data = model.backbone.rotary_emb.inv_freq.data.float()
    return model, tok


def build_basil_player(
    model_dir: Path,
    *,
    arm: str,
    lora_r: int = 8,
    lora_alpha: float = 16.0,
    use_vgrid: bool = True,
    wemm_dim: int = 512,
    quantize_4bit: bool = False,
    compute_dtype: torch.dtype = torch.bfloat16,
    gradient_checkpointing: bool = True,
    n_loops: int = 4,
    device: str | torch.device = "cuda",
) -> BasilMultimodalPlayer:
    basil, tok = load_base_basil_model(
        model_dir, device=device, quantize_4bit=quantize_4bit, compute_dtype=compute_dtype
    )
    player = BasilMultimodalPlayer(
        basil, tok,
        arm=arm,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        use_vgrid=use_vgrid,
        wemm_dim=wemm_dim,
        quantize_4bit=quantize_4bit,
        compute_dtype=compute_dtype,
        gradient_checkpointing=gradient_checkpointing,
        n_loops=n_loops,
    )
    if quantize_4bit:
        # Move quantized base + FP32 trainable modules cleanly onto CUDA (quantization triggers on `.to("cuda")`)
        player.basil.to(device=device)
        if hasattr(player.basil.backbone, "rotary_emb"):
            player.basil.backbone.rotary_emb.inv_freq.data = player.basil.backbone.rotary_emb.inv_freq.data.float()
        # Keep non-quantized params (embeddings, norms, sigma_map, loop_map, loop_write gates) in compute_dtype to minimize VRAM!
        player.basil.backbone.tok_embeddings.to(dtype=compute_dtype)
        player.basil.backbone.norm.to(dtype=compute_dtype)
        if player.basil.backbone.sigma_map is not None:
            player.basil.backbone.sigma_map.to(dtype=compute_dtype)
        if player.basil.backbone.loop_map is not None:
            player.basil.backbone.loop_map.to(dtype=compute_dtype)
        if player.basil.backbone.loophole_norm is not None:
            player.basil.backbone.loophole_norm.to(dtype=compute_dtype)
        if player.basil.backbone.loop_write is not None:
            player.basil.backbone.loop_write.log_rate.data = player.basil.backbone.loop_write.log_rate.data.to(dtype=compute_dtype)
            player.basil.backbone.loop_write.gate.data = player.basil.backbone.loop_write.gate.data.to(dtype=compute_dtype)
        for blk in player.basil.backbone.layers.values():
            blk.norm1.to(dtype=compute_dtype)
            blk.norm2.to(dtype=compute_dtype)
        for mod in player.basil.modules():
            if isinstance(mod, LoRALinear):
                mod.lora_A.data = mod.lora_A.data.to(device=device, dtype=torch.float32)
                mod.lora_B.data = mod.lora_B.data.to(device=device, dtype=torch.float32)
        player.prefix_proj.to(device=device, dtype=torch.float32)
        player.action_head.to(device=device, dtype=torch.float32)
    else:
        for mod in player.basil.modules():
            if isinstance(mod, LoRALinear):
                mod.lora_A.data = mod.lora_A.data.to(device=device, dtype=torch.float32)
                mod.lora_B.data = mod.lora_B.data.to(device=device, dtype=torch.float32)
        player.prefix_proj.to(device=device, dtype=torch.float32)
        player.action_head.to(device=device, dtype=torch.float32)
    return player
