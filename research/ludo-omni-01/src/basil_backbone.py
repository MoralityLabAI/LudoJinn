"""Self-contained Basil-1B DuoDiT backbone and ChatTokenizer.

Vendored and minimally extended from audited upstream `Rhine-AI-Lab/basil`
commit `e3a743a21e294576e3daacb8799cbf51a4f2185c` (Apache-2.0) to support:
  1. Exact state_dict compatibility with `Rhine-AI/basil-1b`
     (revision `4a6f256d268118832c62fa6e27aa2df9c3d3bd75`).
  2. Optional non-reentrant gradient checkpointing per block for low-VRAM training
     (RTX 5080 16 GiB and RTX 3050 4 GiB continuation profiles).
  3. Deterministic loop-init noise seeding for exact reload/inference parity.
  4. Loop-wise hidden-state capture and causal intervention hooks across Basil-1B's
     recurrent body (`loop_layers=[2,3,4,5,6]`, `n_loops=4`) for BPD analysis.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import typing

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint
from tokenizers import Tokenizer


SPECIAL_NAMES = ("im_start", "im_end", "think", "think_end", "eos", "pad")


def resolve_tokenizer_file(path: str | Path) -> Path:
    path = Path(path).expanduser()
    if path.is_dir():
        path = path / "tokenizer.json"
    if not path.is_file():
        raise FileNotFoundError(f"no tokenizer.json at {path}")
    return path


class ChatTokenizer:
    """Minimal ChatTokenizer matching `Rhine-AI/basil-1b` without external transformers dependency."""

    def __init__(self, path: str | Path, special: dict[str, str]):
        self.path = resolve_tokenizer_file(path)
        raw = self.path.read_bytes()
        self.sha256 = hashlib.sha256(raw).hexdigest()
        self.tokenizer = Tokenizer.from_str(raw.decode("utf-8"))
        spec = json.loads(raw)
        spec["added_tokens"] = []
        self.text_tokenizer = Tokenizer.from_str(json.dumps(spec))
        self.special = {name: special[name] for name in SPECIAL_NAMES}
        self.ids: dict[str, int] = {}
        for name, text in self.special.items():
            ids = self.tokenizer.encode(text, add_special_tokens=False).ids
            token_id = self.tokenizer.token_to_id(text)
            if len(ids) != 1 or token_id is None or ids[0] != token_id:
                raise ValueError(f"special token {name}={text!r} invalid in {self.path}")
            self.ids[name] = token_id

    @property
    def vocab_size(self) -> int:
        return self.tokenizer.get_vocab_size()

    @property
    def pad_id(self) -> int:
        return self.ids["pad"]

    @property
    def eos_id(self) -> int:
        return self.ids["eos"]

    def encode_text(self, text: str) -> list[int]:
        if not text:
            return []
        return self.text_tokenizer.encode(text, add_special_tokens=False).ids

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)


def validate_loop_spec(
    layers: typing.Sequence[int],
    n_layers: int,
    train_max_loops: int,
    inference_loops: int,
    input_injection: str | None = None,
    state_init: str = "input",
) -> list[int]:
    layers = [int(i) for i in layers]
    if not layers or layers != list(range(layers[0], layers[-1] + 1)):
        raise ValueError(f"Invalid loop layers: {layers}")
    if layers[0] < 0 or layers[-1] >= n_layers:
        raise ValueError(f"loop layers {layers} outside 0..{n_layers - 1}")
    if train_max_loops < 1 or inference_loops < 1:
        raise ValueError("loop counts must be >= 1")
    if input_injection not in (None, "prelude", "embed"):
        raise ValueError(f"invalid loop_input_injection: {input_injection!r}")
    if state_init not in ("input", "noise"):
        raise ValueError(f"invalid loop_state_init: {state_init!r}")
    return layers


def bias_dropout_add_scale(
    x: torch.Tensor,
    bias: typing.Optional[torch.Tensor],
    scale: torch.Tensor,
    residual: typing.Optional[torch.Tensor],
    prob: float,
    training: bool,
) -> torch.Tensor:
    out = scale * F.dropout(x + bias if bias is not None else x, p=prob, training=training)
    return residual + out if residual is not None else out


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1 + scale) + shift


class LayerNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones([dim]))
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.is_cuda:
            with torch.amp.autocast("cuda", enabled=False):
                return F.layer_norm(x, [self.dim], self.weight.to(x.dtype))
        return F.layer_norm(x, [self.dim], self.weight.to(x.dtype))


def gelu_mlp(dim: int, mlp_ratio: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(dim, mlp_ratio * dim, bias=True),
        nn.GELU(approximate="tanh"),
        nn.Linear(mlp_ratio * dim, dim, bias=True),
    )


def _adaLN_chunk(modulation: torch.Tensor, n_chunks: int):
    if modulation.ndim == 3:
        return modulation.chunk(n_chunks, dim=-1)
    if modulation.ndim == 2:
        return modulation[:, None].chunk(n_chunks, dim=-1)
    raise ValueError(f"unexpected conditioning rank {modulation.ndim}")


def _expand_compact_modulation(modulation: torch.Tensor, cond_index: torch.Tensor | None):
    if cond_index is None:
        return modulation
    total_seq = cond_index.shape[1]
    seq_len = total_seq // 2
    n_blocks = modulation.shape[1] - 1
    block_size = (seq_len + n_blocks - 1) // n_blocks
    clean = modulation[:, :1].expand(-1, seq_len, -1)
    noisy = modulation[:, 1:].repeat_interleave(block_size, dim=1, output_size=n_blocks * block_size)
    return torch.cat((clean, noisy[:, :seq_len]), dim=1)


class Rotary(nn.Module):
    def __init__(self, dim: int, base: int = 10_000):
        super().__init__()
        self.base = base
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, position_ids: torch.Tensor, dtype: torch.dtype | None = None):
        freqs = position_ids.to(self.inv_freq.dtype)[..., None] * self.inv_freq
        cos, sin = freqs.cos()[:, :, None, :], freqs.sin()[:, :, None, :]
        if dtype is not None:
            cos, sin = cos.to(dtype), sin.to(dtype)
        return cos, sin


def apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class DDiTBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, adaLN: bool, cond_dim: int | None = None, mlp_ratio: int = 4, dropout: float = 0.0):
        super().__init__()
        self.n_heads = n_heads
        self.adaLN = adaLN
        self.dropout = dropout
        self.norm1 = LayerNorm(dim)
        self.attn_qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.attn_out = nn.Linear(dim, dim, bias=False)
        self.norm2 = LayerNorm(dim)
        self.mlp = gelu_mlp(dim, mlp_ratio)
        if self.adaLN:
            self.adaLN_modulation = nn.Linear(cond_dim, 6 * dim)
            self.adaLN_modulation.weight.data.zero_()
            self.adaLN_modulation.bias.data.zero_()

    def forward(self, x: torch.Tensor, rotary_cos_sin, c=None, *, attn_mask=None, cond_index=None):
        batch, seq, _ = x.shape
        x_skip = x
        x = self.norm1(x)
        if self.adaLN:
            (shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp) = _adaLN_chunk(
                self.adaLN_modulation(c.to(self.adaLN_modulation.weight.dtype)).to(x.dtype), 6
            )
            shift_msa = _expand_compact_modulation(shift_msa, cond_index)
            scale_msa = _expand_compact_modulation(scale_msa, cond_index)
            x = modulate(x, shift_msa, scale_msa)

        qkv = self.attn_qkv(x).view(batch, seq, 3, self.n_heads, -1)
        cos, sin = rotary_cos_sin
        if x.is_cuda:
            with torch.amp.autocast("cuda", enabled=False):
                cos_q = cos.to(qkv.dtype)
                sin_q = sin.to(qkv.dtype)
                q = apply_rotary(qkv[:, :, 0], cos_q, sin_q).to(qkv.dtype)
                k = apply_rotary(qkv[:, :, 1], cos_q, sin_q).to(qkv.dtype)
        else:
            cos_q, sin_q = cos.to(qkv.dtype), sin.to(qkv.dtype)
            q = apply_rotary(qkv[:, :, 0], cos_q, sin_q).to(qkv.dtype)
            k = apply_rotary(qkv[:, :, 1], cos_q, sin_q).to(qkv.dtype)
        v = qkv[:, :, 2]
        q, k, v = q.to(v.dtype).transpose(1, 2), k.to(v.dtype).transpose(1, 2), v.transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        attn = attn.transpose(1, 2).reshape(batch, seq, -1)

        if self.adaLN:
            gate_msa = _expand_compact_modulation(gate_msa, cond_index)
            shift_mlp = _expand_compact_modulation(shift_mlp, cond_index)
            scale_mlp = _expand_compact_modulation(scale_mlp, cond_index)
            x = bias_dropout_add_scale(self.attn_out(attn), None, gate_msa, x_skip, self.dropout, self.training)
            gate_mlp = _expand_compact_modulation(gate_mlp, cond_index)
            x = bias_dropout_add_scale(self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp)), None, gate_mlp, x, self.dropout, self.training)
        else:
            scale = torch.ones(1, device=x.device, dtype=x.dtype)
            x = bias_dropout_add_scale(self.attn_out(attn), None, scale, x_skip, self.dropout, self.training)
            x = bias_dropout_add_scale(self.mlp(self.norm2(x)), None, scale, x, self.dropout, self.training)
        return x


class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size: int, frequency_embedding_size: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
        half = dim // 2
        freqs = torch.exp(-math.log(max_period) * torch.arange(0, half, dtype=torch.float32, device=t.device) / half)
        args = t[:, None].float() * freqs[None]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
        return emb

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        shape = t.shape
        features = self.timestep_embedding(t.reshape(-1), self.frequency_embedding_size)
        features = features.to(self.mlp[0].weight.dtype)
        return self.mlp(features).reshape(*shape, -1)


class EmbeddingLayer(nn.Module):
    def __init__(self, dim: int, vocab_dim: int):
        super().__init__()
        self.vocab_dim = vocab_dim
        self.embedding = nn.Parameter(torch.empty((vocab_dim, dim)))
        nn.init.kaiming_uniform_(self.embedding, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.embedding[x]


class FinalNorm(nn.Module):
    def __init__(self, hidden_size: int, cond_dim: int, adaLN: bool):
        super().__init__()
        self.norm_final = LayerNorm(hidden_size)
        self.adaLN = adaLN
        if self.adaLN:
            self.adaLN_modulation = nn.Linear(cond_dim, 2 * hidden_size, bias=True)
            self.adaLN_modulation.weight.data.zero_()
            self.adaLN_modulation.bias.data.zero_()

    def forward(self, x: torch.Tensor, c=None, cond_index=None) -> torch.Tensor:
        x = self.norm_final(x)
        if self.adaLN:
            shift, scale = _adaLN_chunk(self.adaLN_modulation(c.to(self.adaLN_modulation.weight.dtype)).to(x.dtype), 2)
            shift = _expand_compact_modulation(shift, cond_index)
            scale = _expand_compact_modulation(scale, cond_index)
            x = modulate(x, shift, scale)
        return x


class DiagonalWrite(nn.Module):
    CLOSED_GATE = -5.0

    def __init__(self, dim: int, open_gate: bool = False):
        super().__init__()
        self.open_gate = open_gate
        self.proj = nn.Linear(dim, dim, bias=False)
        self.log_rate = nn.Parameter(torch.zeros(dim))
        self.gate = nn.Parameter(torch.zeros(dim))
        self.reset_gate()

    @torch.no_grad()
    def reset_gate(self) -> None:
        self.log_rate.zero_()
        self.gate.fill_(0.0 if self.open_gate else self.CLOSED_GATE)
        if not self.open_gate:
            self.proj.weight.zero_()

    def forward(self, z: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        delta = F.softplus(self.gate).to(z.dtype)
        alpha = torch.exp(-delta * torch.exp(self.log_rate.to(z.dtype)))
        return alpha * z + delta * self.proj(v).to(z.dtype)


class LoopholeNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        if latent.is_cuda:
            with torch.amp.autocast("cuda", enabled=False):
                return F.layer_norm(latent, [self.dim], self.weight.to(latent.dtype), None, self.eps)
        return F.layer_norm(latent, [self.dim], self.weight.to(latent.dtype), None, self.eps)


class LogLinearNoise(nn.Module):
    def __init__(self, eps: float = 1e-3):
        super().__init__()
        self.eps = float(eps)

    def alpha_t(self, t: torch.Tensor) -> torch.Tensor:
        return self.eps + (1.0 - self.eps) * (1.0 - t)


class DiTBackbone(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        n_layers: int,
        n_heads: int,
        cond_dim: int,
        mlp_ratio: int = 4,
        dropout: float = 0.0,
        adaLN: bool = True,
        rotary_base: int = 10_000,
        loop_layers: typing.Sequence[int] | None = None,
        train_max_loops: int = 1,
        inference_loops: int = 1,
        loop_seed: int = 1234,
        loop_iter_conditioning: bool = False,
        loop_input_injection: str | None = None,
        loop_state_init: str = "input",
        loophole: bool = False,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.n_heads = n_heads
        self.adaLN = adaLN
        self.gradient_checkpointing = False
        self.tok_embeddings = EmbeddingLayer(hidden_size, vocab_size)
        self.sigma_map = TimestepEmbedder(cond_dim) if adaLN else None
        self.rotary_emb = Rotary(hidden_size // n_heads, base=rotary_base)
        self.layers = nn.ModuleDict(
            {
                str(i): DDiTBlock(hidden_size, n_heads, adaLN, cond_dim=cond_dim, mlp_ratio=mlp_ratio, dropout=dropout)
                for i in range(n_layers)
            }
        )
        self.norm = FinalNorm(hidden_size, cond_dim, adaLN)
        self.output = nn.Linear(hidden_size, vocab_size, bias=False)
        self.output.weight.data.zero_()
        self.loophole_norm = LoopholeNorm(hidden_size) if loophole else None

        self.loop_layers = None
        self.train_max_loops = 1
        self.inference_loops = 1
        self.last_num_loops = 1
        self._loop_rng = None
        self.loop_injection = None
        self.loop_state_init = "input"
        self.loop_map = None
        self.loop_write = None
        if loop_layers:
            self.loop_layers = validate_loop_spec(
                loop_layers, n_layers, train_max_loops, inference_loops,
                input_injection=loop_input_injection, state_init=loop_state_init,
            )
            self.loop_state_init = loop_state_init
            self.train_max_loops = int(train_max_loops)
            self.inference_loops = int(inference_loops)
            self._loop_rng = torch.Generator().manual_seed(int(loop_seed))
            self.loop_injection = loop_input_injection
            if loop_iter_conditioning:
                self.loop_map = TimestepEmbedder(cond_dim)
                self.loop_map.mlp[-1].weight.data.zero_()
                self.loop_map.mlp[-1].bias.data.zero_()
            if loop_input_injection is not None:
                self.loop_write = DiagonalWrite(hidden_size, open_gate=(loop_state_init == "noise"))

    def conditioning(self, sigma: torch.Tensor | None):
        if not self.adaLN:
            return None
        return self.sigma_map(sigma)

    def _schedule(self, n_loops: int | None = None):
        if self.loop_layers is None:
            return [(i, None) for i in range(len(self.layers))], 1
        loop_start = self.loop_layers[0]
        loop_end = self.loop_layers[-1] + 1
        if n_loops is None:
            n_loops = self.inference_loops
        self.last_num_loops = int(n_loops)
        schedule = (
            [(i, None) for i in range(loop_start)]
            + [(i, n) for n in range(n_loops) for i in range(loop_start, loop_end)]
            + [(i, None) for i in range(loop_end, len(self.layers))]
        )
        return schedule, n_loops

    def _loop_conditioning(self, cond: torch.Tensor | None, n_loops: int):
        if self.loop_map is None or cond is None:
            return None
        index = torch.arange(n_loops, device=cond.device, dtype=torch.float32)
        offsets = self.loop_map(index)
        shape = (n_loops,) + (1,) * (cond.ndim - 1) + (offsets.shape[-1],)
        return F.silu(cond.unsqueeze(0) + offsets.view(shape))

    def _run_block(self, block: DDiTBlock, hidden: torch.Tensor, rotary_cos_sin, c, attn_mask, cond_index):
        if self.gradient_checkpointing and self.training and hidden.requires_grad:
            cos, sin = rotary_cos_sin
            def _fn(h, cos_, sin_, c_):
                return block(h, (cos_, sin_), c=c_, attn_mask=attn_mask, cond_index=cond_index)
            return grad_checkpoint(_fn, hidden, cos, sin, c, use_reentrant=False)
        return block(hidden, rotary_cos_sin, c=c, attn_mask=attn_mask, cond_index=cond_index)

    def forward(
        self,
        hidden: torch.Tensor,
        positions: torch.Tensor,
        cond: torch.Tensor | None,
        attn_mask: torch.Tensor | None = None,
        cond_index: torch.Tensor | None = None,
        n_loops: int | None = None,
        noise_seed: int | None = None,
        return_loop_states: bool = False,
        loop_intervention_fn: typing.Callable[[int, torch.Tensor], torch.Tensor] | None = None,
    ):
        rotary_cos_sin = self.rotary_emb(positions, dtype=hidden.dtype)
        schedule, n_loops = self._schedule(n_loops)
        base_cond = None if cond is None else F.silu(cond)
        loop_conds = self._loop_conditioning(cond, n_loops)
        write_src = hidden if self.loop_injection == "embed" else None

        loop_states: list[torch.Tensor] = []
        prelude_state: torch.Tensor | None = None
        loop_last_idx = self.loop_layers[-1] if self.loop_layers else -1

        for index, iteration in schedule:
            if iteration is None:
                c = base_cond
            else:
                if self.loop_write is not None and index == self.loop_layers[0]:
                    if write_src is None:
                        write_src = hidden
                        prelude_state = hidden
                    if iteration == 0 and self.loop_state_init == "noise":
                        if noise_seed is not None:
                            g = torch.Generator(device=hidden.device).manual_seed(int(noise_seed))
                            hidden = torch.randn(hidden.shape, generator=g, device=hidden.device, dtype=hidden.dtype) * (self.hidden_size ** -0.5)
                        else:
                            hidden = torch.randn_like(hidden) * (self.hidden_size ** -0.5)
                    hidden = self.loop_write(hidden, write_src)
                c = base_cond if loop_conds is None else loop_conds[iteration]

            hidden = self._run_block(self.layers[str(index)], hidden, rotary_cos_sin, c, attn_mask, cond_index)

            if iteration is not None and index == loop_last_idx:
                if loop_intervention_fn is not None:
                    hidden = loop_intervention_fn(iteration, hidden)
                if return_loop_states:
                    loop_states.append(hidden)

        out = self.norm(hidden, base_cond, cond_index)
        if return_loop_states:
            return out, loop_states, prelude_state, rotary_cos_sin, base_cond
        return out

    def run_tail_from_loop_state(
        self,
        loop_hidden: torch.Tensor,
        rotary_cos_sin,
        base_cond: torch.Tensor | None,
        attn_mask: torch.Tensor | None = None,
        cond_index: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply post-loop tail layers (`7..13`) + `FinalNorm` to an intermediate loop state `h_r`."""
        h = loop_hidden
        loop_end = (self.loop_layers[-1] + 1) if self.loop_layers else len(self.layers)
        for idx in range(loop_end, len(self.layers)):
            h = self.layers[str(idx)](h, rotary_cos_sin, c=base_cond, attn_mask=attn_mask, cond_index=cond_index)
        return self.norm(h, base_cond, cond_index)


@dataclass
class BasilConfig:
    vocab_size: int = 65536
    dim: int = 2048
    n_layers: int = 14
    n_heads: int = 32
    cond_dim: int = 128
    mlp_ratio: int = 4
    dropout: float = 0.0
    adaLN: bool = True
    rotary_base: int = 500000
    max_seq_len: int = 16384
    pad_token_id: int = 1
    block_size: int = 32
    noise_schedule: str = "log-linear"
    noise_eps: float = 1e-3
    sampling_eps: float = 1e-3
    sampling_use_float64: bool = True
    causal_x0: bool = False
    causal_xt: bool = False
    align_prompt_to_block: bool = True
    loophole: bool = True
    loop_layers: list[int] = field(default_factory=lambda: [2, 3, 4, 5, 6])
    loop_train_max_loops: int = 4
    loop_inference_loops: int = 4
    loop_seed: int = 42
    loop_iter_conditioning: bool = False
    loop_input_injection: str | None = "prelude"
    loop_state_init: str = "noise"
    special_tokens: dict[str, str] = field(
        default_factory=lambda: {
            "im_start": "<|im_start|>",
            "im_end": "<|im_end|>",
            "think": "<think>",
            "think_end": "</think>",
            "eos": "<|endoftext|>",
            "pad": "<|pad|>",
        }
    )

    @classmethod
    def from_json(cls, path: Path) -> "BasilConfig":
        raw = json.loads(path.read_text(encoding="utf-8"))
        valid = {k: v for k, v in raw.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


class BasilModel(nn.Module):
    def __init__(self, cfg: BasilConfig):
        super().__init__()
        self.model_args = cfg
        self.backbone = DiTBackbone(
            vocab_size=cfg.vocab_size,
            hidden_size=cfg.dim,
            n_layers=cfg.n_layers,
            n_heads=cfg.n_heads,
            cond_dim=cfg.cond_dim,
            mlp_ratio=cfg.mlp_ratio,
            dropout=cfg.dropout,
            adaLN=cfg.adaLN,
            rotary_base=cfg.rotary_base,
            loop_layers=cfg.loop_layers or None,
            train_max_loops=cfg.loop_train_max_loops,
            inference_loops=cfg.loop_inference_loops,
            loop_seed=cfg.loop_seed,
            loop_iter_conditioning=cfg.loop_iter_conditioning,
            loop_input_injection=cfg.loop_input_injection,
            loop_state_init=cfg.loop_state_init,
            loophole=cfg.loophole,
        )
        self.noise = LogLinearNoise(cfg.noise_eps)
