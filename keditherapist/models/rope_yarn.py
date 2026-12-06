"""Rotary Position Embeddings (RoPE) with full YaRN context window extension support."""

import math
from typing import Tuple
import torch
import torch.nn as nn
from keditherapist.config import YaRNConfig


def _yarn_find_correction_dim(
    num_rotations: float,
    dim: int,
    base: float = 10000.0,
    max_position_embeddings: int = 1024,
) -> float:
    """Compute dimension index corresponding to a given number of rotations."""
    return (dim * math.log(max_position_embeddings / (num_rotations * 2 * math.pi))) / (2 * math.log(base))


def _yarn_find_correction_range(
    low_rot: float,
    high_rot: float,
    dim: int,
    base: float = 10000.0,
    max_position_embeddings: int = 1024,
) -> Tuple[int, int]:
    low = math.floor(_yarn_find_correction_dim(low_rot, dim, base, max_position_embeddings))
    high = math.ceil(_yarn_find_correction_dim(high_rot, dim, base, max_position_embeddings))
    return max(low, 0), min(high, dim - 1)


def _yarn_linear_ramp_mask(min_idx: float, max_idx: float, dim: int) -> torch.Tensor:
    if min_idx == max_idx:
        max_idx += 0.001
    linear_func = (torch.arange(dim, dtype=torch.float32) - min_idx) / (max_idx - min_idx)
    return torch.clamp(linear_func, 0.0, 1.0)


class YaRNRotaryEmbedding(nn.Module):
    """
    Rotary Positional Embedding with native YaRN (Yet another RoPE extensioN) support.
    Allows seamless extension of context length beyond pretraining `original_max_seq_len`.
    """

    def __init__(
        self,
        dim: int,
        max_seq_len: int = 1024,
        base: float = 10000.0,
        yarn_config: YaRNConfig | None = None,
    ):
        super().__init__()
        self.dim = dim
        self.max_seq_len = max_seq_len
        self.base = base
        self.yarn_config = yarn_config or YaRNConfig(original_max_seq_len=max_seq_len)

        inv_freq, mscale = self._compute_inv_freq_and_mscale()
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.mscale: float = mscale
        self._build_cache(max_seq_len)

    def _compute_inv_freq_and_mscale(self) -> Tuple[torch.Tensor, float]:
        pos_freqs = self.base ** (torch.arange(0, self.dim, 2, dtype=torch.float32) / self.dim)
        inv_freq_extrapolation = 1.0 / pos_freqs

        if not self.yarn_config.enabled or self.yarn_config.scale_factor <= 1.0:
            return inv_freq_extrapolation, 1.0

        scale = self.yarn_config.scale_factor
        orig_len = self.yarn_config.original_max_seq_len
        inv_freq_interpolation = 1.0 / (scale * pos_freqs)

        low, high = _yarn_find_correction_range(
            self.yarn_config.beta_fast,
            self.yarn_config.beta_slow,
            self.dim,
            self.base,
            orig_len,
        )
        # 1 - ramp means high frequencies (low indices) extrapolate, low frequencies interpolate
        inv_freq_mask = 1.0 - _yarn_linear_ramp_mask(low, high, self.dim // 2)
        inv_freq = inv_freq_interpolation * (1.0 - inv_freq_mask) + inv_freq_extrapolation * inv_freq_mask
        mscale = self.yarn_config.get_mscale()
        return inv_freq, mscale

    def _build_cache(self, seq_len: int) -> None:
        self.max_seq_len_cached = seq_len
        t = torch.arange(seq_len, device=self.inv_freq.device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos() * self.mscale, persistent=False)
        self.register_buffer("sin_cached", emb.sin() * self.mscale, persistent=False)

    def extend_context(self, new_max_seq_len: int, scale_factor: float | None = None) -> None:
        """Dynamically enable or update YaRN scaling for longer context evaluation/training."""
        orig_len = self.yarn_config.original_max_seq_len
        if scale_factor is None:
            scale_factor = max(1.0, new_max_seq_len / orig_len)
        self.yarn_config.enabled = scale_factor > 1.0
        self.yarn_config.scale_factor = scale_factor
        self.max_seq_len = new_max_seq_len
        inv_freq, mscale = self._compute_inv_freq_and_mscale()
        self.inv_freq = inv_freq.to(self.cos_cached.device)
        self.mscale = mscale
        self._build_cache(new_max_seq_len)

    def forward(self, x: torch.Tensor, seq_len: int, offset: int = 0) -> Tuple[torch.Tensor, torch.Tensor]:
        total_len = seq_len + offset
        if total_len > self.max_seq_len_cached:
            self._build_cache(total_len)
        cos = self.cos_cached[offset:total_len].to(dtype=x.dtype)
        sin = self.sin_cached[offset:total_len].to(dtype=x.dtype)
        return cos, sin


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply rotary positional embeddings to Query and Key tensors.
    q, k shape: (batch, n_heads, seq_len, head_dim)
    cos, sin shape: (seq_len, head_dim)
    """
    cos = cos.unsqueeze(0).unsqueeze(0)  # (1, 1, seq_len, head_dim)
    sin = sin.unsqueeze(0).unsqueeze(0)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed
