"""Grouped-Query Attention (GQA) with QK-Norm, YaRN RoPE, and KV Cache."""

from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from keditherapist.config import ModelConfig
from keditherapist.models.norms import RMSNorm
from keditherapist.models.rope_yarn import YaRNRotaryEmbedding, apply_rotary_pos_emb


class GroupedQueryAttention(nn.Module):
    """
    Modern Grouped-Query Attention with optional QK-Norm and YaRN Rotary Embeddings.
    Supports KV caching for fast autoregressive generation, reasoning, and tool calling.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.d_model = config.d_model
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.n_rep = self.n_heads // self.n_kv_heads
        self.qk_norm = config.qk_norm
        self.dropout = config.dropout

        self.q_proj = nn.Linear(self.d_model, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, self.d_model, bias=False)

        if self.qk_norm:
            self.q_norm = RMSNorm(self.head_dim, eps=config.norm_eps)
            self.k_norm = RMSNorm(self.head_dim, eps=config.norm_eps)

        self.rotary_emb = YaRNRotaryEmbedding(
            dim=self.head_dim,
            max_seq_len=config.max_seq_len,
            base=config.rope_theta,
            yarn_config=config.yarn,
        )

    def _repeat_kv(self, x: torch.Tensor) -> torch.Tensor:
        if self.n_rep == 1:
            return x
        bsz, n_kv, seq_len, head_dim = x.shape
        return (
            x[:, :, None, :, :]
            .expand(bsz, n_kv, self.n_rep, seq_len, head_dim)
            .reshape(bsz, n_kv * self.n_rep, seq_len, head_dim)
        )

    def forward(
        self,
        x: torch.Tensor,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        bsz, seq_len, _ = x.shape
        offset = past_kv[0].shape[2] if past_kv is not None else 0

        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if self.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        cos, sin = self.rotary_emb(q, seq_len=seq_len, offset=offset)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)

        present_kv = (k, v) if use_cache else None

        k_expanded = self._repeat_kv(k)
        v_expanded = self._repeat_kv(v)

        is_causal = (past_kv is None) and (seq_len > 1)
        attn_out = F.scaled_dot_product_attention(
            q,
            k_expanded,
            v_expanded,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=is_causal,
        )

        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_heads * self.head_dim)
        return self.o_proj(attn_out), present_kv
