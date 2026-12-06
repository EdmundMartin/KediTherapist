"""Dense Llama-style GQA Decoder-Only Language Model (replicated from ChonkyKedi)."""

import json
import math
import os
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from keditherapist.config import ModelConfig
from keditherapist.models.attention_gqa import GroupedQueryAttention
from keditherapist.models.mlp import SwiGLUMLP
from keditherapist.models.norms import RMSNorm


class KediDecoderLayer(nn.Module):
    """Single Llama-style Transformer Decoder Block with pre-RMSNorm, GQA+QK-Norm+RoPE, and SwiGLU MLP."""

    def __init__(self, config: ModelConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.layer_type = "gqa"
        self.input_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.post_attn_norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.attn = GroupedQueryAttention(config)
        self.mlp = SwiGLUMLP(config.d_model, config.d_ff, dropout=config.dropout)

    def forward(
        self,
        x: torch.Tensor,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        attn_out, present_kv = self.attn(self.input_norm(x), past_kv=past_kv, use_cache=use_cache)
        x = x + attn_out
        x = x + self.mlp(self.post_attn_norm(x))
        return x, present_kv


class KediTherapistModel(nn.Module):
    """
    KediTherapist Causal Language Model (Llama-style GQA).
    Faithfully replicates ChonkyKedi's `llama_gqa` architecture:
    - Pre-RMSNorm + SwiGLU MLP + Grouped-Query Attention with QK-Norm & YaRN RoPE
    - Depth-scaled initialization, tied embeddings, and optional logit soft-capping
    - Dynamic/static YaRN context window scaling (`extend_context_yarn`)
    - KV-cached generation with reasoning (`<|think|>`) and tool-calling (`<|tool_call|>`) support
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.tok_embeddings = nn.Embedding(config.vocab_size, config.d_model)
        self.layers = nn.ModuleList(
            [KediDecoderLayer(config, idx) for idx in range(config.n_layers)]
        )
        self.norm = RMSNorm(config.d_model, eps=config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        if config.tie_word_embeddings:
            self.lm_head.weight = self.tok_embeddings.weight

        self._init_weights()

    def _init_weights(self) -> None:
        """Depth-scaled initialization for stable scaling across model sizes."""
        std = 0.02
        residual_std = std / math.sqrt(2.0 * self.config.n_layers)

        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                if name.endswith("o_proj") or name.endswith("down_proj"):
                    nn.init.normal_(module.weight, mean=0.0, std=residual_std)
                else:
                    nn.init.normal_(module.weight, mean=0.0, std=std)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=std)

    def count_parameters(self, include_embeddings: bool = True) -> int:
        total = sum(p.numel() for p in self.parameters() if p.requires_grad)
        if not include_embeddings:
            emb_params = self.tok_embeddings.weight.numel()
            if not self.config.tie_word_embeddings:
                emb_params += self.lm_head.weight.numel()
            return total - emb_params
        return total

    @classmethod
    def from_pretrained(cls, folder: str, device: str = "cpu") -> "KediTherapistModel":
        """Load a release folder (`config.json` + `model.safetensors`)."""
        from safetensors.torch import load_file

        with open(os.path.join(folder, "config.json"), encoding="utf-8") as f:
            model = cls(ModelConfig(**json.load(f)))
        state = load_file(os.path.join(folder, "model.safetensors"), device=device)
        missing, unexpected = model.load_state_dict(state, strict=False)
        allowed = {"lm_head.weight"} if model.config.tie_word_embeddings else set()
        if unexpected or set(missing) - allowed:
            raise RuntimeError(f"weights don't match the config: missing {missing}, unexpected {unexpected}")
        return model.to(device).eval()

    def extend_context_yarn(self, new_max_seq_len: int, scale_factor: Optional[float] = None) -> None:
        """Enable YaRN context extension across all rotary-equipped layers in the model."""
        orig_len = self.config.yarn.original_max_seq_len
        if scale_factor is None:
            scale_factor = max(1.0, new_max_seq_len / orig_len)
        self.config.yarn.enabled = scale_factor > 1.0
        self.config.yarn.scale_factor = scale_factor
        self.config.max_seq_len = new_max_seq_len

        for layer in self.layers:
            if hasattr(layer.attn, "rotary_emb"):
                layer.attn.rotary_emb.extend_context(new_max_seq_len, scale_factor=scale_factor)

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        loss_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        use_cache: bool = False,
    ) -> Dict[str, Any]:
        h = self.tok_embeddings(input_ids)
        present_key_values = [] if use_cache else None

        for idx, layer in enumerate(self.layers):
            layer_past = past_key_values[idx] if past_key_values is not None else None
            h, present_kv = layer(h, past_kv=layer_past, use_cache=use_cache)
            if use_cache:
                present_key_values.append(present_kv)

        h = self.norm(h)
        logits = self.lm_head(h)

        if self.config.logit_softcap > 0.0:
            cap = self.config.logit_softcap
            logits = cap * torch.tanh(logits / cap)

        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            if loss_mask is not None:
                shift_mask = loss_mask[..., 1:].contiguous().float()
                per_token_loss = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                    reduction="none",
                ).view(shift_labels.shape)
                loss = (per_token_loss * shift_mask).sum() / shift_mask.sum().clamp(min=1.0)
            else:
                loss = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                    ignore_index=-100,
                )

        return {
            "logits": logits,
            "loss": loss,
            "past_key_values": present_key_values,
        }

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 128,
        temperature: float = 0.7,
        top_k: int = 40,
        stop_token_ids: Optional[List[int]] = None,
        tool_executor: Optional[Callable[[Dict[str, Any]], str]] = None,
        tokenizer: Optional[Any] = None,
    ) -> torch.Tensor:
        """
        Autoregressive generation with KV caching and optional tool-calling loop.
        """
        self.eval()
        stop_set = set(stop_token_ids or [self.config.eos_token_id])
        curr_ids = input_ids
        past_key_values = None
        next_input = curr_ids

        for _ in range(max_new_tokens):
            out = self.forward(next_input, past_key_values=past_key_values, use_cache=True)
            past_key_values = out["past_key_values"]
            next_logits = out["logits"][:, -1, :]

            if temperature <= 0.0:
                next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
            else:
                scaled_logits = next_logits / temperature
                if top_k > 0:
                    v, _ = torch.topk(scaled_logits, min(top_k, scaled_logits.size(-1)))
                    scaled_logits[scaled_logits < v[:, [-1]]] = -float("Inf")
                probs = F.softmax(scaled_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

            curr_ids = torch.cat([curr_ids, next_token], dim=1)
            next_input = next_token

            tok_val = int(next_token[0, 0].item())
            if tok_val in stop_set:
                break

            if (
                tok_val == self.config.tool_call_end_id
                and tool_executor is not None
                and tokenizer is not None
            ):
                seq_list = curr_ids[0].tolist()
                if self.config.tool_call_start_id in seq_list:
                    start_pos = len(seq_list) - 1 - seq_list[::-1].index(self.config.tool_call_start_id)
                    call_ids = seq_list[start_pos + 1 : -1]
                    raw_json = tokenizer.decode(call_ids, skip_special_tokens=True).strip()
                    try:
                        parsed_call = json.loads(raw_json)
                        result_str = str(tool_executor(parsed_call))
                    except Exception as exc:
                        result_str = f"Error executing tool: {exc}"
                    result_wrapped = f"<|tool_result|>{result_str}<|/tool_result|>"
                    res_ids = tokenizer.encode(result_wrapped)
                    res_tensor = torch.tensor([res_ids], dtype=curr_ids.dtype, device=curr_ids.device)
                    curr_ids = torch.cat([curr_ids, res_tensor], dim=1)
                    next_input = res_tensor

        return curr_ids
