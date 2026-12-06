"""
Export KediTherapist checkpoints to standard GGUF format (compatible with llama.cpp, Ollama, LM Studio).

Architectural mapping:
- KediTherapist's dense `llama_gqa` (pre-RMSNorm, GQA with per-head QK-Norm applied before half-split
  NeoX RoPE, SwiGLU MLP, no QKV/MLP biases, tied embeddings) maps 1-to-1 to `llama.cpp`'s `qwen3`
  architecture (`LLM_ARCH_QWEN3`).
- KediTokenizer (`Digits(individual_digits=True)` + `ByteLevel(use_regex=True)`) maps 1-to-1 to
  `llama.cpp`'s `tokenizer.ggml.model = "gpt2"` + `tokenizer.ggml.pre = "smollm"`.
- Note: `llama.cpp`'s `qwen3` graph omits final logit soft-capping (`30 * tanh(x / 30)`). Because
  `tanh` is strictly monotonic and typical raw logits stay well within `[-15, +19]`, greedy argmax
  is 100% identical and sampling behavior is closely preserved.

Examples:
    .venv\\Scripts\\python export_gguf.py --ckpt checkpoints/nano_sft_psycopref/llama_gqa_nano_sft.pt --quants f16 q8_0 q4_0 --license cc-by-nc-4.0
    .venv\\Scripts\\python export_gguf.py --ckpt ... --repo edededdy/KediTherapist-nano-sft-GGUF --base-model-repo edededdy/KediTherapist-nano-sft --license cc-by-nc-4.0 --push
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import gguf
import numpy as np
import torch

from keditherapist.config import ModelConfig
from keditherapist.data.sft_dataset import DEFAULT_SYSTEM_PROMPT
from keditherapist.tokenizer.tokenizer import KediTokenizer


QUANT_MAP: Dict[str, Tuple[gguf.GGMLQuantizationType, gguf.LlamaFileType]] = {
    "f32": (gguf.GGMLQuantizationType.F32, gguf.LlamaFileType.ALL_F32),
    "f16": (gguf.GGMLQuantizationType.F16, gguf.LlamaFileType.MOSTLY_F16),
    "bf16": (gguf.GGMLQuantizationType.BF16, gguf.LlamaFileType.MOSTLY_BF16),
    "q8_0": (gguf.GGMLQuantizationType.Q8_0, gguf.LlamaFileType.MOSTLY_Q8_0),
    "q4_0": (gguf.GGMLQuantizationType.Q4_0, gguf.LlamaFileType.MOSTLY_Q4_0),
}


def build_chat_template(system_prompt: str) -> str:
    """Build a Jinja2 chat template matching `<|bos|><|system|>...<|user|>...<|assistant|>...<|eos|>`."""
    escaped = system_prompt.replace("\\", "\\\\").replace("'", "\\'")
    return (
        "{%- if not messages or messages[0]['role'] != 'system' -%}"
        f"<|bos|><|system|>{escaped}"
        "{%- else -%}"
        "<|bos|>"
        "{%- endif -%}"
        "{%- for message in messages -%}"
        "{%- if message['role'] == 'system' -%}"
        "<|system|>{{ message['content'] }}"
        "{%- elif message['role'] == 'user' -%}"
        "<|user|>{{ message['content'] }}"
        "{%- elif message['role'] == 'assistant' -%}"
        "<|assistant|>{{ message['content'] }}<|eos|>"
        "{%- endif -%}"
        "{%- endfor -%}"
        "{%- if add_generation_prompt -%}"
        "<|assistant|>"
        "{%- endif -%}"
    )


def _extract_tokenizer_gguf_data(tok_path: str) -> Tuple[List[str], List[int], List[str]]:
    """Extract ordered token strings, GGUF TokenTypes, and BPE merge strings from `tokenizer.json`."""
    raw = json.loads(Path(tok_path).read_text(encoding="utf-8"))
    vocab: Dict[str, int] = raw["model"]["vocab"]
    n_vocab = len(vocab)
    tokens: List[Optional[str]] = [None] * n_vocab
    for tok_str, idx in vocab.items():
        tokens[idx] = tok_str
    if any(t is None for t in tokens):
        raise ValueError("Tokenizer vocabulary has non-contiguous token IDs.")

    special_ids = {
        item["id"]: item["content"]
        for item in raw.get("added_tokens", [])
        if item.get("special", False)
    }
    token_types: List[int] = []
    for idx in range(n_vocab):
        if idx in special_ids:
            if special_ids[idx] == "<|unk|>":
                token_types.append(int(gguf.TokenType.UNKNOWN))
            else:
                token_types.append(int(gguf.TokenType.CONTROL))
        else:
            token_types.append(int(gguf.TokenType.NORMAL))

    raw_merges = raw["model"].get("merges", [])
    merges: List[str] = [
        f"{m[0]} {m[1]}" if isinstance(m, (list, tuple)) else str(m)
        for m in raw_merges
    ]
    return [t for t in tokens if t is not None], token_types, merges


def _map_state_dict_to_qwen3(
    state: Dict[str, torch.Tensor],
    cfg: ModelConfig,
) -> List[Tuple[str, np.ndarray, bool]]:
    """
    Map KediTherapist state_dict entries to `(gguf_name, numpy_f32_array, is_1d_norm)`.
    Omits `output.weight` when `tie_word_embeddings=True` (llama.cpp ties it to `token_embd.weight`).
    """
    mapped: List[Tuple[str, np.ndarray, bool]] = []

    def _np(key: str) -> np.ndarray:
        return state[key].detach().to(torch.float32).cpu().numpy()

    mapped.append(("token_embd.weight", _np("tok_embeddings.weight"), False))
    if not cfg.tie_word_embeddings and "lm_head.weight" in state:
        mapped.append(("output.weight", _np("lm_head.weight"), False))
    mapped.append(("output_norm.weight", _np("norm.weight"), True))

    for i in range(cfg.n_layers):
        p = f"layers.{i}"
        g = f"blk.{i}"
        mapped.append((f"{g}.attn_norm.weight", _np(f"{p}.input_norm.weight"), True))
        mapped.append((f"{g}.attn_q.weight", _np(f"{p}.attn.q_proj.weight"), False))
        mapped.append((f"{g}.attn_k.weight", _np(f"{p}.attn.k_proj.weight"), False))
        mapped.append((f"{g}.attn_v.weight", _np(f"{p}.attn.v_proj.weight"), False))
        mapped.append((f"{g}.attn_output.weight", _np(f"{p}.attn.o_proj.weight"), False))
        if cfg.qk_norm:
            mapped.append((f"{g}.attn_q_norm.weight", _np(f"{p}.attn.q_norm.weight"), True))
            mapped.append((f"{g}.attn_k_norm.weight", _np(f"{p}.attn.k_norm.weight"), True))
        mapped.append((f"{g}.ffn_norm.weight", _np(f"{p}.post_attn_norm.weight"), True))
        mapped.append((f"{g}.ffn_gate.weight", _np(f"{p}.mlp.gate_proj.weight"), False))
        mapped.append((f"{g}.ffn_up.weight", _np(f"{p}.mlp.up_proj.weight"), False))
        mapped.append((f"{g}.ffn_down.weight", _np(f"{p}.mlp.down_proj.weight"), False))

    return mapped


def _encode_tensor(
    arr_f32: np.ndarray,
    is_1d_norm: bool,
    qtype: gguf.GGMLQuantizationType,
    tensor_name: str,
) -> Tuple[np.ndarray, gguf.GGMLQuantizationType]:
    """Keep 1D norm tensors in F32; convert/quantize 2D weights to target GGUF type."""
    if is_1d_norm or qtype == gguf.GGMLQuantizationType.F32:
        return arr_f32.astype(np.float32), gguf.GGMLQuantizationType.F32

    # Keep tied token_embd/output at Q8_0 when exporting Q4_0 to protect tiny-model output quality
    effective_qtype = qtype
    if qtype == gguf.GGMLQuantizationType.Q4_0 and tensor_name in ("token_embd.weight", "output.weight"):
        effective_qtype = gguf.GGMLQuantizationType.Q8_0

    if effective_qtype == gguf.GGMLQuantizationType.F16:
        return arr_f32.astype(np.float16), gguf.GGMLQuantizationType.F16
    if effective_qtype == gguf.GGMLQuantizationType.BF16:
        return gguf.quants.quantize(arr_f32, gguf.GGMLQuantizationType.BF16), gguf.GGMLQuantizationType.BF16

    quantized = gguf.quants.quantize(arr_f32, effective_qtype)
    return quantized, effective_qtype


def export_one_gguf(
    *,
    state: Dict[str, torch.Tensor],
    cfg: ModelConfig,
    tok_path: str,
    out_path: Path,
    quant_name: str,
    model_name: str,
    license_id: str,
    is_sft: bool,
    system_prompt: Optional[str] = None,
) -> Dict[str, float]:
    """Write a single GGUF file and return basic verification stats."""
    qkey = quant_name.lower()
    if qkey not in QUANT_MAP:
        raise ValueError(f"Unsupported quant '{quant_name}'. Supported: {list(QUANT_MAP.keys())}")
    qtype, file_type = QUANT_MAP[qkey]

    tokens, token_types, merges = _extract_tokenizer_gguf_data(tok_path)
    tok = KediTokenizer.load(tok_path)
    if len(tokens) != cfg.vocab_size:
        raise ValueError(f"Tokenizer vocab ({len(tokens)}) != model vocab_size ({cfg.vocab_size})")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(str(out_path), arch="qwen3")

    # General metadata (no dataset details)
    writer.add_name(model_name)
    writer.add_basename("KediTherapist")
    writer.add_size_label(f"{round(sum(p.numel() for p in state.values()) / 1e6)}M")
    writer.add_finetune("sft" if is_sft else "base")
    writer.add_license(license_id)
    writer.add_languages(["en"])
    writer.add_file_type(file_type)
    writer.add_quantization_version(gguf.GGML_QUANT_VERSION)

    # Architecture metadata (Qwen3 = pre-RMSNorm + GQA + QK-Norm + NeoX RoPE + SwiGLU)
    writer.add_context_length(cfg.max_seq_len)
    writer.add_embedding_length(cfg.d_model)
    writer.add_block_count(cfg.n_layers)
    writer.add_feed_forward_length(cfg.d_ff)
    writer.add_head_count(cfg.n_heads)
    writer.add_head_count_kv(cfg.n_kv_heads)
    writer.add_key_length(cfg.head_dim)
    writer.add_value_length(cfg.head_dim)
    writer.add_layer_norm_rms_eps(cfg.norm_eps)
    writer.add_rope_freq_base(cfg.rope_theta)
    writer.add_rope_dimension_count(cfg.head_dim)

    # Tokenizer metadata (`smollm` pre-tokenizer = `\p{N}` individual digits + GPT-2 ByteLevel regex)
    writer.add_tokenizer_model("gpt2")
    writer.add_tokenizer_pre("smollm")
    writer.add_token_list(tokens)
    writer.add_token_types(token_types)
    writer.add_token_merges(merges)
    writer.add_bos_token_id(tok.bos_id)
    writer.add_eos_token_id(tok.eos_id)
    writer.add_unk_token_id(tok.unk_id)
    writer.add_pad_token_id(tok.pad_id)
    writer.add_add_bos_token(not is_sft)
    writer.add_add_eos_token(False)

    # Default decoding recommendations & chat template
    writer.add_sampling_temp(0.7)
    writer.add_sampling_top_k(40)
    if is_sft:
        writer.add_chat_template(build_chat_template(system_prompt or DEFAULT_SYSTEM_PROMPT))

    # Tensors
    mapped = _map_state_dict_to_qwen3(state, cfg)
    max_quant_err = 0.0
    for name, arr_f32, is_1d_norm in mapped:
        encoded, used_qtype = _encode_tensor(arr_f32, is_1d_norm, qtype, name)
        writer.add_tensor(name, encoded, raw_dtype=used_qtype)
        if not is_1d_norm and used_qtype != gguf.GGMLQuantizationType.F32:
            if used_qtype == gguf.GGMLQuantizationType.F16:
                deq = encoded.astype(np.float32)
            else:
                deq = gguf.quants.dequantize(encoded, used_qtype)
            err = float(np.abs(arr_f32 - deq).max())
            if err > max_quant_err:
                max_quant_err = err

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    # Round-trip structural verification with GGUFReader
    reader = gguf.GGUFReader(str(out_path))
    if len(reader.tensors) != len(mapped):
        raise RuntimeError(f"GGUF verification failed: expected {len(mapped)} tensors, got {len(reader.tensors)}")

    size_mb = out_path.stat().st_size / 1e6
    return {
        "n_tensors": float(len(reader.tensors)),
        "size_mb": size_mb,
        "max_quant_err": max_quant_err,
    }


def build_gguf_readme(
    *,
    repo_name: str,
    base_model_repo: str,
    license_id: str,
    exported_files: Sequence[Tuple[str, str, float]],
    is_sft: bool,
    system_prompt: Optional[str],
    hf_repo_id: str,
) -> str:
    rows = "\n".join(
        f"| `{fname}` | `{qname.upper()}` | {size_mb:.1f} MB | "
        + (
            "Full unquantized 32-bit float (bit-exact to `model.safetensors`)"
            if qname == "f32"
            else "Unquantized half-precision (`float16`)"
            if qname == "f16"
            else "Unquantized bfloat16 (`bfloat16`)"
            if qname == "bf16"
            else "Virtually lossless 8-bit quantization (recommended)"
            if qname == "q8_0"
            else "Compact 4-bit weights with 8-bit tied embeddings"
            if qname == "q4_0"
            else qname.upper()
        )
        + " |"
        for fname, qname, size_mb in exported_files
    )
    default_q8 = next((f for f, q, _ in exported_files if q == "q8_0"), exported_files[0][0])
    chat_note = (
        f"""
## Running with `llama.cpp` or Ollama

The GGUF files embed the `<|bos|><|system|>...<|user|>...<|assistant|>...<|eos|>` Jinja chat template and default system prompt automatically.

**llama.cpp (`llama-cli`):**
```bash
llama-cli -hf {hf_repo_id}:Q8_0 --temp 0.7 --top-k 40 -cnv
```

**Ollama:**
```bash
ollama run hf.co/{hf_repo_id}:Q8_0
```

Or download `{default_q8}` locally:
```bash
llama-cli -m {default_q8} --temp 0.7 --top-k 40 -cnv
```
"""
        if is_sft
        else f"""
## Running with `llama.cpp`

```bash
llama-cli -m {default_q8} -p "In cognitive behavioral therapy, " -n 80 --temp 0.7 --top-k 40
```
"""
    )

    return f"""---
license: {license_id}
language:
- en
pipeline_tag: text-generation
base_model: {base_model_repo}
tags:
- gguf
- llama.cpp
- ollama
- llama
- grouped-query-attention
- tiny
- keditherapist
- psychology
- therapy
{"- sft\n- chat\n- conversational" if is_sft else "- base"}
---

# {repo_name}

GGUF quantizations of [`{base_model_repo}`](https://huggingface.co/{base_model_repo}) for local CPU / GPU inference with `llama.cpp`, Ollama, and LM Studio.

> **Disclaimer:** This is a **tiny 25.2M-parameter research and educational artifact**. It frequently makes factual or logical slips and does **not** provide reliable safety or crisis escalation. **Never use it for medical, clinical, crisis, or mental-health advice.**

## Available GGUF Files

| File | Quantization | Size | Notes |
|---|---|---|---|
{rows}

## Compatibility Notes

- Exported under the `qwen3` GGUF architecture (`LLM_ARCH_QWEN3`), which matches KediTherapist's dense Llama-style GQA + per-head QK-Norm + NeoX RoPE + SwiGLU + tied-embedding layout 1-to-1.
- Uses `tokenizer.ggml.pre = "smollm"` (`\\p{{N}}` individual-digit splitting + GPT-2 byte-level BPE regex) to match `KediTokenizer` exactly.
- `llama.cpp`'s `qwen3` graph omits final logit soft-capping (`30 * tanh(x / 30)`); greedy argmax is identical and sampling at `temp ≈ 0.7, top-k ≈ 40` behaves closely to PyTorch.
{chat_note}
*Exported {time.strftime('%Y-%m-%d')} by `export_gguf.py`.*
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="KediTherapist checkpoint (.pt)")
    ap.add_argument("--data-dir", default="data/therapy_mix", help="Directory containing tokenizer.json")
    ap.add_argument("--quants", nargs="+", default=["f16", "q8_0", "q4_0"], choices=list(QUANT_MAP.keys()))
    ap.add_argument("--out-dir", default=None, help="Output folder (default: release/<model_name>-GGUF)")
    ap.add_argument("--model-name", default=None, help="Model name prefix (auto-detected from checkpoint)")
    ap.add_argument("--base-model-repo", default=None, help="Source HF model repo for the GGUF README")
    ap.add_argument("--license", default="cc-by-nc-4.0", help="SPDX / HF license identifier")
    ap.add_argument("--repo", default=None, help="HF repo id to publish GGUFs to (e.g. <user>/KediTherapist-nano-sft-GGUF)")
    ap.add_argument("--push", action="store_true", help="Upload the GGUF folder to Hugging Face Hub")
    ap.add_argument("--private", action="store_true", help="Create the HF repo as private")
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = ModelConfig(**ck["model_config"])
    state = ck["model_state_dict"]
    is_sft = bool(ck.get("sft"))
    sys_prompt = ck.get("system_prompt")

    variant = "sft" if is_sft else "base"
    base_name = args.model_name or f"KediTherapist-{cfg.scale_name}-{variant}"
    gguf_repo_name = f"{base_name}-GGUF"
    out_dir = Path(args.out_dir or f"release/{gguf_repo_name}")
    tok_path = str(Path(args.data_dir) / "tokenizer.json")

    exported: List[Tuple[str, str, float]] = []
    for q in args.quants:
        fname = f"{base_name}-{q.upper()}.gguf"
        out_path = out_dir / fname
        stats = export_one_gguf(
            state=state,
            cfg=cfg,
            tok_path=tok_path,
            out_path=out_path,
            quant_name=q,
            model_name=base_name,
            license_id=args.license,
            is_sft=is_sft,
            system_prompt=sys_prompt,
        )
        exported.append((fname, q, stats["size_mb"]))
        print(
            f"[GGUF] Wrote {out_path} ({stats['size_mb']:.2f} MB, "
            f"{int(stats['n_tensors'])} tensors, max_quant_err={stats['max_quant_err']:.5f})"
        )

    hf_repo = args.repo or f"edededdy/{gguf_repo_name}"
    base_repo = args.base_model_repo or f"edededdy/{base_name}"
    readme = build_gguf_readme(
        repo_name=gguf_repo_name,
        base_model_repo=base_repo,
        license_id=args.license,
        exported_files=exported,
        is_sft=is_sft,
        system_prompt=sys_prompt,
        hf_repo_id=hf_repo,
    )
    (out_dir / "README.md").write_text(readme, encoding="utf-8")
    print(f"[GGUF] Wrote {out_dir / 'README.md'}")

    if args.push:
        from huggingface_hub import HfApi

        api = HfApi()
        repo = args.repo or f"{api.whoami()['name']}/{gguf_repo_name}"
        api.create_repo(repo, repo_type="model", private=args.private, exist_ok=True)
        api.upload_folder(
            repo_id=repo,
            folder_path=str(out_dir),
            repo_type="model",
            commit_message=f"Release {gguf_repo_name}",
        )
        print(f"Published: https://huggingface.co/{repo}")


if __name__ == "__main__":
    main()
