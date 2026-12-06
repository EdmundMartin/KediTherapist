"""The KediTherapist model card: one shared template for every scale (modeled after ChonkyKedi).

Populated by `prepare_release.py` from the checkpoint (config + validation history),
optional run parameters, and `evals.jsonl`. Deliberately omits all training data source details
and reports only the total training token count.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import torch

from keditherapist.config import SCALE_PRESETS, ModelConfig, build_model_config

FAMILY = "KediTherapist"
LOGO = "kedi_therapist.jpg"  # optional repo root logo; prepare_release.py copies it if present

# (key, display_name, chance, split_description)
EVAL_TASKS = [
    ("blimp", "BLiMP", 0.50, "1,000 stratified pairs (20 phenomena)"),
    ("sciq_psych", "SciQ (Psychology)", 0.25, "validation + test psychology slice"),
    ("mmlu_hs_psych", "MMLU High School Psychology", 0.25, "validation + test"),
    ("mmlu_prof_psych", "MMLU Professional Psychology", 0.25, "validation + test"),
    ("social_iqa", "SocialIQA", 1 / 3, "validation"),
]

DISCLAIMER = (
    "This is a **tiny base model**, before any instruction tuning or alignment. It continues text; "
    "it does not follow instructions. It is a research and educational artifact: it writes fluent, "
    "in-domain psychology and counseling prose but **frequently makes up facts and loops after a "
    "sentence or two**. **Do not use it for medical, mental-health, or clinical advice.**"
)

SFT_DISCLAIMER = (
    "This is a **tiny supervised fine-tuned (SFT) research model** (25M-class). While it follows "
    "a single-turn supportive chat format, it **frequently makes factual or logical slips, can "
    "misquote the user, and does not provide reliable safety or crisis escalation**. It is strictly "
    "a research and educational artifact — **never use it for medical, clinical, crisis, or "
    "mental-health advice.**"
)


def model_name(scale: str, variant: str = "base") -> str:
    """KediTherapist-<scale>-<variant>, e.g. KediTherapist-pico-base or KediTherapist-nano-sft."""
    return f"{FAMILY}-{scale}-{variant}"


def param_counts(cfg: ModelConfig) -> dict:
    """Total and non-embedding parameters, counted on the meta device."""
    from keditherapist.models.model import KediTherapistModel

    with torch.device("meta"):
        m = KediTherapistModel(cfg)
    return {
        "total": m.count_parameters(include_embeddings=True),
        "non_embedding": m.count_parameters(include_embeddings=False),
    }


def sci(x: float, digits: int = 2) -> str:
    mantissa, exp = f"{x:.{digits - 1}e}".split("e")
    return f"{float(mantissa):g}e{int(exp)}"


def pct(x) -> str:
    return f"{x:.1%}" if x is not None else "–"


def fmt_tokens(tokens: int) -> str:
    if tokens >= 1_000_000_000:
        return f"{tokens / 1e9:,.2f}B"
    return f"{tokens / 1e6:,.0f}M"


def logo_html(src: str | None) -> str:
    return f'<p align="center"><img src="{src}" alt="{FAMILY} logo" width="640"></p>\n\n' if src else ""


def family_table(cfg: ModelConfig) -> str:
    rows = []
    for scale in SCALE_PRESETS:
        c = build_model_config(scale_name=scale, vocab_size=cfg.vocab_size)
        n = param_counts(c)
        cells = [
            f"`{scale}`",
            str(c.d_model),
            str(c.n_layers),
            f"{c.n_heads} / {c.n_kv_heads}",
            str(c.d_ff),
            f"{c.max_seq_len:,}",
            f"{int(c.rope_theta):,}",
            f"{n['total'] / 1e6:,.1f}M",
            f"{n['non_embedding'] / 1e6:,.1f}M",
        ]
        if scale == cfg.scale_name:
            cells = [f"**{x}**" for x in cells]
            cells[0] = f"**`{scale}` ← this model**"
        rows.append("| " + " | ".join(cells) + " |")
    return (
        "| Scale | Hidden | Layers | Heads (query / KV) | FFN | Context | RoPE θ | Total | Non-embedding |\n"
        "|---|---|---|---|---|---|---|---|---|\n" + "\n".join(rows)
    )


def architecture(cfg: ModelConfig, counts: dict) -> str:
    return f"""## Architecture

A dense, Llama-style decoder-only transformer (`{cfg.arch_type}`).

| Component | This model |
|---|---|
| Parameters | {counts['total'] / 1e6:.2f}M total, {counts['non_embedding'] / 1e6:.2f}M excluding the embedding table |
| Layers / hidden size | {cfg.n_layers} / {cfg.d_model}, pre-norm (RMSNorm, eps {cfg.norm_eps:g}) |
| Attention | **Grouped-query attention**: {cfg.n_heads} query heads sharing {cfg.n_kv_heads} key/value heads, head dim {cfg.head_dim}{', **QK-norm**' if cfg.qk_norm else ''} |
| Positions | RoPE (θ = {int(cfg.rope_theta):,}); YaRN scaling available for longer contexts |
| Feed-forward | SwiGLU, {cfg.d_ff} hidden |
| Embeddings | {'Input embedding and output head **tied**' if cfg.tie_word_embeddings else 'Separate input embedding and output head'} |
| Output | Logit soft-cap {cfg.logit_softcap:g} (`cap · tanh(logits / cap)`) |
| Context | {cfg.max_seq_len:,} tokens |"""


def training(counts: dict, run: dict, tokens: int, history: list, hardware: str, vocab_size: int) -> str:
    # elapsed_sec restarts from zero on each resumed session, so sum each session's last value
    secs = [r.get("elapsed_sec") for r in history if r.get("elapsed_sec") is not None]
    wall = sum(a for a, b in zip(secs, secs[1:]) if b < a) + secs[-1] if secs else 0
    hours = wall / 3600 if wall else None
    rate = history[-1].get("tok_per_sec") if history else None
    hw = hardware + (f": {hours:.1f} hours at ~{rate / 1e3:,.1f}K tokens/s" if hours and rate else "")

    tps = run.get("tokens_per_step")
    steps_row = (
        f"{run['steps']:,} × {tps:,} tokens (batch {run['batch']} × {run['seq_len']:,} × {run['grad_accum']} accumulation)"
        if tps and run.get("steps")
        else "?"
    )
    if run.get("lr") and run.get("warmup") is not None and run.get("decay") is not None:
        min_pct = int(round(run.get("min_lr_ratio", 0.1) * 100))
        sched = (
            f"{sci(run['lr'])} peak; **WSD**: {run['warmup']:,} warm-up steps, {run['stable']:,} constant, "
            f"then cosine decay to {min_pct}% of peak over the last {run['decay']:,}"
        )
    else:
        sched = "?"

    tok_label = fmt_tokens(tokens)
    tpp = tokens / max(1, counts["non_embedding"])
    return f"""## Training

| | |
|---|---|
| Data | {tok_label} tokens (~{tpp:.0f} tokens per non-embedding parameter) |
| Tokenizer | Byte-level BPE, {vocab_size:,} tokens, with individual digit splitting and chat, reasoning, and tool-call special tokens |
| Steps | {steps_row} |
| Optimizer | AdamW (β = 0.9, 0.95, ε = 1e-8), weight decay 0.1 (not on norms), gradient clipping 1.0 |
| Learning rate | {sched} |
| Precision | bf16 autocast{', `torch.compile`' if run.get('compile') else ''} |
| Compute | ~{sci(6 * counts['non_embedding'] * tokens)} FLOPs (6 × non-embedding parameters × tokens) |
| Hardware | {hw} |"""


def sft_training(
    counts: dict,
    sft_info: dict,
    history: list,
    hardware: str,
    vocab_size: int,
) -> str:
    secs = [r.get("elapsed_sec") for r in history if r.get("elapsed_sec") is not None]
    wall = secs[-1] if secs else 0
    hours = wall / 3600 if wall else None
    tokens_seen = history[-1].get("tokens_seen", 0) if history else 0
    asst_tokens_seen = history[-1].get("asst_tokens_seen", 0) if history else 0
    rate = (tokens_seen / wall) if (wall and tokens_seen) else None
    hw = hardware + (f": {hours:.2f} hours at ~{rate / 1e3:,.1f}K tokens/s" if hours and rate else "")

    base_desc = sft_info.get("base_model") or f"{FAMILY}-{sft_info.get('scale', 'nano')}-base"
    if sft_info.get("base_tokens"):
        base_desc += f" (pretrained on {fmt_tokens(sft_info['base_tokens'])} tokens)"

    data_desc = sft_info.get("data_summary")
    if data_desc:
        if asst_tokens_seen:
            data_desc += f" ({asst_tokens_seen / 1e6:.2f}M assistant tokens across {sft_info.get('epochs', 3)} epochs)"
    else:
        data_desc = f"{asst_tokens_seen / 1e6:.2f}M assistant tokens across {sft_info.get('epochs', 3)} epochs" if asst_tokens_seen else "–"

    steps = sft_info.get("steps") or (history[-1]["step"] if history else 0)
    batch = sft_info.get("batch", 4)
    grad_accum = sft_info.get("grad_accum", 4)
    lr = sft_info.get("lr", 3e-4)
    min_lr_ratio = sft_info.get("min_lr_ratio", 0.05)
    warmup_pct = int(round(sft_info.get("warmup_ratio", 0.05) * 100))
    wd = sft_info.get("weight_decay", 0.01)

    return f"""## Training (SFT)

| | |
|---|---|
| Base checkpoint | `{base_desc}` |
| SFT data | {data_desc} |
| Loss masking | Assistant tokens + `<|eos|>` only (`loss_mask = 0` on system prompt, user turn, and padding) |
| Tokenizer | Byte-level BPE, {vocab_size:,} tokens (`<|bos|>`, `<|system|>`, `<|user|>`, `<|assistant|>`, `<|eos|>`) |
| Steps | {steps:,} steps ({sft_info.get('epochs', 3)} epochs, effective batch {batch * grad_accum} = {batch} × {grad_accum} accumulation, dynamic padding) |
| Optimizer | AdamW (β = 0.9, 0.95, ε = 1e-8), weight decay {wd:g} (not on norms), gradient clipping 1.0 |
| Learning rate | {sci(lr)} peak; cosine decay to {int(round(min_lr_ratio * 100))}% of peak ({warmup_pct}% linear warm-up) |
| Precision | bf16 autocast |
| Hardware | {hw} |"""


def evaluation(history: list, evals: dict, prompt_style: str = "cloze", is_sft: bool = False) -> str:
    parts = ["## Evaluation"]
    if history:
        v = history[-1]["val_loss"]
        if is_sft:
            parts.append(
                f"| Metric | Value |\n|---|---|\n"
                f"| Held-out SFT assistant loss (nats/token, full test set) | **{v:.3f}** |\n"
                f"| Held-out SFT assistant perplexity | **{math.exp(v):.2f}** |"
            )
            full_pts = [r for r in history if r.get("full_val")]
            if full_pts:
                parts.append(
                    "Full held-out test assistant loss by epoch: "
                    + " → ".join(f"**{r['val_loss']:.3f}** (ep {r['epoch']:.0f})" for r in full_pts)
                )
        else:
            parts.append(
                f"| Metric | Value |\n|---|---|\n"
                f"| Validation loss (nats/token, held-out) | **{v:.3f}** |\n"
                f"| Perplexity | {math.exp(v):.1f} |"
            )
            idx = sorted({round(i * (len(history) - 1) / 7) for i in range(8)})
            per_step = history[-1].get("tokens_processed", 0) / max(1, history[-1]["step"])
            parts.append(
                "Validation loss over training: "
                + " → ".join(
                    f"{history[i]['val_loss']:.2f} ({history[i]['step'] * per_step / 1e6:.0f}M tok)" for i in idx
                )
            )

    if evals:
        rows = []
        for key, name, chance, split in EVAL_TASKS:
            if key in evals:
                r, n = evals[key], int(evals[key]["n_samples"])
                if n <= 0:
                    continue
                se = math.sqrt(r["acc_norm"] * (1 - r["acc_norm"]) / n)
                rows.append(
                    f"| {name} | {r['acc_norm']:.1%} ± {se:.1%} | {r['acc']:.1%} | "
                    f"{r['gold_bpb']:.3f} | {n:,} | {split} | {chance:.0%} |"
                )
        if rows:
            parts.append(
                f"""### Zero-shot Cloze benchmarks (`main.py --mode bench --prompt-style {prompt_style}`)

| Task | acc_norm | acc | gold_bpb | Items | Split | Chance |
|---|---|---|---|---|---|---|
{chr(10).join(rows)}

Each answer choice is scored by continuation log-likelihood in **{prompt_style}** format (in-place blank substitution for fill-in-the-blank items, natural prose continuation for stems/questions, and full-sentence scoring for BLiMP minimal pairs). **acc_norm** divides log-likelihood by the continuation's length in UTF-8 bytes; **acc** does not; **gold_bpb** is bits per byte on the correct continuation (lower is better). ± is one standard error."""
            )

    if len(parts) == 1:
        parts.append("*(no evaluations logged for this checkpoint yet)*")
    return "\n\n".join(parts)


def comparison(columns: list[tuple]) -> str:
    """Optional multi-scale comparison table across KediTherapist checkpoints."""
    if len(columns) < 2:
        return ""

    def norm(e: dict, t: str):
        v = e.get(t)
        return v["acc_norm"] if isinstance(v, dict) else v

    rows = [
        ("Parameters (total)", [f"{c[1] / 1e6:.1f}M" for c in columns]),
        ("Non-embedding parameters", [f"{c[2] / 1e6:.1f}M" for c in columns]),
        ("Training tokens", [c[3] for c in columns]),
    ]
    rows += [
        (f"{name} (acc_norm)", [pct(norm(c[4], key)) for c in columns])
        for key, name, _, _ in EVAL_TASKS
        if any(norm(c[4], key) is not None for c in columns)
    ]
    rows.append(("Validation loss (held-out)", [f"{c[5]:.3f}" if c[5] is not None else "–" for c in columns]))
    table = "\n".join(f"| {n} | " + " | ".join(v) + " |" for n, v in rows)
    return f"""### Scale Comparison

| | {" | ".join(c[0] for c in columns)} |
|---|{"---|" * len(columns)}
{table}
"""


def usage(code_url: str | None, is_sft: bool = False, system_prompt: str | None = None) -> str:
    pkg = f"the `keditherapist` package from [the training code]({code_url})" if code_url else "the `keditherapist` package"
    if is_sft:
        sys_p = system_prompt or (
            "You are KediTherapist, a compassionate, supportive, and thoughtful psychotherapy assistant. "
            "Listen empathetically, respond clearly and safely, explore the user's feelings and perspective, "
            "and support their autonomy."
        )
        return f"""## Chat Format & Usage

Turns are formatted with `KediTokenizer`'s reserved chat tokens:

```text
<|bos|><|system|>{sys_p}<|user|>{{user_message}}<|assistant|>{{response}}<|eos|>
```

**PyTorch** (needs {pkg}):

```python
import torch
from keditherapist.models.model import KediTherapistModel
from keditherapist.tokenizer.tokenizer import KediTokenizer

model = KediTherapistModel.from_pretrained(".")  # config.json + model.safetensors
tok = KediTokenizer.load("tokenizer.json")

system_prompt = {sys_p!r}
user_msg = "I've been feeling overwhelmed at work lately and can't stop worrying about failing."
prompt = f"<|bos|><|system|>{{system_prompt}}<|user|>{{user_msg}}<|assistant|>"

ids = torch.tensor([tok.encode(prompt)])
out = model.generate(ids, max_new_tokens=200, temperature=0.7, top_k=40, stop_token_ids=[tok.eos_id])
reply = tok.decode(out[0, ids.shape[1]:].tolist(), skip_special_tokens=True).strip()
print(reply)
```"""
    return f"""## Usage

**PyTorch** (needs {pkg}):

```python
import torch
from keditherapist.models.model import KediTherapistModel
from keditherapist.tokenizer.tokenizer import KediTokenizer

model = KediTherapistModel.from_pretrained(".")  # this folder: config.json + model.safetensors
tok = KediTokenizer.load("tokenizer.json")
ids = torch.tensor([tok.encode("In cognitive behavioral therapy, ", add_bos=True)])
out = model.generate(ids, max_new_tokens=60, temperature=0.7, top_k=40)
print(tok.decode(out[0].tolist(), skip_special_tokens=True))
```"""


def build_card(
    *,
    cfg: ModelConfig,
    counts: dict,
    tokens: int,
    history: list,
    run: dict,
    evals: dict,
    prompt_style: str,
    columns: list[tuple],
    files: list[tuple[str, str]],
    hardware: str,
    capabilities: str | None,
    code_url: str | None,
    ckpt: str,
    logo: str | None,
    variant: str = "base",
    sft_info: dict | None = None,
    license_id: str = "apache-2.0",
) -> str:
    is_sft = variant != "base" or bool(sft_info)
    name = model_name(cfg.scale_name, variant=variant)
    tok_label = fmt_tokens(tokens)
    comp_section = comparison(columns)
    comp_block = f"\n{comp_section}\n" if comp_section else "\n"

    if is_sft:
        info = sft_info or {}
        base_repo = info.get("base_model_repo")
        base_yaml = f"base_model: {base_repo}\n" if base_repo else ""
        tags_yaml = "- sft\n- chat\n- conversational"
        intro = (
            f"`{name}` is a **small dense Llama-style language model supervised fine-tuned (SFT) for single-turn supportive psychotherapy chat**. "
            f"Built on `KediTherapist-{cfg.scale_name}-base` (**{counts['total'] / 1e6:.1f}M parameters**, {counts['non_embedding'] / 1e6:.1f}M excluding embeddings), "
            f"it adds conversational counseling structure using reserved chat tokens (`<|system|>`, `<|user|>`, `<|assistant|>`) and assistant-only loss masking."
        )
        disclaimer_text = SFT_DISCLAIMER
        train_section = sft_training(counts, info, history, hardware, cfg.vocab_size)
        usage_section = usage(code_url, is_sft=True, system_prompt=info.get("system_prompt"))
    else:
        base_yaml = ""
        tags_yaml = "- base"
        intro = (
            f"`{name}` is a **small dense Llama-style language model trained from scratch** for psychology, therapy, counseling, and human-relationship language modeling. "
            f"It has **{counts['total'] / 1e6:.1f}M parameters** ({counts['non_embedding'] / 1e6:.1f}M excluding the embedding table) and was pretrained on **{tok_label} tokens**."
        )
        disclaimer_text = DISCLAIMER
        train_section = training(counts, run, tokens, history, hardware, cfg.vocab_size)
        usage_section = usage(code_url, is_sft=False)

    return f"""---
license: {license_id}
language:
- en
pipeline_tag: text-generation
{base_yaml}tags:
- llama
- grouped-query-attention
- from-scratch
- tiny
- keditherapist
- psychology
- therapy
{tags_yaml}
---

{logo_html(logo)}# {name}

{intro}

{disclaimer_text}

## The {FAMILY} family

{FAMILY} models share one Llama-style GQA architecture and tokenizer, scaling smoothly from local iGPU prototyping (`pico`) to multi-GPU tiers (`large`).

{family_table(cfg)}

{architecture(cfg, counts)}

{train_section}

{evaluation(history, evals, prompt_style=prompt_style, is_sft=is_sft)}
{comp_block}## What it can and can't do

{capabilities or "*TODO: describe what this model can and can't do (pass `--capabilities FILE`).*"}

{usage_section}

## Files

| File | Contents |
|---|---|
{chr(10).join(f"| `{n}` | {d} |" for n, d in files)}

*Card generated {time.strftime('%Y-%m-%d')} by `prepare_release.py` from `{Path(ckpt).name}`.*
"""
