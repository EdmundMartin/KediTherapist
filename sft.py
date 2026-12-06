"""
Supervised Fine-Tuning (SFT) & Multi-Turn Chat CLI for KediTherapist.

Supports:
- Single-turn `Psychotherapy-LLM/PsyCoPref` (`--dataset psycopref`, default)
- Multi-turn CBT / ACT / Common-Factors / Safety JSONL (`--dataset jsonl --train-jsonl ...`)
- Mixed multi-turn JSONL + curated concise PsyCoPref (`--dataset mixed --train-jsonl ...`)
- Assistant-only per-turn cross-entropy loss masking (`loss_mask=1` on assistant turns + `<|eos|>`)
- Length-bucketed micro-batching (`LengthBucketBatchSampler`) to minimize padding overhead
- Optional YaRN context extension (`--yarn-seq-len`) and optional `<|think|>` reasoning traces (`--include-think`)
- Stateful multi-turn interactive chat (`--mode chat`) with automatic context-window history trimming

Examples:
    # Single-turn PsyCoPref SFT (existing workflow):
    .venv\\Scripts\\python -u sft.py --mode train --base-ckpt checkpoints/nano_therapy_cooldown/llama_gqa_nano_therapy_cooldown.pt

    # Multi-turn CBT/ACT/Safety SFT on Tier 2/3 JSONL (e.g. micro/mini 2048 or small 4096):
    .venv\\Scripts\\python -u sft.py --mode train --dataset jsonl --train-jsonl data/sft_multiturn/train.jsonl --val-jsonl data/sft_multiturn/val.jsonl --base-ckpt checkpoints/micro_therapy/llama_gqa_micro_therapy.pt --length-bucket --epochs 2 --lr 1.5e-4

    # Stateful multi-turn interactive chat (or single prompt):
    .venv\\Scripts\\python sft.py --mode chat --ckpt checkpoints/nano_sft_psycopref/llama_gqa_nano_sft_best.pt
"""

from __future__ import annotations

import os
os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import argparse
import json
import math
import random
import signal
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import torch
from torch.utils.data import DataLoader

from keditherapist.config import ModelConfig
from keditherapist.data.clinical_blueprints import DEFAULT_MULTITURN_SYSTEM_PROMPT
from keditherapist.data.sft_dataset import (
    DEFAULT_SYSTEM_PROMPT,
    AnySFTExample,
    LengthBucketBatchSampler,
    SFTDataset,
    format_chat_history_prompt,
    format_chat_prompt,
    load_multiturn_jsonl,
    load_psycopref_split,
    make_sft_collate_fn,
    stratified_train_val_split,
    strip_think_block,
)
from keditherapist.models.model import KediTherapistModel
from keditherapist.tokenizer.tokenizer import KediTokenizer
from keditherapist.training.trainer import get_compute_device


def _build_optimizer(model: KediTherapistModel, lr: float, weight_decay: float, device: torch.device):
    decay_params, no_decay_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or "norm" in name or "bias" in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    if device.type == "cuda":
        try:
            return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8, fused=True)
        except (RuntimeError, TypeError):
            pass
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8)


def _cosine_lr(step: int, total_steps: int, warmup_steps: int, max_lr: float, min_lr_ratio: float) -> float:
    min_lr = max_lr * min_lr_ratio
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, progress))
    return min_lr + 0.5 * (1.0 + math.cos(math.pi * progress)) * (max_lr - min_lr)


@torch.no_grad()
def evaluate_sft_loss(
    model: KediTherapistModel,
    val_loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype,
    use_amp: bool,
    max_batches: Optional[int] = None,
) -> float:
    model.eval()
    total_weighted_loss = 0.0
    total_tokens = 0.0
    for idx, (input_ids, loss_mask) in enumerate(val_loader):
        if max_batches is not None and idx >= max_batches:
            break
        input_ids = input_ids.to(device)
        loss_mask = loss_mask.to(device)
        n_tok = float(loss_mask[..., 1:].sum().item())
        if n_tok <= 0:
            continue
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out = model(input_ids, labels=input_ids, loss_mask=loss_mask)
            loss_val = float(out["loss"].item())
        total_weighted_loss += loss_val * n_tok
        total_tokens += n_tok
    model.train()
    return total_weighted_loss / max(1.0, total_tokens)


def _save_sft_ckpt(
    path: Path,
    model: KediTherapistModel,
    optimizer: Optional[torch.optim.Optimizer],
    step: int,
    epoch: float,
    system_prompt: str,
    history: List[Dict[str, Any]],
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    payload: Dict[str, Any] = {
        "step": step,
        "epoch": epoch,
        "model_config": model.config.to_dict(),
        "model_state_dict": model.state_dict(),
        "system_prompt": system_prompt,
        "history": history,
        "sft": True,
        **(extra or {}),
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


@torch.no_grad()
def generate_reply(
    model: KediTherapistModel,
    tokenizer: KediTokenizer,
    system_prompt: str,
    user_message: Optional[str] = None,
    device: Optional[torch.device] = None,
    max_new_tokens: int = 200,
    temperature: float = 0.7,
    top_k: int = 40,
    history: Optional[Sequence[Dict[str, str]]] = None,
    show_think: bool = False,
) -> str:
    """
    Generate one assistant reply for either a single `user_message` or a multi-turn `history`
    (list of `{"role": "user"|"assistant", "content": ...}` ending with a `"user"` message).
    Automatically trims oldest prior turn pairs if history exceeds `max_seq_len - max_new_tokens`.
    """
    dev = device or next(model.parameters()).device
    max_prompt = max(16, model.config.max_seq_len - max_new_tokens)

    if history is not None:
        prompt_ids = format_chat_history_prompt(
            system_prompt=system_prompt,
            history=history,
            tokenizer=tokenizer,
            max_prompt_tokens=max_prompt,
        )
    else:
        if user_message is None:
            raise ValueError("Provide either `user_message` or `history`.")
        prompt = format_chat_prompt(system_prompt, user_message)
        prompt_ids = tokenizer.encode(prompt)
        if len(prompt_ids) > max_prompt:
            prompt_ids = prompt_ids[-max_prompt:]

    ids_t = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
    out_ids = model.generate(
        ids_t,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        stop_token_ids=[tokenizer.eos_id],
    )
    gen_only = out_ids[0, len(prompt_ids) :].tolist()
    if show_think:
        # Keep <|think|> / <|/think|> visible while removing pad/eos
        filtered = [tid for tid in gen_only if tid not in (tokenizer.eos_id, tokenizer.pad_id)]
        return tokenizer.decode(filtered, skip_special_tokens=False).strip()

    raw_with_special = tokenizer.decode(gen_only, skip_special_tokens=False)
    cleaned = strip_think_block(raw_with_special)
    # Re-encode/decode skip_special_tokens or strip any trailing special markers cleanly
    cleaned_ids = tokenizer.encode(cleaned)
    return tokenizer.decode(cleaned_ids, skip_special_tokens=True).strip()


def _load_sft_datasets(
    args: argparse.Namespace,
    tokenizer: KediTokenizer,
    max_seq_len: int,
    system_prompt: str,
) -> tuple[List[AnySFTExample], List[AnySFTExample], Dict[str, Any], Dict[str, Any]]:
    """Load train/val SFT examples for `psycopref`, `jsonl`, or `mixed` mode."""
    if args.dataset == "psycopref":
        train_ex, train_meta = load_psycopref_split(
            "train",
            tokenizer,
            system_prompt=system_prompt,
            max_seq_len=max_seq_len,
            strict_top1=args.strict_top1,
        )
        val_ex, val_meta = load_psycopref_split(
            "test",
            tokenizer,
            system_prompt=system_prompt,
            max_seq_len=max_seq_len,
            strict_top1=args.strict_top1,
        )
        return list(train_ex), list(val_ex), train_meta, val_meta

    if not args.train_jsonl:
        raise SystemExit(f"Error: --train-jsonl is required when --dataset={args.dataset}.")

    mt_all, mt_meta = load_multiturn_jsonl(
        jsonl_path=args.train_jsonl,
        tokenizer=tokenizer,
        max_seq_len=max_seq_len,
        default_system_prompt=system_prompt,
        override_system_prompt=args.system_prompt,
        include_think=args.include_think,
        min_rubric_score=args.min_rubric_score,
        allowed_tiers=args.tiers,
    )

    if args.val_jsonl:
        val_mt, val_meta = load_multiturn_jsonl(
            jsonl_path=args.val_jsonl,
            tokenizer=tokenizer,
            max_seq_len=max_seq_len,
            default_system_prompt=system_prompt,
            override_system_prompt=args.system_prompt,
            include_think=args.include_think,
            min_rubric_score=args.min_rubric_score,
            allowed_tiers=args.tiers,
        )
        train_mt: List[AnySFTExample] = list(mt_all)
        val_ex_list: List[AnySFTExample] = list(val_mt)
        train_meta = mt_meta
    else:
        train_mt, val_ex_list = stratified_train_val_split(mt_all, val_fraction=args.val_fraction, seed=args.seed)
        train_meta = {**mt_meta, "split_train": len(train_mt), "split_val": len(val_ex_list)}
        val_meta = {
            "source": f"{args.train_jsonl} (stratified {args.val_fraction:.0%} val)",
            "kept_total": len(val_ex_list),
            "assistant_tokens": sum(ex.assistant_tokens for ex in val_ex_list),
        }

    if args.dataset == "jsonl":
        return train_mt, val_ex_list, train_meta, val_meta

    # Mixed mode: blend multi-turn CBT/ACT/Safety data with curated concise PsyCoPref anchors
    psy_max_len = min(max_seq_len, args.psycopref_max_tokens)
    psy_train, psy_meta = load_psycopref_split(
        "train",
        tokenizer,
        system_prompt=system_prompt,
        max_seq_len=psy_max_len,
        strict_top1=args.strict_top1,
    )
    target_psy = int(round(len(train_mt) * args.psycopref_ratio / max(1e-6, 1.0 - args.psycopref_ratio)))
    rng = random.Random(args.seed)
    psy_pool = list(psy_train)
    rng.shuffle(psy_pool)
    psy_selected = psy_pool[: min(target_psy, len(psy_pool))]

    combined_train: List[AnySFTExample] = list(train_mt) + list(psy_selected)
    train_meta["psycopref_mixed_count"] = len(psy_selected)
    train_meta["psycopref_max_tokens"] = psy_max_len
    train_meta["combined_train_total"] = len(combined_train)
    train_meta["psycopref_source_meta"] = psy_meta
    return combined_train, val_ex_list, train_meta, val_meta


def run_sft_train(args: argparse.Namespace) -> None:
    device = torch.device("cpu") if args.device == "cpu" else get_compute_device()
    print("=" * 72)
    print(f"KediTherapist SFT ({args.dataset}) | Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)} | BF16: {torch.cuda.is_bf16_supported()}")
    print("=" * 72, flush=True)

    ckpt = torch.load(args.base_ckpt, map_location="cpu", weights_only=False)
    m_cfg = ModelConfig(**ckpt["model_config"])
    model = KediTherapistModel(m_cfg)
    model.load_state_dict(ckpt["model_state_dict"])

    if args.yarn_seq_len is not None and args.yarn_seq_len > m_cfg.max_seq_len:
        print(f"[SFT] Extending context via YaRN: {m_cfg.max_seq_len} -> {args.yarn_seq_len}", flush=True)
        model.extend_context_yarn(new_max_seq_len=args.yarn_seq_len)
        m_cfg = model.config

    model.to(device)

    tok_path = os.path.join(args.data_dir, "tokenizer.json")
    tokenizer = KediTokenizer.load(tok_path)

    max_seq_len = min(args.max_seq_len or m_cfg.max_seq_len, m_cfg.max_seq_len)
    default_sys = DEFAULT_SYSTEM_PROMPT if args.dataset == "psycopref" else DEFAULT_MULTITURN_SYSTEM_PROMPT
    system_prompt = args.system_prompt or default_sys

    print(
        f"[SFT] Base checkpoint : {args.base_ckpt} "
        f"(scale={m_cfg.scale_name}, max_seq_len={max_seq_len}, include_think={args.include_think})"
    )
    print(f"[SFT] System prompt   : {system_prompt}", flush=True)

    train_examples, val_examples, train_meta, val_meta = _load_sft_datasets(
        args, tokenizer, max_seq_len=max_seq_len, system_prompt=system_prompt
    )
    if not train_examples:
        raise SystemExit("Error: zero training examples fit within max_seq_len.")

    train_asst_toks = sum(ex.assistant_tokens for ex in train_examples)
    val_asst_toks = sum(ex.assistant_tokens for ex in val_examples)
    print(
        f"[SFT Data] train: {len(train_examples):,} examples | {train_asst_toks:,} asst tok "
        f"| p50={train_meta.get('p50_len', 0)} p90={train_meta.get('p90_len', 0)} max={train_meta.get('max_len', 0)}"
    )
    if train_meta.get("modality_counts"):
        print(f"[SFT Data] modalities: {train_meta['modality_counts']} | tiers: {train_meta.get('tier_counts', {})}")
    print(f"[SFT Data] val  : {len(val_examples):,} examples | {val_asst_toks:,} asst tok", flush=True)

    collate = make_sft_collate_fn(pad_token_id=tokenizer.pad_id, max_seq_len=max_seq_len)
    train_ds = SFTDataset(train_examples)
    val_ds = SFTDataset(val_examples)

    val_loader = (
        DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate)
        if len(val_ds) > 0
        else None
    )

    eff_batch = args.batch_size * args.grad_accum
    steps_per_epoch = math.ceil(len(train_ds) / eff_batch)
    total_steps = args.max_steps if args.max_steps is not None else steps_per_epoch * args.epochs
    warmup_steps = max(10, int(total_steps * args.warmup_ratio))

    default_out = (
        f"checkpoints/{m_cfg.scale_name}_sft_psycopref"
        if args.dataset == "psycopref"
        else f"checkpoints/{m_cfg.scale_name}_sft_{args.dataset}"
    )
    out_dir = Path(args.out_dir or default_out)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_name = args.run_name or f"llama_gqa_{m_cfg.scale_name}_sft"

    use_amp = device.type == "cuda" and args.dtype in ("bfloat16", "float16")
    if args.dtype == "bfloat16" and device.type == "cuda" and torch.cuda.is_bf16_supported():
        amp_dtype = torch.bfloat16
        scaler = None
    elif use_amp:
        amp_dtype = torch.float16
        scaler = torch.amp.GradScaler("cuda")
    else:
        use_amp = False
        amp_dtype = torch.float32
        scaler = None

    optimizer = _build_optimizer(model, lr=args.lr, weight_decay=args.weight_decay, device=device)
    use_bucket = args.length_bucket or (args.dataset in ("jsonl", "mixed") and not args.no_length_bucket)

    print(
        f"[SFT Train] {args.epochs} epochs = {total_steps:,} steps (batch {args.batch_size}x{args.grad_accum}={eff_batch}, "
        f"bucketed={use_bucket}, warmup {warmup_steps:,}, lr {args.lr:.2e} -> {args.lr * args.min_lr_ratio:.2e}, wd {args.weight_decay})",
        flush=True,
    )

    torch.manual_seed(args.seed)
    history: List[Dict[str, Any]] = []

    best_val = float("inf")
    if val_loader is not None:
        init_val = evaluate_sft_loss(model, val_loader, device, amp_dtype, use_amp, max_batches=args.eval_batches)
        best_val = init_val
        history.append({"step": 0, "epoch": 0.0, "val_loss": init_val, "val_ppl": math.exp(min(20.0, init_val))})
        print(
            f"[{run_name}] Step 0/{total_steps} | Val Asst Loss: {init_val:.4f} (PPL: {math.exp(min(20.0, init_val)):.2f})",
            flush=True,
        )

    stop_requested = False

    def _on_sigint(signum, frame):
        nonlocal stop_requested
        if stop_requested:
            raise KeyboardInterrupt
        stop_requested = True
        print("\n[SFT] SIGINT: finishing current step then saving cleanly...", flush=True)

    prev_sig = signal.signal(signal.SIGINT, _on_sigint)

    model.train()
    step = 0
    running_loss = 0.0
    tokens_seen = 0
    asst_tokens_seen = 0
    t0 = time.time()

    train_lengths = [ex.total_len for ex in train_examples]

    try:
        for epoch_idx in range(args.epochs):
            if step >= total_steps:
                break
            if use_bucket:
                sampler = LengthBucketBatchSampler(
                    lengths=train_lengths,
                    batch_size=args.batch_size,
                    seed=args.seed,
                )
                sampler.set_epoch(epoch_idx)
                train_loader = DataLoader(train_ds, batch_sampler=sampler, collate_fn=collate)
            else:
                g = torch.Generator()
                g.manual_seed(args.seed + epoch_idx)
                train_loader = DataLoader(
                    train_ds,
                    batch_size=args.batch_size,
                    shuffle=True,
                    generator=g,
                    collate_fn=collate,
                    drop_last=False,
                )
            batch_iter = iter(train_loader)
            done_epoch = False

            while not done_epoch and step < total_steps:
                lr = _cosine_lr(step, total_steps, warmup_steps, args.lr, args.min_lr_ratio)
                for pg in optimizer.param_groups:
                    pg["lr"] = lr

                optimizer.zero_grad(set_to_none=True)
                micro_batches: List[tuple] = []
                for _ in range(args.grad_accum):
                    try:
                        micro_batches.append(next(batch_iter))
                    except StopIteration:
                        done_epoch = True
                        break
                if not micro_batches:
                    break

                # Weight each micro-batch by its share of assistant tokens in this optimizer step
                step_asst_tokens = sum(float(m[..., 1:].sum().item()) for _, m in micro_batches)
                step_loss = 0.0
                for input_ids, loss_mask in micro_batches:
                    input_ids = input_ids.to(device)
                    loss_mask = loss_mask.to(device)
                    mb_asst = float(loss_mask[..., 1:].sum().item())
                    if mb_asst <= 0:
                        continue
                    weight = mb_asst / max(1.0, step_asst_tokens)
                    tokens_seen += input_ids.numel()
                    asst_tokens_seen += int(mb_asst)

                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                        out = model(input_ids, labels=input_ids, loss_mask=loss_mask)
                        loss = out["loss"] * weight

                    if scaler is not None:
                        scaler.scale(loss).backward()
                    else:
                        loss.backward()
                    step_loss += float(loss.item())

                if scaler is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                    optimizer.step()

                step += 1
                running_loss += step_loss
                frac_epoch = step / max(1, steps_per_epoch)

                if step % args.log_every == 0 or step == total_steps:
                    denom = args.log_every if step % args.log_every == 0 else (step % args.log_every)
                    avg_loss = running_loss / max(1, denom)
                    running_loss = 0.0
                    elapsed = max(1e-3, time.time() - t0)
                    print(
                        f"[{run_name}] Step {step}/{total_steps} (ep {frac_epoch:.2f}) | "
                        f"Train Asst Loss: {avg_loss:.4f} | LR: {lr:.2e} | Tok/s: {tokens_seen / elapsed:,.0f}",
                        flush=True,
                    )

                is_eval_step = (step % args.eval_every == 0) or done_epoch or (step == total_steps)
                if is_eval_step and val_loader is not None:
                    val_cap = None if (done_epoch or step == total_steps) else args.eval_batches
                    val_loss = evaluate_sft_loss(model, val_loader, device, amp_dtype, use_amp, max_batches=val_cap)
                    val_ppl = math.exp(min(20.0, val_loss))
                    elapsed = max(1e-3, time.time() - t0)
                    rec = {
                        "step": step,
                        "epoch": round(frac_epoch, 3),
                        "val_loss": val_loss,
                        "val_ppl": val_ppl,
                        "tokens_seen": tokens_seen,
                        "asst_tokens_seen": asst_tokens_seen,
                        "elapsed_sec": elapsed,
                        "full_val": val_cap is None,
                    }
                    history.append(rec)
                    marker = ""
                    if val_loss < best_val:
                        best_val = val_loss
                        _save_sft_ckpt(
                            out_dir / f"{run_name}_best.pt",
                            model,
                            None,
                            step,
                            frac_epoch,
                            system_prompt,
                            history,
                            extra={
                                "base_ckpt": args.base_ckpt,
                                "best_val_loss": best_val,
                                "dataset": args.dataset,
                                "include_think": args.include_think,
                            },
                        )
                        marker = " [NEW BEST]"
                    print(
                        f"  --> [SFT Eval @ Step {step} | ep {frac_epoch:.2f}] "
                        f"Val Asst Loss: {val_loss:.4f} (PPL: {val_ppl:.2f}){marker}",
                        flush=True,
                    )
                    _save_sft_ckpt(
                        out_dir / f"{run_name}_latest.pt",
                        model,
                        optimizer,
                        step,
                        frac_epoch,
                        system_prompt,
                        history,
                        extra={"base_ckpt": args.base_ckpt, "dataset": args.dataset},
                    )
                    (out_dir / f"{run_name}_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

                if stop_requested:
                    _save_sft_ckpt(
                        out_dir / f"{run_name}_latest.pt",
                        model,
                        optimizer,
                        step,
                        frac_epoch,
                        system_prompt,
                        history,
                        extra={"base_ckpt": args.base_ckpt, "dataset": args.dataset},
                    )
                    raise SystemExit(130)
    finally:
        signal.signal(signal.SIGINT, prev_sig)

    final_path = out_dir / f"{run_name}.pt"
    _save_sft_ckpt(
        final_path,
        model,
        None,
        step,
        step / max(1, steps_per_epoch),
        system_prompt,
        history,
        extra={
            "base_ckpt": args.base_ckpt,
            "best_val_loss": best_val if best_val < float("inf") else None,
            "dataset": args.dataset,
            "include_think": args.include_think,
        },
    )
    (out_dir / f"{run_name}_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"\n[SFT Done] Final: {final_path} | Best ({best_val:.4f}): {out_dir / f'{run_name}_best.pt'}", flush=True)

    # Sample therapy responses from the best checkpoint
    best_path = out_dir / f"{run_name}_best.pt"
    if best_path.exists():
        best_ck = torch.load(best_path, map_location="cpu", weights_only=False)
        model.load_state_dict(best_ck["model_state_dict"])
        model.to(device).eval()

    demo_prompts = [
        "I've been feeling overwhelmed at work for months and I can't stop worrying about failing.",
        "I feel disconnected from my partner lately and don't know how to bring it up without starting an argument.",
        "Whenever I try to set boundaries with my family, I feel intense guilt afterwards.",
    ]
    print("\n" + "=" * 72)
    print("Sample SFT Therapy Responses (Best Checkpoint)")
    print("=" * 72)
    torch.manual_seed(42)
    for p in demo_prompts:
        reply = generate_reply(model, tokenizer, system_prompt, user_message=p, device=device, max_new_tokens=160)
        print(f"\nUSER: {p}\nASSISTANT: {reply}")
    print("=" * 72, flush=True)


def run_chat(args: argparse.Namespace) -> None:
    device = torch.device("cpu") if args.device == "cpu" else get_compute_device()
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = KediTherapistModel(ModelConfig(**ck["model_config"]))
    model.load_state_dict(ck["model_state_dict"])
    model.to(device).eval()
    tokenizer = KediTokenizer.load(os.path.join(args.data_dir, "tokenizer.json"))
    sys_prompt = args.system_prompt or ck.get("system_prompt") or DEFAULT_SYSTEM_PROMPT

    if args.prompt:
        reply = generate_reply(
            model,
            tokenizer,
            sys_prompt,
            user_message=args.prompt,
            device=device,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            show_think=args.show_think,
        )
        print(reply)
        return

    print(
        f"KediTherapist Multi-Turn Chat (device={device}, max_seq_len={model.config.max_seq_len}, "
        "commands: '/reset', '/history', 'exit')"
    )
    print(f"System: {sys_prompt}\n")
    chat_history: List[Dict[str, str]] = []

    while True:
        try:
            user_msg = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user_msg or user_msg.lower() in ("exit", "quit"):
            break
        if user_msg.lower() == "/reset":
            chat_history.clear()
            print("[Conversation history cleared]\n")
            continue
        if user_msg.lower() == "/history":
            print(f"[History: {len(chat_history) // 2} completed exchanges]\n")
            continue

        chat_history.append({"role": "user", "content": user_msg})
        reply = generate_reply(
            model,
            tokenizer,
            sys_prompt,
            history=chat_history,
            device=device,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            show_think=args.show_think,
        )
        chat_history.append({"role": "assistant", "content": strip_think_block(reply)})
        print(f"\nKediTherapist: {reply}\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["train", "chat"], default="train")
    ap.add_argument("--dataset", choices=["psycopref", "jsonl", "mixed"], default="psycopref")
    ap.add_argument("--train-jsonl", type=str, default=None, help="Multi-turn JSONL file for --dataset jsonl|mixed")
    ap.add_argument("--val-jsonl", type=str, default=None, help="Optional held-out multi-turn val JSONL")
    ap.add_argument("--val-fraction", type=float, default=0.1, help="Stratified val fraction when --val-jsonl is omitted")
    ap.add_argument("--psycopref-ratio", type=float, default=0.15, help="Share of concise PsyCoPref anchors in mixed mode")
    ap.add_argument("--psycopref-max-tokens", type=int, default=512, help="Max total tokens for PsyCoPref anchors in mixed mode")
    ap.add_argument("--min-rubric-score", type=float, default=None, help="Optional minimum judge avg score filter for JSONL")
    ap.add_argument("--tiers", type=int, nargs="*", default=None, help="Optional ctx_tier filter when loading JSONL")
    ap.add_argument("--include-think", action="store_true", help="Train on <|think|>...</|/think|> traces when present in JSONL")
    ap.add_argument("--show-think", action="store_true", help="Display <|think|> traces during --mode chat")
    ap.add_argument("--length-bucket", action="store_true", help="Use length-bucketed micro-batching (auto-on for jsonl/mixed)")
    ap.add_argument("--no-length-bucket", action="store_true", help="Disable length-bucketed micro-batching")
    ap.add_argument("--yarn-seq-len", type=int, default=None, help="Optional YaRN context extension length before SFT")
    ap.add_argument("--base-ckpt", type=str, default="checkpoints/nano_therapy_cooldown/llama_gqa_nano_therapy_cooldown.pt")
    ap.add_argument("--ckpt", type=str, default="checkpoints/nano_sft_psycopref/llama_gqa_nano_sft_best.pt")
    ap.add_argument("--data-dir", type=str, default="data/therapy_mix")
    ap.add_argument("--out-dir", type=str, default=None)
    ap.add_argument("--run-name", type=str, default=None)
    ap.add_argument("--system-prompt", type=str, default=None)
    ap.add_argument(
        "--strict-top1",
        action="store_true",
        help="Drop an ID if its #1 rated example exceeds max_seq_len instead of falling back to a shorter candidate.",
    )
    ap.add_argument("--max-seq-len", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--min-lr-ratio", type=float, default=0.05)
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--eval-batches", type=int, default=64)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--dtype", choices=["bfloat16", "float16", "float32"], default="bfloat16")
    ap.add_argument("--device", choices=["auto", "cpu"], default="auto")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--prompt", type=str, default=None)
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-k", type=int, default=40)
    args = ap.parse_args()

    if args.mode == "train":
        run_sft_train(args)
    else:
        run_chat(args)


if __name__ == "__main__":
    main()
