"""
KediTherapist CLI Entry Point:
- Replicates ChonkyKedi's dense Llama-style GQA architecture across scales (`pico` -> `large`)
- Trains locally on AMD ROCm (gfx1150) using bf16 autocast and WSD learning rate schedule
- Tracks combined and per-source (`fineweb_therapy`, `ebook_clean`) validation loss
- Supports YaRN context extension and KV-cached generation
"""

import os
# Enable high-performance ROCm experimental attention kernel on AMD GPUs
os.environ.setdefault("TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL", "1")

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict

import torch

from keditherapist.benchmarks.evaluator import (
    BENCHMARK_NAMES,
    DEFAULT_BENCHMARKS,
    BenchmarkEvaluator,
    BenchmarkSuite,
)
from keditherapist.config import ModelConfig, SCALE_PRESETS, TrainConfig, build_model_config
from keditherapist.data.dataset import PackedTokenDataset
from keditherapist.models.model import KediTherapistModel
from keditherapist.tokenizer.tokenizer import KediTokenizer
from keditherapist.training.trainer import KediTrainer, get_compute_device


def check_gpu_environment() -> None:
    print("=" * 72)
    print("KediTherapist Hardware & ROCm Environment Check")
    print("=" * 72)
    print(f"PyTorch Version       : {torch.__version__}")
    print(f"ROCm / HIP Version    : {getattr(torch.version, 'hip', None)}")
    print(f"GPU Available (ROCm)  : {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"Device Count          : {torch.cuda.device_count()}")
        print(f"Device Name           : {torch.cuda.get_device_name(0)}")
        props = torch.cuda.get_device_properties(0)
        print(f"Device Arch (gcnArch) : {getattr(props, 'gcnArchName', 'N/A')}")
        print(f"Total VRAM / Memory   : {props.total_memory / (1024**3):.2f} GB")
        print(f"BF16 Supported        : {torch.cuda.is_bf16_supported()}")
    print("=" * 72, flush=True)


def print_scaling_table(vocab_size: int = 32768) -> None:
    print("\n" + "=" * 110)
    print(
        f"{'Scale Tier':<10} | {'d_model':<8} | {'Layers':<6} | {'Q/KV Heads':<10} | "
        f"{'d_ff':<6} | {'Seq Len':<8} | {'RoPE Base':<9} | {'Total Params':<14} | {'Non-Emb Params':<14}"
    )
    print("-" * 110)
    for scale_name in SCALE_PRESETS:
        cfg = build_model_config(scale_name=scale_name, vocab_size=vocab_size)
        with torch.device("meta"):
            m = KediTherapistModel(cfg)
            total = m.count_parameters(include_embeddings=True)
            non_emb = m.count_parameters(include_embeddings=False)
        print(
            f"{scale_name:<10} | {cfg.d_model:<8} | {cfg.n_layers:<6} | "
            f"{cfg.n_heads}/{cfg.n_kv_heads:<8} | {cfg.d_ff:<6} | "
            f"{cfg.max_seq_len:<8} | {int(cfg.rope_theta):<9,} | "
            f"{total/1e6:>11.2f}M  | {non_emb/1e6:>11.2f}M"
        )
    print("=" * 110 + "\n", flush=True)


def _load_val_sources(data_dir: str, seq_len: int) -> Dict[str, PackedTokenDataset]:
    sources: Dict[str, PackedTokenDataset] = {}
    for fname in sorted(os.listdir(data_dir)):
        if fname.startswith("val_") and fname.endswith(".bin"):
            src_name = fname[len("val_") : -len(".bin")]
            ds = PackedTokenDataset.from_bin(os.path.join(data_dir, fname), seq_len=seq_len)
            if len(ds) > 0:
                sources[src_name] = ds
    return sources


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg == "cpu":
        return torch.device("cpu")
    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("--device cuda requested, but no ROCm/CUDA GPU is available.")
        return torch.device("cuda", 0)
    return get_compute_device()


def main() -> None:
    parser = argparse.ArgumentParser(description="KediTherapist Llama-GQA LLM Training & Evaluation")
    parser.add_argument(
        "--mode",
        type=str,
        default="train",
        choices=["check-gpu", "scaling-table", "train", "val-loss", "bench", "generate"],
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Compute device. Use `--device cpu` to run bench/val-loss/generate without touching an active GPU training run.",
    )
    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=None,
        help="Optional torch.set_num_threads() cap when running on CPU (e.g. --cpu-threads 2 to avoid sharing APU TDP with GPU training).",
    )
    parser.add_argument("--scale", type=str, default="pico", choices=list(SCALE_PRESETS.keys()))
    parser.add_argument("--vocab-size", type=int, default=32768)
    parser.add_argument(
        "--seq-len",
        type=int,
        default=None,
        help="Sequence length (default: native max_seq_len for --scale, e.g. 1024 for pico/nano, 2048 micro/mini, 4096 small/base, 8192 medium/large).",
    )
    parser.add_argument(
        "--rope-theta",
        type=float,
        default=None,
        help="Optional RoPE base override (default: native rope_theta for --scale).",
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        help="Training steps. Default: exact 1 full pass over train.bin (1x fineWebTherapy + Nx eBookClean).",
    )
    parser.add_argument(
        "--train-tokens",
        type=float,
        default=None,
        help="Optional token budget override: sets --steps = ceil(tokens / (batch * grad_accum * seq_len)).",
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2.5e-3)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1, help="Final decayed LR as a fraction of --lr (default: 0.1).")
    parser.add_argument(
        "--cooldown-steps",
        type=int,
        default=None,
        help=(
            "Branch an immediate WSD cosine cooldown for N steps from a --resume plateau checkpoint "
            "(defaults to a separate checkpoints/<scale>_therapy_cooldown dir so plateau checkpoints stay untouched)."
        ),
    )
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--eval-batches", type=int, default=32)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--log-every", type=int, default=None)
    parser.add_argument("--data-dir", type=str, default="data/therapy_mix")
    parser.add_argument("--logit-softcap", type=float, default=30.0)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--decay-ratio", type=float, default=0.15)
    parser.add_argument("--lr-schedule", type=str, default="wsd", choices=["wsd", "cosine"])
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--resume", type=str, default=None, help="Checkpoint path to resume or evaluate.")
    parser.add_argument("--out-dir", type=str, default=None, help="Checkpoint output dir.")
    parser.add_argument("--run-name", type=str, default=None, help="Checkpoint/history file prefix.")
    parser.add_argument(
        "--milestone-every",
        type=int,
        default=None,
        help="Keep <run>_step_N.pt every N steps (default 2 x --save-every; 0 = none).",
    )
    parser.add_argument(
        "--no-pre-decay",
        action="store_true",
        help="Disable saving <run>_pre_decay.pt at the end of the WSD constant-LR phase.",
    )
    parser.add_argument("--compile", action="store_true", help="torch.compile the training forward pass.")
    parser.add_argument(
        "--compile-backend",
        type=str,
        default="inductor",
        choices=["inductor", "cudagraphs", "aot_eager"],
        help="Backend for --compile (default: inductor; cudagraphs works on Windows ROCm without Triton).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--prompt", type=str, default="In cognitive behavioral therapy, ")
    parser.add_argument("--max-new-tokens", type=int, default=120)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        default=DEFAULT_BENCHMARKS,
        choices=BENCHMARK_NAMES,
        help=f"bench mode: benchmarks to run (default: {' '.join(DEFAULT_BENCHMARKS)}).",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="bench mode: optional cap on items per benchmark (default: all cached items).",
    )
    parser.add_argument(
        "--full-blimp",
        action="store_true",
        help="bench mode: download and score all 67,000 BLiMP pairs instead of the 1,000-item stratified sample.",
    )
    parser.add_argument(
        "--bench-cache-dir",
        type=str,
        default="data/benchmarks",
        help="bench mode: local benchmark cache directory.",
    )
    parser.add_argument(
        "--prompt-style",
        type=str,
        default="cloze",
        choices=["cloze", "qa"],
        help="bench mode: 'cloze' (default; fills ___ blanks in-place and continues stems/prose naturally) or 'qa' (Question:/Answer: wrapper).",
    )
    parser.add_argument("--log", type=str, default="evals.jsonl", help="bench mode: append JSONL results here.")
    args = parser.parse_args()

    if args.cpu_threads is not None:
        torch.set_num_threads(args.cpu_threads)

    if args.device == "cpu":
        print("=" * 72)
        print(f"KediTherapist Device: CPU (forced via --device cpu; threads={torch.get_num_threads()}; GPU untouched)")
        print("=" * 72, flush=True)
    else:
        check_gpu_environment()

    if args.mode == "check-gpu":
        return

    if args.mode == "scaling-table":
        print_scaling_table(vocab_size=args.vocab_size)
        return

    if args.mode == "val-loss":
        if not args.resume:
            raise SystemExit("val-loss needs --resume <checkpoint.pt> and --data-dir <dataset dir>")
        device = _resolve_device(args.device)
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        model = KediTherapistModel(ModelConfig(**ckpt["model_config"]))
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(device).eval()
        seq_len = min(args.seq_len, model.config.max_seq_len) if args.seq_len is not None else model.config.max_seq_len
        print(f"{args.resume}: step {ckpt.get('step', 'final')} | seq_len {seq_len} | device {device}")
        for name in sorted(f for f in os.listdir(args.data_dir) if f.startswith("val") and f.endswith(".bin")):
            ds = PackedTokenDataset.from_bin(os.path.join(args.data_dir, name), seq_len=seq_len)
            if len(ds) == 0:
                continue
            total, count = 0.0, 0
            with torch.no_grad():
                for batch in torch.utils.data.DataLoader(ds, batch_size=args.batch_size):
                    batch = batch.to(device)
                    with torch.amp.autocast(
                        device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
                    ):
                        total += float(model(batch, labels=batch)["loss"].item()) * len(batch)
                    count += len(batch)
            avg_loss = total / max(1, count)
            ppl = float(torch.exp(torch.tensor(avg_loss)).item())
            print(f"  {name:28s} loss {avg_loss:.4f}  ppl {ppl:7.2f}  ({len(ds) * seq_len:,} tokens)")
        return

    if args.mode == "bench":
        if not args.resume:
            raise SystemExit("bench needs --resume <checkpoint.pt>")
        device = _resolve_device(args.device)
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        model = KediTherapistModel(ModelConfig(**ckpt["model_config"]))
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(device).eval()

        tok_path = os.path.join(args.data_dir, "tokenizer.json")
        if not os.path.exists(tok_path):
            raise SystemExit(f"Missing tokenizer at {tok_path}. Pass --data-dir pointing to tokenizer.json.")
        tokenizer = KediTokenizer.load(tok_path)

        suite = BenchmarkSuite(cache_dir=args.bench_cache_dir)
        suite.load_benchmarks(
            names=args.benchmarks,
            max_per_benchmark=args.max_samples,
            full_blimp=args.full_blimp,
        )
        max_len = min(args.seq_len, model.config.max_seq_len) if args.seq_len is not None else model.config.max_seq_len
        evaluator = BenchmarkEvaluator(
            suite=suite,
            tokenizer=tokenizer,
            device=device,
            max_seq_len=max_len,
            prompt_style=args.prompt_style,
        )

        print(
            f"\n[Bench] {args.resume} | step={ckpt.get('step', 'final')} | "
            f"style={args.prompt_style} | device={device} | batch={args.batch_size}",
            flush=True,
        )
        t0 = time.time()
        print("-" * 82)
        print(f"{'Benchmark':<18} | {'acc_norm':>8} | {'acc':>8} | {'gold_prob':>9} | {'gold_bpb':>8} | {'n':>6}")
        print("-" * 82, flush=True)
        results: Dict[str, Any] = {}
        acc_norms, gold_probs, gold_bpbs = [], [], []
        for name in args.benchmarks:
            res = evaluator.evaluate_benchmark(
                model,
                name,
                max_samples=args.max_samples,
                batch_size=args.batch_size,
            )
            results[name] = res
            if res["n_samples"] > 0:
                acc_norms.append(res["acc_norm"])
                gold_probs.append(res["gold_prob"])
                gold_bpbs.append(res["gold_bpb"])
            print(
                f"{name:<18} | {res['acc_norm']*100:>7.2f}% | {res['acc']*100:>7.2f}% | "
                f"{res['gold_prob']*100:>8.2f}% | {res['gold_bpb']:>8.3f} | {int(res['n_samples']):>6,}",
                flush=True,
            )
        avg_acc_norm = sum(acc_norms) / max(1, len(acc_norms))
        avg_gold_prob = sum(gold_probs) / max(1, len(gold_probs))
        avg_gold_bpb = sum(gold_bpbs) / max(1, len(gold_bpbs))
        results["summary"] = {
            "avg_acc_norm": avg_acc_norm,
            "avg_gold_prob": avg_gold_prob,
            "avg_gold_bpb": avg_gold_bpb,
            "composite_score": 0.5 * avg_acc_norm + 0.5 * avg_gold_prob,
        }
        print("-" * 82)
        s = results["summary"]
        print(
            f"{'AVERAGE':<18} | {s['avg_acc_norm']*100:>7.2f}% | {'':>8} | "
            f"{s['avg_gold_prob']*100:>8.2f}% | {s['avg_gold_bpb']:>8.3f} | ({time.time() - t0:.1f}s)"
        )
        print("-" * 82, flush=True)
        with open(args.log, "a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        "ckpt": args.resume,
                        "step": ckpt.get("step"),
                        "prompt_style": args.prompt_style,
                        "device": str(device),
                        "time": time.strftime("%Y-%m-%d %H:%M"),
                        **results,
                    }
                )
                + "\n"
            )
        print(f"[Bench] Appended results to {args.log}", flush=True)
        return

    if args.mode == "generate":
        if not args.resume:
            raise SystemExit("generate needs --resume <checkpoint.pt>")
        device = _resolve_device(args.device)
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        model = KediTherapistModel(ModelConfig(**ckpt["model_config"]))
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(device).eval()
        tok_path = os.path.join(args.data_dir, "tokenizer.json")
        tokenizer = KediTokenizer.load(tok_path)
        prompt_ids = torch.tensor([tokenizer.encode(args.prompt, add_bos=True)], dtype=torch.long, device=device)
        gen_ids = model.generate(
            prompt_ids,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
        )
        print("\n" + tokenizer.decode(gen_ids[0].tolist(), skip_special_tokens=True))
        return

    # Mode: train
    train_bin = os.path.join(args.data_dir, "train.bin")
    val_bin = os.path.join(args.data_dir, "val.bin")
    tok_path = os.path.join(args.data_dir, "tokenizer.json")
    if not os.path.exists(train_bin):
        raise SystemExit(
            f"Missing {train_bin}. Run `prepare_data.py --out-dir {args.data_dir}` first to build the dataset."
        )
    if not os.path.exists(tok_path):
        raise SystemExit(f"Missing {tok_path}. Run `prepare_data.py --out-dir {args.data_dir}` first.")

    eff_seq_len = args.seq_len if args.seq_len is not None else int(SCALE_PRESETS[args.scale]["max_seq_len"])

    tokenizer = KediTokenizer.load(tok_path)
    train_dataset = PackedTokenDataset.from_bin(train_bin, seq_len=eff_seq_len)
    val_dataset = PackedTokenDataset.from_bin(val_bin, seq_len=eff_seq_len) if os.path.exists(val_bin) else None
    val_sources = _load_val_sources(args.data_dir, seq_len=eff_seq_len)

    tokens_per_step = args.batch_size * args.grad_accum * eff_seq_len
    seqs_per_step = args.batch_size * args.grad_accum

    is_cooldown = args.cooldown_steps is not None
    if is_cooldown:
        if args.cooldown_steps <= 0:
            raise SystemExit("--cooldown-steps must be a positive integer.")
        if not args.resume or not os.path.exists(args.resume):
            raise SystemExit("--cooldown-steps requires an existing --resume <checkpoint.pt>.")
        resume_meta = torch.load(args.resume, map_location="cpu", weights_only=False)
        resume_step = int(resume_meta.get("step", 0))
        del resume_meta
        steps = resume_step + args.cooldown_steps
        warmup_steps = 0
        decay_steps = args.cooldown_steps
        lr_schedule = "wsd"
        default_out_dir = f"checkpoints/{args.scale}_therapy_cooldown"
        default_run_name = f"llama_gqa_{args.scale}_therapy_cooldown"
    else:
        if args.train_tokens is not None:
            steps = int(-(-args.train_tokens // tokens_per_step))
        elif args.steps is not None:
            steps = args.steps
        else:
            # Exact 1 full pass over train.bin (= 1 epoch fineWebTherapy + N epochs eBookClean)
            steps = max(1, len(train_dataset) // seqs_per_step)
        warmup_steps = max(1, min(steps // 3, int(steps * args.warmup_ratio)))
        decay_steps = max(1, min(steps - warmup_steps, int(steps * args.decay_ratio)))
        lr_schedule = args.lr_schedule
        default_out_dir = f"checkpoints/{args.scale}_therapy"
        default_run_name = f"llama_gqa_{args.scale}_therapy"

    model_overrides = {"logit_softcap": args.logit_softcap}
    if args.rope_theta is not None:
        model_overrides["rope_theta"] = args.rope_theta
    m_cfg = build_model_config(
        scale_name=args.scale,
        vocab_size=tokenizer.vocab_size,
        max_seq_len=eff_seq_len,
        **model_overrides,
    )
    model = KediTherapistModel(m_cfg)

    total_params = model.count_parameters(include_embeddings=True)
    non_emb_params = model.count_parameters(include_embeddings=False)

    out_dir = args.out_dir or default_out_dir
    run_name = args.run_name or default_run_name
    active_steps = args.cooldown_steps if is_cooldown else steps
    log_every = args.log_every if args.log_every is not None else max(1, min(50, max(1, active_steps // 20)))

    t_cfg = TrainConfig(
        run_name=run_name,
        output_dir=out_dir,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum,
        seq_len=eff_seq_len,
        max_steps=steps,
        warmup_steps=warmup_steps,
        decay_steps=decay_steps,
        lr_schedule=lr_schedule,
        learning_rate=args.lr,
        min_lr_ratio=args.min_lr_ratio,
        eval_every=args.eval_every,
        eval_batches=args.eval_batches,
        save_every=args.save_every,
        log_every=log_every,
        dtype=args.dtype,
        seed=args.seed,
        milestone_every=args.save_every * 2 if args.milestone_every is None else args.milestone_every,
        keep_pre_decay=(False if is_cooldown else not args.no_pre_decay),
        compile=args.compile,
        compile_backend=args.compile_backend,
    )

    meta_path = Path(args.data_dir) / "meta.json"
    meta_info = ""
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        eb_ep = meta.get("ebook_clean", {}).get("epochs", "?")
        fw_ep = meta.get("fineweb_therapy", {}).get("epochs", 1)
        meta_info = f" | Mix: fineWebTherapy {fw_ep}x + eBookClean {eb_ep}x"

    print(
        f"[Dataset] Memory-mapped {len(train_dataset.tokens):,} train tokens "
        f"({len(train_dataset):,} seqs of len {eff_seq_len}) from {train_bin}{meta_info}"
    )
    if val_sources:
        print(
            "[Val Sets] "
            + ", ".join(f"{k}: {len(v.tokens):,} tok" for k, v in sorted(val_sources.items()))
        )
    print(
        f"\n[Training] KediTherapist LLAMA_GQA ({args.scale}) - "
        f"{total_params/1e6:.2f}M total params ({non_emb_params/1e6:.2f}M non-embedding) | "
        f"seq_len={eff_seq_len}, rope_theta={int(m_cfg.rope_theta):,}"
    )
    print(
        f"  Steps: {steps:,} ({steps * tokens_per_step / 1e6:,.1f}M tokens, "
        f"~{steps * tokens_per_step / non_emb_params:.1f} tok/non-emb param)"
        + (f"  [COOLDOWN: {args.cooldown_steps:,} decay steps from step {steps - args.cooldown_steps:,}]" if is_cooldown else "")
    )
    print(
        f"  Schedule ({lr_schedule.upper()}): Warmup {warmup_steps:,} | "
        f"Stable {max(0, steps - warmup_steps - decay_steps):,} | Decay {decay_steps:,}"
    )
    print(
        f"  LR: {args.lr:.2e} -> {args.lr * args.min_lr_ratio:.2e} | Batch: {args.batch_size}x{args.grad_accum} "
        f"({tokens_per_step:,} tok/step) | Logit Softcap: {args.logit_softcap}",
        flush=True,
    )

    device = _resolve_device(args.device)
    trainer = KediTrainer(
        model=model,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        train_config=t_cfg,
        val_sources=val_sources,
        device=device,
        resume_ckpt=args.resume,
    )
    train_out = trainer.train()

    # Post-training YaRN 2x context extension check (if val has >= 2 * seq_len tokens)
    if val_dataset is not None and len(val_dataset.tokens) >= eff_seq_len * 2:
        long_sample = (
            torch.from_numpy(val_dataset.tokens[: eff_seq_len * 2].astype("int64"))
            .unsqueeze(0)
            .to(device)
        )
        model.eval()
        with torch.no_grad():
            model.extend_context_yarn(eff_seq_len * 2, scale_factor=1.0)
            loss_no_yarn = float(model(long_sample, labels=long_sample)["loss"].item())

            model.extend_context_yarn(eff_seq_len * 2, scale_factor=2.0)
            loss_yarn = float(model(long_sample, labels=long_sample)["loss"].item())
            model.extend_context_yarn(eff_seq_len, scale_factor=1.0)

        print("\n" + "=" * 72)
        print(f"YaRN 2x Context Window Evaluation ({eff_seq_len} -> {eff_seq_len * 2} tokens)")
        print(f"  Extrapolation Loss (No YaRN) : {loss_no_yarn:.4f} (PPL: {torch.exp(torch.tensor(loss_no_yarn)):.2f})")
        print(f"  YaRN Scaled Loss             : {loss_yarn:.4f} (PPL: {torch.exp(torch.tensor(loss_yarn)):.2f})")
        print("=" * 72)

    # Sample therapy-domain generation
    prompt = "In attachment theory, secure attachment develops when"
    prompt_ids = torch.tensor([tokenizer.encode(prompt, add_bos=True)], dtype=torch.long, device=device)
    gen_ids = model.generate(prompt_ids, max_new_tokens=64, temperature=0.7, top_k=40)
    print("\nSample Generation:")
    print(tokenizer.decode(gen_ids[0].tolist(), skip_special_tokens=True))
    print("\nCheckpoint saved to:", train_out["checkpoint_path"], flush=True)


if __name__ == "__main__":
    main()
