"""Build a release folder (`model.safetensors`, `config.json`, `tokenizer.json`, `README.md`)
for one KediTherapist base checkpoint, and optionally publish it to the Hugging Face Hub.

Intentionally omits all training data source names and mix breakdowns — only the total training
token count is reported on the model card.

Examples:
    .venv\\Scripts\\python prepare_release.py --ckpt checkpoints/pico_therapy_cooldown/llama_gqa_pico_therapy_cooldown.pt --capabilities docs/pico-capabilities.md --hardware "One AMD Radeon 890M (laptop iGPU, ROCm on Windows)"
    .venv\\Scripts\\python prepare_release.py --ckpt ... --repo <user>/KediTherapist-pico-base --push
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file

from keditherapist.config import ModelConfig
from model_card import FAMILY, LOGO, build_card, fmt_tokens, model_name, param_counts


def run_from_cmd(cmd: str, default_steps: int | None = None) -> dict:
    """Parse schedule and batch details from a `main.py --mode train` command string."""
    def flag(name, default, cast=str):
        m = re.search(rf"--{name}[ =](\S+)", cmd)
        return cast(m.group(1)) if m else default

    steps = flag("steps", default_steps, int)
    cooldown_steps = flag("cooldown-steps", None, int)
    run: dict = {
        "lr": flag("lr", 2.5e-3, float),
        "min_lr_ratio": flag("min-lr-ratio", 0.1, float),
        "batch": flag("batch-size", 4, int),
        "grad_accum": flag("grad-accum", 4, int),
        "seq_len": flag("seq-len", None, int),
        "compile": "--compile" in cmd,
    }
    if steps:
        run["steps"] = steps
        if cooldown_steps:
            # Main run warmup ratio (3% of original planned run or explicit override) + explicit cooldown decay
            warmup = flag("warmup-steps", max(10, int(steps * flag("warmup-ratio", 0.03, float))), int)
            run["warmup"] = warmup
            run["decay"] = cooldown_steps
            run["stable"] = max(0, steps - warmup - cooldown_steps)
        else:
            run["warmup"] = max(10, int(steps * flag("warmup-ratio", 0.03, float)))
            run["decay"] = max(20, int(steps * flag("decay-ratio", 0.15, float)))
            run["stable"] = max(0, steps - run["warmup"] - run["decay"])
    return run


def bench_results(ckpt: str, log: str = "evals.jsonl") -> tuple[dict, str]:
    """Return `(metrics_by_task, prompt_style)` from the latest matching line(s) in `evals.jsonl`."""
    out: dict = {}
    prompt_style = "cloze"
    target = Path(ckpt).resolve()
    if Path(log).exists():
        for line in Path(log).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("ckpt") and Path(r["ckpt"]).resolve() == target:
                prompt_style = r.get("prompt_style", prompt_style)
                out.update({k: v for k, v in r.items() if isinstance(v, dict) and "acc_norm" in v})
    return out, prompt_style


def load_ckpt(path: str) -> tuple[ModelConfig, dict, list, int | None, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    return ModelConfig(**ck["model_config"]), ck["model_state_dict"], ck.get("history") or [], ck.get("step"), ck


def checkpoint_column(ckpt: str, label: str | None = None, log: str = "evals.jsonl") -> tuple | None:
    if not Path(ckpt).exists():
        return None
    cfg, _, history, _, ck = load_ckpt(ckpt)
    n = param_counts(cfg)
    is_sft = bool(ck.get("sft"))
    if is_sft:
        asst_tok = history[-1].get("asst_tokens_seen", 0) if history else 0
        tok_str = f"600M + {asst_tok / 1e6:.1f}M SFT" if asst_tok else "SFT"
        val_loss = None  # SFT val loss is assistant-only on dialogue test set, not comparable to pretrain val loss
    else:
        tokens = history[-1].get("tokens_processed", 0) if history else 0
        tok_str = fmt_tokens(tokens)
        val_loss = history[-1]["val_loss"] if history else None
    evals, _ = bench_results(ckpt, log=log)
    return (
        label or model_name(cfg.scale_name, variant="sft" if is_sft else "base"),
        n["total"],
        n["non_embedding"],
        tok_str,
        evals,
        val_loss,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="Trained checkpoint (.pt)")
    ap.add_argument("--card-only", action="store_true", help="Write only the model card to <ckpt>-card.md")
    ap.add_argument("--compare", nargs="*", default=[], help="Other KediTherapist checkpoints for scale comparison")
    ap.add_argument("--data-dir", default="data/therapy_mix", help="Dataset dir containing tokenizer.json")
    ap.add_argument("--eval-log", default="evals.jsonl", help="Path to evals.jsonl")
    ap.add_argument("--hardware", default="One AMD Radeon 890M (laptop iGPU, ROCm on Windows)")
    ap.add_argument("--train-cmd", default=None, help="Training command line for schedule/batch metadata")
    ap.add_argument("--warmup-steps", type=int, default=None, help="Explicit warmup step count for card")
    ap.add_argument("--decay-steps", type=int, default=None, help="Explicit decay step count for card")
    ap.add_argument("--capabilities", default=None, help="Markdown file for 'What it can and can't do'")
    ap.add_argument("--code-url", default=None, help="Optional GitHub repo URL for the Usage section")
    ap.add_argument("--out-dir", default=None, help="Output folder (default: release/KediTherapist-<scale>-<variant>)")
    ap.add_argument("--variant", default=None, help="Model variant suffix ('base' or 'sft'; auto-detected from ckpt)")
    ap.add_argument("--license", default="apache-2.0", help="SPDX / HF license identifier (e.g. apache-2.0, cc-by-nc-4.0)")
    ap.add_argument("--base-model-repo", default=None, help="For SFT cards: HF repo id of the base checkpoint")
    ap.add_argument("--sft-data-summary", default=None, help="For SFT cards: short description of SFT data")
    ap.add_argument("--repo", default=None, help="HF repo id to publish to (default: <your user>/<name>)")
    ap.add_argument("--push", action="store_true", help="Upload the release folder to Hugging Face Hub after building")
    ap.add_argument("--private", action="store_true", help="With --push: create the HF repo as private")
    args = ap.parse_args()

    cfg, state, history, ckpt_step, ck = load_ckpt(args.ckpt)
    is_sft = bool(ck.get("sft")) or (args.variant == "sft")
    variant = args.variant or ("sft" if is_sft else "base")
    counts = param_counts(cfg)
    tokens = int(history[-1].get("tokens_processed", 0)) if (history and not is_sft) else 0
    if is_sft and history:
        tokens = int(history[-1].get("asst_tokens_seen", 0))
    total_steps = ckpt_step or (history[-1].get("step") if history else None)

    sft_info = None
    if is_sft:
        base_tokens = None
        base_ckpt = ck.get("base_ckpt")
        if base_ckpt and Path(base_ckpt).exists():
            _, _, base_hist, _, _ = load_ckpt(base_ckpt)
            if base_hist:
                base_tokens = int(base_hist[-1].get("tokens_processed", 0))
        sft_info = {
            "scale": cfg.scale_name,
            "base_model": model_name(cfg.scale_name, "base"),
            "base_model_repo": args.base_model_repo,
            "base_tokens": base_tokens,
            "system_prompt": ck.get("system_prompt"),
            "data_summary": args.sft_data_summary,
            "steps": total_steps,
            "epochs": int(round(ck.get("epoch", 3))),
            "batch": 4,
            "grad_accum": 4,
            "lr": 3e-4,
            "min_lr_ratio": 0.05,
            "warmup_ratio": 0.05,
            "weight_decay": 0.01,
        }

    run = run_from_cmd(args.train_cmd or "", default_steps=total_steps)
    if run.get("seq_len") is None:
        run["seq_len"] = cfg.max_seq_len
    if args.warmup_steps is not None:
        run["warmup"] = args.warmup_steps
    if args.decay_steps is not None:
        run["decay"] = args.decay_steps
    if run.get("steps") and run.get("warmup") is not None and run.get("decay") is not None:
        run["stable"] = max(0, run["steps"] - run["warmup"] - run["decay"])
    if run.get("batch"):
        run["tokens_per_step"] = run["batch"] * run["grad_accum"] * run["seq_len"]

    tok_path = Path(args.data_dir) / "tokenizer.json"
    if not tok_path.exists():
        raise SystemExit(f"Missing tokenizer at {tok_path}")

    name = model_name(cfg.scale_name, variant=variant)
    out = Path(args.out_dir or f"release/{name}")
    logo_src = Path(__file__).resolve().parent / LOGO
    if args.card_only:
        logo = Path(os.path.relpath(logo_src, Path(args.ckpt).resolve().parent)).as_posix() if logo_src.exists() else None
    else:
        logo = LOGO if logo_src.exists() else None

    files = [
        (
            "model.safetensors",
            "PyTorch weights, `keditherapist` parameter names"
            + ("; the output head is tied to `tok_embeddings.weight` and not stored" if cfg.tie_word_embeddings else ""),
        ),
        ("config.json", "`ModelConfig` for `keditherapist`"),
        ("tokenizer.json", "Byte-level BPE tokenizer (Hugging Face `tokenizers` format)"),
    ]
    if logo and not args.card_only:
        files.append((LOGO, f"The {FAMILY} logo"))

    skip = {Path(args.ckpt).resolve()}
    columns = [checkpoint_column(args.ckpt, "**This model**", log=args.eval_log)]
    columns += [
        c
        for c in (
            checkpoint_column(p, log=args.eval_log)
            for p in dict.fromkeys(args.compare)
            if Path(p).resolve() not in skip
        )
        if c
    ]
    evals, prompt_style = bench_results(args.ckpt, log=args.eval_log)

    md = build_card(
        cfg=cfg,
        counts=counts,
        tokens=tokens,
        history=history,
        run=run,
        evals=evals,
        prompt_style=prompt_style,
        columns=columns,
        files=files,
        hardware=args.hardware,
        capabilities=Path(args.capabilities).read_text(encoding="utf-8").strip() if args.capabilities else None,
        code_url=args.code_url,
        ckpt=args.ckpt,
        logo=logo,
        variant=variant,
        sft_info=sft_info,
        license_id=args.license,
    )

    if args.card_only:
        path = Path(args.ckpt).with_name(f"{Path(args.ckpt).stem}-card.md")
        path.write_text(md, encoding="utf-8")
        print(f"wrote {path}")
    else:
        out.mkdir(parents=True, exist_ok=True)
        weights = {
            k: v.contiguous()
            for k, v in state.items()
            if not (cfg.tie_word_embeddings and k == "lm_head.weight")
        }
        save_file(
            weights,
            out / "model.safetensors",
            metadata={
                "format": "pt",
                "scale": cfg.scale_name,
                "arch": cfg.arch_type,
                "tokens": str(tokens),
            },
        )
        (out / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2), encoding="utf-8")
        shutil.copyfile(tok_path, out / "tokenizer.json")
        (out / "README.md").write_text(md, encoding="utf-8")
        if logo:
            shutil.copyfile(logo_src, out / LOGO)

        print(f"Release folder: {out}")
        for p in sorted(out.iterdir()):
            print(f"  {p.name:28s} {p.stat().st_size / 1e6:8.2f} MB")

        if args.push:
            from huggingface_hub import HfApi

            api = HfApi()
            repo = args.repo or f"{api.whoami()['name']}/{name}"
            api.create_repo(repo, repo_type="model", private=args.private, exist_ok=True)
            api.upload_folder(
                repo_id=repo,
                folder_path=str(out),
                repo_type="model",
                commit_message=f"Release {name}",
            )
            print(f"Published: https://huggingface.co/{repo}")
        else:
            print(f"\nTo publish: .venv\\Scripts\\python prepare_release.py --ckpt {args.ckpt} --repo <user>/{name} --push")

    print(
        f"Card for {name}: benchmarks found: {', '.join(evals) or 'none'}"
        + ("" if args.capabilities else "  (capabilities section is a TODO; pass --capabilities FILE)")
    )


if __name__ == "__main__":
    main()
