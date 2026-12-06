"""
CLI for generating, validating, and splitting multi-turn CBT / ACT / Common-Factors / Safety
SFT datasets tailored to KediTherapist's context-length tiers (default: Tier 2 = 2048 & Tier 3 = 4096).

Works with any OpenAI-compatible API endpoint (OpenRouter, OpenAI, Gemini OpenAI-compat,
vLLM, Ollama, LM Studio) via `--base-url`, `--api-key`, and `--model` (or `OPENAI_BASE_URL`,
`OPENAI_API_KEY`, `OPENAI_MODEL` environment variables).

Examples:
    # 1. Preview 100 stratified Tier 2 (2048) + Tier 3 (4096) clinical blueprints (zero API calls):
    .venv\\Scripts\\python generate_sft_data.py --mode blueprints --count 100 --tiers 2048 4096

    # 2. Generate a 60-conversation pilot batch using an OpenAI-compatible endpoint:
    $env:OPENAI_BASE_URL="https://openrouter.ai/api/v1"
    $env:OPENAI_API_KEY="sk-or-..."
    $env:OPENAI_MODEL="anthropic/claude-sonnet-4"
    .venv\\Scripts\\python -u generate_sft_data.py --mode generate --count 60 --tiers 2048 4096 --workers 4 --out-dir data/sft_multiturn_pilot

    # 3. Validate an existing JSONL with KediTokenizer and build stratified train.jsonl / val.jsonl:
    .venv\\Scripts\\python generate_sft_data.py --mode validate --input data/sft_multiturn_pilot/accepted.jsonl --max-seq-len 4096 --split-out-dir data/sft_multiturn_pilot
"""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from pathlib import Path
from typing import Dict, List

from keditherapist.data.clinical_blueprints import (
    CONCERN_DOMAINS,
    DEFAULT_MULTITURN_SYSTEM_PROMPT,
    DEFAULT_PROFILE,
    MODALITY_PROFILES,
    TIER_SPECS,
    sample_blueprints,
)
from keditherapist.data.multiturn_gen import (
    GenerationConfig,
    OpenAICompatClient,
    generate_multiturn_dataset,
)
from keditherapist.data.sft_dataset import load_multiturn_jsonl, stratified_train_val_split
from keditherapist.tokenizer.tokenizer import KediTokenizer


def _cmd_blueprints(args: argparse.Namespace) -> None:
    include_think_tiers = _resolve_think_tiers(args)
    bps = sample_blueprints(
        count=args.count,
        tiers=args.tiers,
        seed=args.seed,
        profile=args.profile,
        include_think_tiers=include_think_tiers,
        allowed_concerns=args.concerns,
        system_prompt=args.system_prompt or DEFAULT_MULTITURN_SYSTEM_PROMPT,
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bp_path = out_dir / "blueprints.jsonl"
    with bp_path.open("w", encoding="utf-8") as f:
        for bp in bps:
            f.write(json.dumps(bp.to_dict(), ensure_ascii=False) + "\n")

    mod_counts = Counter(bp.modality for bp in bps)
    tier_counts = Counter(bp.ctx_tier for bp in bps)
    proc_counts = Counter(bp.process_id for bp in bps)
    concern_counts = Counter(bp.concern_id for bp in bps)
    think_count = sum(1 for bp in bps if bp.include_think)

    print("=" * 72)
    print(f"Generated {len(bps):,} clinical blueprints (profile={args.profile}) -> {bp_path}")
    print(f"  Tiers          : {dict(sorted(tier_counts.items()))}")
    print(f"  Modalities     : {dict(mod_counts)}")
    print(f"  With <|think|> : {think_count:,}/{len(bps):,}")
    print(f"  Unique procs   : {len(proc_counts)} | Unique concerns: {len(concern_counts)}/{len(CONCERN_DOMAINS)}")
    print("=" * 72)
    for bp in bps[: min(8, len(bps))]:
        print(
            f"  - {bp.blueprint_id} | ctx={bp.ctx_tier} | ex={bp.target_exchanges} | "
            f"{bp.modality}/{bp.process_id} | {bp.concern_id} | persona={bp.persona_id} | think={bp.include_think}"
        )


def _resolve_think_tiers(args: argparse.Namespace) -> List[int]:
    if args.no_think:
        return []
    if args.think_tiers is not None:
        return list(args.think_tiers)
    return [t for t in args.tiers if TIER_SPECS[t].allow_think_default]


def _cmd_generate(args: argparse.Namespace) -> None:
    base_url = args.base_url or os.environ.get("OPENAI_BASE_URL", "http://localhost:11434/v1")
    api_key = args.api_key if args.api_key is not None else os.environ.get("OPENAI_API_KEY", "")
    model = args.model or os.environ.get("OPENAI_MODEL", "")
    if not model:
        raise SystemExit("Error: specify --model or set OPENAI_MODEL environment variable.")

    client_model = args.client_model or os.environ.get("OPENAI_CLIENT_MODEL") or model
    judge_model = args.judge_model or os.environ.get("OPENAI_JUDGE_MODEL") or model

    tok_path = os.path.join(args.data_dir, "tokenizer.json")
    tokenizer = KediTokenizer.load(tok_path)

    include_think_tiers = _resolve_think_tiers(args)
    bps = sample_blueprints(
        count=args.count,
        tiers=args.tiers,
        seed=args.seed,
        profile=args.profile,
        include_think_tiers=include_think_tiers,
        allowed_concerns=args.concerns,
        system_prompt=args.system_prompt or DEFAULT_MULTITURN_SYSTEM_PROMPT,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "blueprints.jsonl").open("w", encoding="utf-8") as f:
        for bp in bps:
            f.write(json.dumps(bp.to_dict(), ensure_ascii=False) + "\n")

    therapist_client = OpenAICompatClient(base_url=base_url, model=model, api_key=api_key, timeout=args.timeout)
    sim_client = (
        therapist_client
        if client_model == model
        else OpenAICompatClient(base_url=base_url, model=client_model, api_key=api_key, timeout=args.timeout)
    )
    judge_client = (
        therapist_client
        if judge_model == model
        else OpenAICompatClient(base_url=base_url, model=judge_model, api_key=api_key, timeout=args.timeout)
    )

    print("=" * 72)
    print(f"KediTherapist Multi-Turn CBT/ACT/Safety SFT Generator")
    print(f"  Endpoint        : {base_url}")
    print(f"  Therapist model : {model}")
    print(f"  Client model    : {client_model}")
    print(f"  Judge model     : {judge_model} (enabled={not args.no_judge})")
    print(f"  Blueprints      : {len(bps):,} | Tiers: {args.tiers} | <|think|> tiers: {include_think_tiers}")
    print(f"  Output dir      : {out_dir}")
    print("=" * 72, flush=True)

    def _on_progress(done: int, total: int, bid: str, accepted: bool) -> None:
        status = "ACCEPT" if accepted else "REJECT"
        print(f"  [{done:>4}/{total}] {status:<6} | {bid}", flush=True)

    gen_cfg = GenerationConfig(
        out_dir=str(out_dir),
        workers=args.workers,
        resume=not args.no_resume,
        run_judge=not args.no_judge,
        min_axis_score=args.min_axis_score,
        min_avg_score=args.min_avg_score,
        therapist_temp=args.therapist_temp,
        client_temp=args.client_temp,
        max_turn_retries=args.max_turn_retries,
    )

    summary = generate_multiturn_dataset(
        blueprints=bps,
        tokenizer=tokenizer,
        therapist_fn=therapist_client,
        client_fn=sim_client,
        judge_fn=judge_client,
        config=gen_cfg,
        progress_callback=_on_progress,
    )
    print("\n" + "=" * 72)
    print("Generation Summary:")
    print(json.dumps(summary, indent=2))
    print("=" * 72, flush=True)


def _cmd_validate(args: argparse.Namespace) -> None:
    if not args.input:
        raise SystemExit("Error: --input path to multi-turn JSONL is required for --mode validate.")
    tok_path = os.path.join(args.data_dir, "tokenizer.json")
    tokenizer = KediTokenizer.load(tok_path)

    examples, meta = load_multiturn_jsonl(
        jsonl_path=args.input,
        tokenizer=tokenizer,
        max_seq_len=args.max_seq_len,
        include_think=not args.no_think,
        min_rubric_score=args.min_rubric_score,
    )
    print("=" * 72)
    print("Multi-Turn SFT Validation Report:")
    print(json.dumps(meta, indent=2))
    print("=" * 72)

    if args.split_out_dir and examples:
        # Map kept IDs back to raw JSON lines so metadata is preserved in train.jsonl / val.jsonl
        raw_by_id: Dict[str, str] = {}
        with Path(args.input).open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f, start=1):
                s = line.strip()
                if not s:
                    continue
                rec = json.loads(s)
                rid = str(rec.get("id") or rec.get("blueprint_id") or f"row_{idx}")
                raw_by_id[rid] = s

        train_ex, val_ex = stratified_train_val_split(examples, val_fraction=args.val_fraction, seed=args.seed)
        split_dir = Path(args.split_out_dir)
        split_dir.mkdir(parents=True, exist_ok=True)
        with (split_dir / "train.jsonl").open("w", encoding="utf-8") as f:
            for ex in train_ex:
                if ex.example_id in raw_by_id:
                    f.write(raw_by_id[ex.example_id] + "\n")
        with (split_dir / "val.jsonl").open("w", encoding="utf-8") as f:
            for ex in val_ex:
                if ex.example_id in raw_by_id:
                    f.write(raw_by_id[ex.example_id] + "\n")
        print(
            f"Wrote stratified splits -> {split_dir / 'train.jsonl'} ({len(train_ex):,}) "
            f"& {split_dir / 'val.jsonl'} ({len(val_ex):,})"
        )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["blueprints", "generate", "validate"], default="blueprints")
    ap.add_argument("--data-dir", type=str, default="data/therapy_mix", help="Directory containing tokenizer.json")
    ap.add_argument("--out-dir", type=str, default="data/sft_multiturn")
    ap.add_argument("--count", type=int, default=100, help="Number of clinical blueprints / conversations")
    ap.add_argument(
        "--profile",
        choices=sorted(MODALITY_PROFILES.keys()),
        default=DEFAULT_PROFILE,
        help="Modality mix preset: cbt_focus (60% CBT, default), cbt_pure (72% CBT, 0% ACT), or balanced_cbt_act (35/35)",
    )
    ap.add_argument(
        "--concerns",
        type=str,
        nargs="*",
        default=None,
        help="Optional subset of concern IDs from CONCERN_DOMAINS to target",
    )
    ap.add_argument(
        "--tiers",
        type=int,
        nargs="+",
        default=[2048, 4096],
        choices=sorted(TIER_SPECS.keys()),
        help="Context tiers to target (default: 2048 4096)",
    )
    ap.add_argument(
        "--think-tiers",
        type=int,
        nargs="*",
        default=None,
        help="Which tiers include compact <|think|> clinical formulation blocks (default: 4096 only)",
    )
    ap.add_argument("--no-think", action="store_true", help="Disable <|think|> blocks across all tiers")
    ap.add_argument("--system-prompt", type=str, default=None)
    ap.add_argument("--seed", type=int, default=42)

    # OpenAI-compatible teacher endpoint options
    ap.add_argument("--base-url", type=str, default=None, help="OpenAI-compatible base URL (or OPENAI_BASE_URL)")
    ap.add_argument("--api-key", type=str, default=None, help="API key (or OPENAI_API_KEY; optional for local servers)")
    ap.add_argument("--model", type=str, default=None, help="Therapist generator model name (or OPENAI_MODEL)")
    ap.add_argument("--client-model", type=str, default=None, help="Optional separate simulated client model")
    ap.add_argument("--judge-model", type=str, default=None, help="Optional separate clinical rubric judge model")
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--min-axis-score", type=int, default=4)
    ap.add_argument("--min-avg-score", type=float, default=4.2)
    ap.add_argument("--therapist-temp", type=float, default=0.65)
    ap.add_argument("--client-temp", type=float, default=0.85)
    ap.add_argument("--max-turn-retries", type=int, default=2)

    # Validation / splitting options
    ap.add_argument("--input", type=str, default=None, help="Input multi-turn JSONL for --mode validate")
    ap.add_argument("--max-seq-len", type=int, default=4096)
    ap.add_argument("--min-rubric-score", type=float, default=None)
    ap.add_argument("--split-out-dir", type=str, default=None, help="Directory to write train.jsonl & val.jsonl")
    ap.add_argument("--val-fraction", type=float, default=0.1)

    args = ap.parse_args()
    if args.mode == "blueprints":
        _cmd_blueprints(args)
    elif args.mode == "generate":
        _cmd_generate(args)
    else:
        _cmd_validate(args)


if __name__ == "__main__":
    main()
