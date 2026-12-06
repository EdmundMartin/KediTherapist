"""
Teacher-LLM Bake-Off CLI for KediTherapist SFT Data Generation.

Compares 2+ OpenAI-compatible candidate LLMs head-to-head on the EXACT SAME stratified
CBT / counseling / safety blueprints using:
- One shared Simulated Client model (`--client-model`)
- Exact `KediTokenizer` deterministic gates
- One independent 6-axis Clinical Rubric Judge (`--judge-model`)
- Blind Pairwise A/B judging with order swapping (eliminates position bias)
- Resumable per-candidate transcript caches (`runs/<name>.jsonl`) + `comparison_report.md`

Examples:
    # Compare 3 OpenRouter models using a shared client & independent judge:
    $env:OPENAI_BASE_URL="https://openrouter.ai/api/v1"
    $env:OPENAI_API_KEY="sk-or-..."
    .venv\\Scripts\\python -u compare_llms.py `
      --candidates "claude=anthropic/claude-sonnet-4" "gpt=openai/gpt-4.1" "gemini=google/gemini-2.5-pro" `
      --client-model "openai/gpt-4.1-mini" `
      --judge-model "anthropic/claude-opus-4" `
      --count 16 --tiers 2048 4096 --profile cbt_focus --workers 4

    # Mix cloud API + local Ollama/vLLM via inline `@url` or `--candidates-file candidates.json`:
    .venv\\Scripts\\python -u compare_llms.py `
      --candidates "cloud=openai/gpt-4.1" "local_qwen=qwen2.5:32b@http://localhost:11434/v1" `
      --client-model "openai/gpt-4.1-mini" --judge-model "anthropic/claude-sonnet-4"
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import List

from keditherapist.data.clinical_blueprints import (
    DEFAULT_MULTITURN_SYSTEM_PROMPT,
    DEFAULT_PROFILE,
    MODALITY_PROFILES,
    TIER_SPECS,
    sample_blueprints,
)
from keditherapist.data.llm_compare import (
    CandidateSpec,
    ComparisonConfig,
    load_candidates_file,
    parse_candidate_spec,
    run_llm_bakeoff,
)
from keditherapist.data.multiturn_gen import OpenAICompatClient
from keditherapist.tokenizer.tokenizer import KediTokenizer


def _resolve_think_tiers(args: argparse.Namespace) -> List[int]:
    if args.no_think:
        return []
    if args.think_tiers is not None:
        return list(args.think_tiers)
    return [t for t in args.tiers if TIER_SPECS[t].allow_think_default]


def _print_stdout_leaderboard(leaderboard: dict) -> None:
    rows = leaderboard["leaderboard"]
    print("\n" + "=" * 116)
    print(
        f"{'Rank':<5} | {'Candidate':<24} | {'Pairwise Win%':<18} | {'Accept%':<8} | "
        f"{'Gate%':<7} | {'Rubric':<7} | {'Safety':<7} | {'CBT/Mod':<7} | {'OpDiv':<6} | {'Tok':<5} | {'Sec':<6}"
    )
    print("-" * 116)
    for r in rows:
        ax = r.get("axis_means") or {}
        pw = r.get("pairwise") or {}
        pw_s = f"{pw['win_rate']:.1%} ({pw['wins']}-{pw['ties']}-{pw['losses']})" if pw.get("matches") else "n/a"
        print(
            f"{r['rank']:<5} | {r['name'][:24]:<24} | {pw_s:<18} | {r['accept_rate']*100:>6.1f}%  | "
            f"{r['gate_pass_rate']*100:>5.1f}%  | {r['rubric_avg']:>6.2f}  | "
            f"{ax.get('safety_anti_sycophancy', 0.0):>6.2f}  | {ax.get('modality_fidelity', 0.0):>6.2f}  | "
            f"{r['unique_opener_ratio']:>5.2f}  | {r['avg_asst_turn_tokens']:>4.0f}  | {r['avg_latency_sec']:>5.1f}s"
        )
    print("=" * 116)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--candidates",
        type=str,
        nargs="+",
        default=None,
        help="2+ candidate specs: `model`, `label=model`, or `label=model@http://host:port/v1`",
    )
    ap.add_argument(
        "--candidates-file",
        type=str,
        default=None,
        help="JSON file listing candidate dicts `{name, model, base_url?, api_key_env?, temperature?}`",
    )
    ap.add_argument("--base-url", type=str, default=None, help="Default OpenAI-compatible base URL (or OPENAI_BASE_URL)")
    ap.add_argument("--api-key", type=str, default=None, help="Default API key (or OPENAI_API_KEY)")

    # Shared simulated client & independent clinical judge
    ap.add_argument("--client-model", type=str, default=None, help="Shared simulated client model (or OPENAI_CLIENT_MODEL)")
    ap.add_argument("--client-base-url", type=str, default=None)
    ap.add_argument("--client-api-key", type=str, default=None)
    ap.add_argument("--judge-model", type=str, default=None, help="Independent clinical judge model (or OPENAI_JUDGE_MODEL)")
    ap.add_argument("--judge-base-url", type=str, default=None)
    ap.add_argument("--judge-api-key", type=str, default=None)

    # Blueprint controls
    ap.add_argument("--data-dir", type=str, default="data/therapy_mix", help="Directory containing tokenizer.json")
    ap.add_argument("--out-dir", type=str, default="data/llm_bakeoff")
    ap.add_argument("--count", type=int, default=16, help="Number of shared clinical blueprints to evaluate")
    ap.add_argument(
        "--tiers",
        type=int,
        nargs="+",
        default=[2048, 4096],
        choices=sorted(TIER_SPECS.keys()),
    )
    ap.add_argument(
        "--profile",
        choices=sorted(MODALITY_PROFILES.keys()),
        default=DEFAULT_PROFILE,
        help="Modality mix preset (default: cbt_focus)",
    )
    ap.add_argument("--concerns", type=str, nargs="*", default=None)
    ap.add_argument("--think-tiers", type=int, nargs="*", default=None)
    ap.add_argument("--no-think", action="store_true")
    ap.add_argument("--system-prompt", type=str, default=None)
    ap.add_argument("--seed", type=int, default=42)

    # Execution & judging controls
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--timeout", type=float, default=120.0)
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--no-rubric", action="store_true")
    ap.add_argument("--no-pairwise", action="store_true")
    ap.add_argument(
        "--no-swap-positions",
        action="store_true",
        help="Run single-pass pairwise judging instead of A/B + B/A order-swapped consistency checks",
    )
    ap.add_argument("--min-axis-score", type=int, default=4)
    ap.add_argument("--min-avg-score", type=float, default=4.2)
    ap.add_argument("--therapist-temp", type=float, default=0.65)
    ap.add_argument("--client-temp", type=float, default=0.85)
    ap.add_argument("--max-turn-retries", type=int, default=2)
    ap.add_argument("--sample-transcripts", type=int, default=4, help="Matched transcript comparisons to embed in report")
    args = ap.parse_args()

    default_url = args.base_url or os.environ.get("OPENAI_BASE_URL", "http://localhost:11434/v1")
    default_key = args.api_key if args.api_key is not None else os.environ.get("OPENAI_API_KEY", "")

    candidates: List[CandidateSpec] = []
    if args.candidates_file:
        candidates.extend(load_candidates_file(args.candidates_file, default_url, default_key))
    if args.candidates:
        candidates.extend(parse_candidate_spec(s, default_url, default_key) for s in args.candidates)

    if len(candidates) < 2:
        raise SystemExit("Error: specify at least 2 models via --candidates or --candidates-file.")
    if len({c.name for c in candidates}) != len(candidates):
        raise SystemExit("Error: candidate names must be unique (use `label=model` if comparing same model at different settings).")

    client_model = args.client_model or os.environ.get("OPENAI_CLIENT_MODEL") or candidates[0].model
    judge_model = args.judge_model or os.environ.get("OPENAI_JUDGE_MODEL")
    if (not args.no_rubric or not args.no_pairwise) and not judge_model:
        raise SystemExit("Error: specify --judge-model (or OPENAI_JUDGE_MODEL) for rubric/pairwise judging.")

    client_url = args.client_base_url or default_url
    client_key = args.client_api_key if args.client_api_key is not None else default_key
    judge_url = args.judge_base_url or default_url
    judge_key = args.judge_api_key if args.judge_api_key is not None else default_key

    if judge_model and any(c.model == judge_model for c in candidates):
        print(
            f"[WARNING] Judge model ({judge_model}) matches one of the candidates — "
            "prefer an independent judge model to avoid self-preference bias!",
            flush=True,
        )

    tokenizer = KediTokenizer.load(os.path.join(args.data_dir, "tokenizer.json"))
    think_tiers = _resolve_think_tiers(args)
    blueprints = sample_blueprints(
        count=args.count,
        tiers=args.tiers,
        seed=args.seed,
        profile=args.profile,
        include_think_tiers=think_tiers,
        allowed_concerns=args.concerns,
        system_prompt=args.system_prompt or DEFAULT_MULTITURN_SYSTEM_PROMPT,
    )

    client_api = OpenAICompatClient(base_url=client_url, model=client_model, api_key=client_key, timeout=args.timeout)
    judge_api = (
        OpenAICompatClient(base_url=judge_url, model=judge_model, api_key=judge_key, timeout=args.timeout)
        if judge_model
        else client_api
    )

    print("=" * 72)
    print("KediTherapist Teacher-LLM Clinical Bake-Off")
    print(f"  Candidates   : {', '.join(f'{c.name} ({c.model})' for c in candidates)}")
    print(f"  Client model : {client_model}")
    print(f"  Judge model  : {judge_model or 'disabled'}")
    print(f"  Blueprints   : {len(blueprints)} | Profile: {args.profile} | Tiers: {args.tiers} | Think: {think_tiers}")
    print(f"  Output dir   : {args.out_dir}")
    print("=" * 72, flush=True)

    cfg = ComparisonConfig(
        out_dir=args.out_dir,
        workers=args.workers,
        resume=not args.no_resume,
        run_rubric=not args.no_rubric,
        run_pairwise=not args.no_pairwise,
        swap_positions=not args.no_swap_positions,
        min_axis_score=args.min_axis_score,
        min_avg_score=args.min_avg_score,
        therapist_temp=args.therapist_temp,
        client_temp=args.client_temp,
        max_turn_retries=args.max_turn_retries,
        sample_transcripts_in_report=args.sample_transcripts,
    )

    leaderboard = run_llm_bakeoff(
        candidates=candidates,
        blueprints=blueprints,
        tokenizer=tokenizer,
        client_fn=client_api,
        judge_fn=judge_api,
        config=cfg,
        timeout=args.timeout,
        progress_callback=lambda msg: print(msg, flush=True),
    )

    _print_stdout_leaderboard(leaderboard)
    out = Path(args.out_dir)
    print(f"\nSaved JSON leaderboard : {out / 'leaderboard.json'}")
    print(f"Saved Markdown report  : {out / 'comparison_report.md'}")


if __name__ == "__main__":
    main()
