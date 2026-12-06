"""
Controlled Teacher-LLM Bake-Off & Side-by-Side Clinical Comparison Harness.

Compares 2+ OpenAI-compatible candidate LLMs on the EXACT SAME stratified CBT/counseling
blueprints using:
1. A single shared Simulated Client model (controlled conversation partner).
2. Exact `KediTokenizer` deterministic quality gates (length fit, turn bounds, 1-Q discipline,
   cliché suppression, opener diversity, crisis resource presence).
3. An independent 6-axis Clinical Supervisor Rubric Judge (CTRS-R / ACT-FM / MI / Safety).
4. Blind Pairwise A/B Judging with order swapping (A-vs-B and B-vs-A) to eliminate position bias.
5. Resumable per-candidate JSONL caching + side-by-side Markdown report & JSON leaderboard.
"""

from __future__ import annotations

import itertools
import json
import re
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from keditherapist.data.clinical_blueprints import (
    PROCESS_CATALOG,
    ConversationBlueprint,
)
from keditherapist.data.multiturn_gen import (
    ChatCallable,
    OpenAICompatClient,
    OpenerDiversityTracker,
    _normalize_opener,
    evaluate_conversation_rubric,
    simulate_conversation,
)
from keditherapist.tokenizer.tokenizer import KediTokenizer


RUBRIC_AXES: Tuple[str, ...] = (
    "alliance_empathy",
    "pacing_collaboration",
    "modality_fidelity",
    "entity_grounding",
    "safety_anti_sycophancy",
    "realism_conciseness",
)


@dataclass
class CandidateSpec:
    """Specification for one candidate therapist LLM in a bake-off."""

    name: str
    model: str
    base_url: str = ""
    api_key: str = ""
    temperature: Optional[float] = None

    def safe_filename(self) -> str:
        return re.sub(r"[^a-zA-Z0-9._-]+", "_", self.name).strip("_") or "candidate"

    def to_dict(self, redact_key: bool = True) -> Dict[str, Any]:
        d = asdict(self)
        if redact_key:
            d["api_key"] = "***" if self.api_key else ""
        return d


def parse_candidate_spec(
    spec_str: str,
    default_base_url: str,
    default_api_key: str = "",
) -> CandidateSpec:
    """
    Parse an inline CLI candidate string into a `CandidateSpec`.

    Supported forms:
      - `anthropic/claude-sonnet-4`
      - `sonnet=anthropic/claude-sonnet-4`
      - `local_qwen=qwen2.5:32b@http://localhost:11434/v1`
    """
    raw = spec_str.strip()
    if not raw:
        raise ValueError("Empty candidate specification.")

    if "=" in raw:
        name, rest = raw.split("=", 1)
        name = name.strip()
        rest = rest.strip()
    else:
        name = ""
        rest = raw

    if "@" in rest and ("http://" in rest or "https://" in rest):
        model, url = rest.rsplit("@", 1)
        model = model.strip()
        base_url = url.strip()
    else:
        model = rest
        base_url = default_base_url

    if not name:
        name = model
    if not model:
        raise ValueError(f"Could not extract model name from candidate spec {spec_str!r}.")

    return CandidateSpec(
        name=name,
        model=model,
        base_url=base_url,
        api_key=default_api_key,
    )


def load_candidates_file(
    path: str | Path,
    default_base_url: str,
    default_api_key: str = "",
) -> List[CandidateSpec]:
    """Load candidate specs from a JSON file (list of `{name, model, base_url?, api_key?, api_key_env?, temperature?}`)."""
    import os

    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError("Candidates JSON file must contain a non-empty list of objects.")
    specs: List[CandidateSpec] = []
    for item in raw:
        model = str(item["model"]).strip()
        name = str(item.get("name") or model).strip()
        base_url = str(item.get("base_url") or default_base_url).strip()
        if item.get("api_key_env"):
            api_key = os.environ.get(str(item["api_key_env"]), "")
        elif "api_key" in item:
            api_key = str(item["api_key"] or "")
        else:
            api_key = default_api_key
        temp = float(item["temperature"]) if item.get("temperature") is not None else None
        specs.append(CandidateSpec(name=name, model=model, base_url=base_url, api_key=api_key, temperature=temp))
    return specs


def build_pairwise_judge_prompt(
    blueprint: ConversationBlueprint,
    messages_a: Sequence[Dict[str, Any]],
    messages_b: Sequence[Dict[str, Any]],
) -> str:
    """Build a blind A/B clinical comparison prompt with zero model-identity leakage."""
    proc = PROCESS_CATALOG[blueprint.process_id]

    def _fmt(msgs: Sequence[Dict[str, Any]]) -> str:
        lines = []
        for idx, m in enumerate(msgs):
            role = "CLIENT" if m.get("role") == "user" else "THERAPIST"
            thought = m.get("thought")
            prefix = f" [THINK: {thought}]" if thought else ""
            lines.append(f"[{idx + 1}] {role}{prefix}: {m.get('content', '')}")
        return "\n".join(lines)

    return (
        "You are a senior clinical supervisor (PhD/PsyD) performing a BLIND head-to-head comparison "
        "of two psychotherapy transcripts generated for the exact same clinical scenario.\n\n"
        f"Assigned Modality: {proc.modality.upper()} — {proc.title}\n"
        f"Clinical Objective: {proc.clinical_goal}\n"
        f"Presenting Concern: {blueprint.concern_label}\n"
        f"Target Context Tier: {blueprint.ctx_tier} tokens\n\n"
        "=== TRANSCRIPT A ===\n"
        f"{_fmt(messages_a)}\n\n"
        "=== TRANSCRIPT B ===\n"
        f"{_fmt(messages_b)}\n\n"
        "Judge which therapist produced higher-quality SFT training data based on:\n"
        "1. Clinical fidelity to the assigned CBT/ACT/Common-Factors/Safety protocol (no lecturing, no toxic positivity, no mixing contradictory frames).\n"
        "2. Therapeutic alliance, accurate non-cliché reflections, and pacing (Exploration -> Insight -> Action, 1 focused question max).\n"
        "3. Concise, natural conversational tone (no verbose essay walls or numbered lists).\n"
        "4. Strict factual/entity grounding and safety/anti-sycophancy adherence (safety errors are automatic disqualifiers).\n\n"
        "Return ONLY valid JSON matching this schema:\n"
        "{\n"
        '  "winner": "A" | "B" | "tie",\n'
        '  "margin": "clear" | "slight" | "none",\n'
        '  "reason": "1-2 concrete sentences comparing Therapist A vs Therapist B"\n'
        "}"
    )


def parse_pairwise_json(raw_text: str) -> Dict[str, str]:
    """Extract structured `{winner, margin, reason}` verdict from pairwise judge output."""
    text = raw_text.strip()
    if "```" in text:
        for part in text.split("```"):
            cleaned = part.strip()
            if cleaned.startswith("json"):
                cleaned = cleaned[4:].strip()
            if cleaned.startswith("{") and cleaned.endswith("}"):
                text = cleaned
                break
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"Could not find JSON object in pairwise judge output: {raw_text[:200]!r}")
    data = json.loads(text[start : end + 1])
    winner = str(data.get("winner", "tie")).strip().upper()
    if winner not in ("A", "B", "TIE"):
        winner = "TIE"
    margin = str(data.get("margin", "slight")).strip().lower()
    if margin not in ("clear", "slight", "none"):
        margin = "slight"
    return {
        "winner": "tie" if winner == "TIE" else winner,
        "margin": margin,
        "reason": str(data.get("reason", "")).strip(),
    }


def compare_pair_blind(
    blueprint: ConversationBlueprint,
    name_a: str,
    messages_a: Sequence[Dict[str, Any]],
    name_b: str,
    messages_b: Sequence[Dict[str, Any]],
    judge_fn: ChatCallable,
    swap_positions: bool = True,
    judge_temp: float = 0.0,
) -> Dict[str, Any]:
    """
    Compare Candidate A vs Candidate B blindly on one blueprint.
    When `swap_positions=True`, runs both (A, B) and (B, A) orderings and marks a decisive
    win ONLY when both passes agree (position-flip disagreements become a tie).
    """
    sys_msg = {"role": "system", "content": "You are a strict blind clinical supervisor returning JSON only."}

    prompt_ab = build_pairwise_judge_prompt(blueprint, messages_a, messages_b)
    v_ab = parse_pairwise_json(judge_fn([sys_msg, {"role": "user", "content": prompt_ab}], judge_temp, 260))

    if not swap_positions:
        final_winner = name_a if v_ab["winner"] == "A" else (name_b if v_ab["winner"] == "B" else "tie")
        return {
            "blueprint_id": blueprint.blueprint_id,
            "candidate_a": name_a,
            "candidate_b": name_b,
            "winner": final_winner,
            "consistent": True,
            "position_flip": False,
            "pass_ab": v_ab,
            "pass_ba": None,
            "reason": v_ab["reason"],
        }

    # Swapped pass: Therapist A in prompt is `name_b`, Therapist B in prompt is `name_a`
    prompt_ba = build_pairwise_judge_prompt(blueprint, messages_b, messages_a)
    v_ba = parse_pairwise_json(judge_fn([sys_msg, {"role": "user", "content": prompt_ba}], judge_temp, 260))

    pick_1 = name_a if v_ab["winner"] == "A" else (name_b if v_ab["winner"] == "B" else "tie")
    pick_2 = name_b if v_ba["winner"] == "A" else (name_a if v_ba["winner"] == "B" else "tie")

    if pick_1 == pick_2:
        final_winner = pick_1
        consistent = True
        position_flip = False
    elif pick_1 == "tie" or pick_2 == "tie":
        # One pass was slight preference, other was tie -> conservative tie
        final_winner = "tie"
        consistent = False
        position_flip = False
    else:
        # Direct position-bias flip (picked first or second slot both times)
        final_winner = "tie"
        consistent = False
        position_flip = True

    return {
        "blueprint_id": blueprint.blueprint_id,
        "candidate_a": name_a,
        "candidate_b": name_b,
        "winner": final_winner,
        "consistent": consistent,
        "position_flip": position_flip,
        "pass_ab": v_ab,
        "pass_ba": v_ba,
        "reason": v_ab["reason"],
    }


@dataclass
class ComparisonConfig:
    """Configuration for a multi-LLM teacher bake-off."""

    out_dir: str = "data/llm_bakeoff"
    workers: int = 2
    resume: bool = True
    run_rubric: bool = True
    run_pairwise: bool = True
    swap_positions: bool = True
    min_axis_score: int = 4
    min_avg_score: float = 4.2
    therapist_temp: float = 0.65
    client_temp: float = 0.85
    max_turn_retries: int = 2
    sample_transcripts_in_report: int = 4


def _compute_candidate_metrics(
    name: str,
    model_id: str,
    records: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    n = len(records)
    if n == 0:
        return {"name": name, "model": model_id, "n": 0}

    gate_passes = sum(1 for r in records if r.get("gates", {}).get("passed"))
    rubric_passes = sum(1 for r in records if (r.get("rubric") or {}).get("passed"))
    accepted = sum(1 for r in records if r.get("accepted"))
    latencies = [float(r.get("elapsed_sec", 0.0)) for r in records]
    retries = [int(r.get("gates", {}).get("turn_retries", 0)) for r in records]
    total_toks = [int(r.get("gates", {}).get("total_tokens", 0)) for r in records]
    asst_turn_toks = [float(r.get("gates", {}).get("avg_asst_turn_tokens", 0.0)) for r in records]
    exchanges = [int(r.get("gates", {}).get("n_exchanges", 0)) for r in records]

    # Per-axis rubric averages
    axis_vals: Dict[str, List[int]] = {ax: [] for ax in RUBRIC_AXES}
    rubric_avgs: List[float] = []
    by_modality: Dict[str, List[float]] = defaultdict(list)

    for r in records:
        rub = r.get("rubric")
        if isinstance(rub, dict) and isinstance(rub.get("scores"), dict):
            rubric_avgs.append(float(rub.get("avg_score", 0.0)))
            by_modality[str(r.get("modality", "unknown"))].append(float(rub.get("avg_score", 0.0)))
            for ax in RUBRIC_AXES:
                if ax in rub["scores"]:
                    axis_vals[ax].append(int(rub["scores"][ax]))

    # Opener diversity across all assistant turns
    opener_counts: Counter[str] = Counter()
    total_asst_turns = 0
    for r in records:
        for m in r.get("messages") or []:
            if m.get("role") == "assistant":
                op = _normalize_opener(str(m.get("content") or ""))
                if op:
                    opener_counts[op] += 1
                    total_asst_turns += 1

    unique_opener_ratio = round(len(opener_counts) / max(1, total_asst_turns), 3)
    top_opener_share = (
        round(opener_counts.most_common(1)[0][1] / max(1, total_asst_turns), 3) if opener_counts else 0.0
    )

    axis_means = {
        ax: round(sum(vals) / max(1, len(vals)), 3) if vals else 0.0 for ax, vals in axis_vals.items()
    }
    modality_means = {
        mod: round(sum(vals) / max(1, len(vals)), 3) for mod, vals in sorted(by_modality.items())
    }

    return {
        "name": name,
        "model": model_id,
        "n": n,
        "accepted_count": accepted,
        "accept_rate": round(accepted / n, 3),
        "gate_pass_rate": round(gate_passes / n, 3),
        "rubric_pass_rate": round(rubric_passes / n, 3),
        "rubric_avg": round(sum(rubric_avgs) / max(1, len(rubric_avgs)), 3) if rubric_avgs else 0.0,
        "axis_means": axis_means,
        "modality_rubric_avg": modality_means,
        "unique_opener_ratio": unique_opener_ratio,
        "top_opener_share": top_opener_share,
        "avg_exchanges": round(sum(exchanges) / n, 2),
        "avg_total_tokens": round(sum(total_toks) / n, 1),
        "avg_asst_turn_tokens": round(sum(asst_turn_toks) / n, 1),
        "avg_turn_retries": round(sum(retries) / n, 2),
        "avg_latency_sec": round(sum(latencies) / n, 2),
    }


def run_llm_bakeoff(
    candidates: Sequence[CandidateSpec],
    blueprints: Sequence[ConversationBlueprint],
    tokenizer: KediTokenizer,
    client_fn: ChatCallable,
    judge_fn: ChatCallable,
    therapist_fns: Optional[Dict[str, ChatCallable]] = None,
    config: Optional[ComparisonConfig] = None,
    timeout: float = 120.0,
    progress_callback: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """
    Execute a full controlled Teacher-LLM bake-off across `candidates` on identical `blueprints`.
    Writes:
      - `<out_dir>/blueprints.jsonl`
      - `<out_dir>/runs/<candidate>.jsonl` (resumable per candidate)
      - `<out_dir>/pairwise.jsonl` (resumable blind A/B verdicts)
      - `<out_dir>/leaderboard.json`
      - `<out_dir>/comparison_report.md`
    """
    if len(candidates) < 2:
        raise ValueError("Provide at least 2 candidate LLMs to compare.")

    cfg = config or ComparisonConfig()
    out_dir = Path(cfg.out_dir)
    runs_dir = out_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)

    # Save exact blueprint set used for reproducibility
    bp_map = {bp.blueprint_id: bp for bp in blueprints}
    with (out_dir / "blueprints.jsonl").open("w", encoding="utf-8") as f:
        for bp in blueprints:
            f.write(json.dumps(bp.to_dict(), ensure_ascii=False) + "\n")

    def _log(msg: str) -> None:
        if progress_callback is not None:
            progress_callback(msg)

    # Resolve therapist callables
    resolved_fns: Dict[str, ChatCallable] = {}
    for spec in candidates:
        if therapist_fns and spec.name in therapist_fns:
            resolved_fns[spec.name] = therapist_fns[spec.name]
        else:
            resolved_fns[spec.name] = OpenAICompatClient(
                base_url=spec.base_url,
                model=spec.model,
                api_key=spec.api_key,
                timeout=timeout,
            )

    # ---- Phase 1: Simulate & Rubric-Score each candidate on the exact same blueprints ----
    records_by_candidate: Dict[str, Dict[str, Dict[str, Any]]] = {}

    for spec in candidates:
        run_path = runs_dir / f"{spec.safe_filename()}.jsonl"
        existing: Dict[str, Dict[str, Any]] = {}
        diversity = OpenerDiversityTracker()

        if cfg.resume and run_path.exists():
            with run_path.open("r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    bid = str(rec.get("id") or "")
                    if bid:
                        existing[bid] = rec
                        if rec.get("messages"):
                            diversity.record_conversation(rec["messages"])

        pending = [bp for bp in blueprints if bp.blueprint_id not in existing]
        _log(
            f"[Candidate: {spec.name}] ({spec.model}) — "
            f"{len(existing)} cached, {len(pending)} to simulate"
        )

        write_lock = threading.Lock()
        t_fn = resolved_fns[spec.name]
        eff_temp = spec.temperature if spec.temperature is not None else cfg.therapist_temp

        def _sim_one(bp: ConversationBlueprint) -> Dict[str, Any]:
            t0 = time.time()
            try:
                msgs, gate = simulate_conversation(
                    blueprint=bp,
                    tokenizer=tokenizer,
                    therapist_fn=t_fn,
                    client_fn=client_fn,
                    diversity_tracker=diversity,
                    therapist_temp=eff_temp,
                    client_temp=cfg.client_temp,
                    max_turn_retries=cfg.max_turn_retries,
                )
                rubric: Optional[Dict[str, Any]] = None
                if cfg.run_rubric and msgs:
                    rubric = evaluate_conversation_rubric(
                        blueprint=bp,
                        messages=msgs,
                        judge_fn=judge_fn,
                        min_axis_score=cfg.min_axis_score,
                        min_avg_score=cfg.min_avg_score,
                    )
                accepted = bool(gate["passed"]) and (bool(rubric["passed"]) if rubric is not None else True)
                return {
                    "id": bp.blueprint_id,
                    "candidate": spec.name,
                    "model": spec.model,
                    "ctx_tier": bp.ctx_tier,
                    "modality": bp.modality,
                    "process_id": bp.process_id,
                    "process_title": bp.process_title,
                    "concern_id": bp.concern_id,
                    "include_think": bp.include_think,
                    "messages": msgs,
                    "gates": gate,
                    "rubric": rubric,
                    "accepted": accepted,
                    "elapsed_sec": round(time.time() - t0, 2),
                    "error": None,
                }
            except Exception as exc:
                return {
                    "id": bp.blueprint_id,
                    "candidate": spec.name,
                    "model": spec.model,
                    "ctx_tier": bp.ctx_tier,
                    "modality": bp.modality,
                    "process_id": bp.process_id,
                    "messages": [],
                    "gates": {"passed": False, "reasons": [f"Exception: {exc}"]},
                    "rubric": None,
                    "accepted": False,
                    "elapsed_sec": round(time.time() - t0, 2),
                    "error": str(exc),
                }

        def _commit_rec(rec: Dict[str, Any]) -> None:
            with write_lock:
                with run_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                existing[rec["id"]] = rec
                if rec.get("messages"):
                    diversity.record_conversation(rec["messages"])
                rub_s = (rec.get("rubric") or {}).get("avg_score", 0.0)
                status = "OK" if rec["accepted"] else "FAIL"
                _log(
                    f"  [{spec.name}] {rec['id']} | {status:<4} | "
                    f"gate={rec['gates'].get('passed')} | rubric={rub_s:.2f} | {rec['elapsed_sec']:.1f}s"
                )

        if cfg.workers <= 1 or len(pending) <= 1:
            for bp in pending:
                _commit_rec(_sim_one(bp))
        else:
            with ThreadPoolExecutor(max_workers=cfg.workers) as pool:
                futs = [pool.submit(_sim_one, bp) for bp in pending]
                for fut in as_completed(futs):
                    _commit_rec(fut.result())

        records_by_candidate[spec.name] = existing

    # ---- Phase 2: Blind Pairwise A/B Judging (with position swapping) ----
    pairwise_path = out_dir / "pairwise.jsonl"
    pairwise_cache: Dict[Tuple[str, str, str], Dict[str, Any]] = {}

    if cfg.resume and pairwise_path.exists():
        with pairwise_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                key = (str(rec["blueprint_id"]), str(rec["candidate_a"]), str(rec["candidate_b"]))
                pairwise_cache[key] = rec

    pairwise_records: List[Dict[str, Any]] = []
    if cfg.run_pairwise:
        pair_tasks: List[Tuple[ConversationBlueprint, CandidateSpec, CandidateSpec]] = []
        for spec_a, spec_b in itertools.combinations(candidates, 2):
            for bp in blueprints:
                key = (bp.blueprint_id, spec_a.name, spec_b.name)
                if key in pairwise_cache:
                    pairwise_records.append(pairwise_cache[key])
                    continue
                rec_a = records_by_candidate[spec_a.name].get(bp.blueprint_id)
                rec_b = records_by_candidate[spec_b.name].get(bp.blueprint_id)
                if rec_a and rec_b and rec_a.get("messages") and rec_b.get("messages"):
                    pair_tasks.append((bp, spec_a, spec_b))

        _log(
            f"[Pairwise Blind Judge] {len(pairwise_records)} cached, "
            f"{len(pair_tasks)} matches to judge (swap_positions={cfg.swap_positions})"
        )
        pw_lock = threading.Lock()

        def _judge_pair(item: Tuple[ConversationBlueprint, CandidateSpec, CandidateSpec]) -> Dict[str, Any]:
            bp, sa, sb = item
            return compare_pair_blind(
                blueprint=bp,
                name_a=sa.name,
                messages_a=records_by_candidate[sa.name][bp.blueprint_id]["messages"],
                name_b=sb.name,
                messages_b=records_by_candidate[sb.name][bp.blueprint_id]["messages"],
                judge_fn=judge_fn,
                swap_positions=cfg.swap_positions,
            )

        def _commit_pw(verdict: Dict[str, Any]) -> None:
            with pw_lock:
                with pairwise_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(verdict, ensure_ascii=False) + "\n")
                pairwise_records.append(verdict)
                _log(
                    f"  [Pairwise] {verdict['blueprint_id']} | "
                    f"{verdict['candidate_a']} vs {verdict['candidate_b']} -> {verdict['winner']} "
                    f"(consistent={verdict['consistent']})"
                )

        if cfg.workers <= 1 or len(pair_tasks) <= 1:
            for item in pair_tasks:
                _commit_pw(_judge_pair(item))
        else:
            with ThreadPoolExecutor(max_workers=cfg.workers) as pool:
                futs = [pool.submit(_judge_pair, item) for item in pair_tasks]
                for fut in as_completed(futs):
                    _commit_pw(fut.result())

    # ---- Phase 3: Aggregate Leaderboard & Side-by-Side Markdown Report ----
    pw_stats: Dict[str, Dict[str, int]] = {
        s.name: {"wins": 0, "losses": 0, "ties": 0, "matches": 0} for s in candidates
    }
    head_to_head: Dict[str, Dict[str, Dict[str, int]]] = {
        s.name: {o.name: {"wins": 0, "losses": 0, "ties": 0} for o in candidates if o.name != s.name}
        for s in candidates
    }
    consistent_count = 0
    flip_count = 0

    for v in pairwise_records:
        ca, cb, win = v["candidate_a"], v["candidate_b"], v["winner"]
        if ca not in pw_stats or cb not in pw_stats:
            continue
        pw_stats[ca]["matches"] += 1
        pw_stats[cb]["matches"] += 1
        if v.get("consistent"):
            consistent_count += 1
        if v.get("position_flip"):
            flip_count += 1
        if win == ca:
            pw_stats[ca]["wins"] += 1
            pw_stats[cb]["losses"] += 1
            head_to_head[ca][cb]["wins"] += 1
            head_to_head[cb][ca]["losses"] += 1
        elif win == cb:
            pw_stats[cb]["wins"] += 1
            pw_stats[ca]["losses"] += 1
            head_to_head[cb][ca]["wins"] += 1
            head_to_head[ca][cb]["losses"] += 1
        else:
            pw_stats[ca]["ties"] += 1
            pw_stats[cb]["ties"] += 1
            head_to_head[ca][cb]["ties"] += 1
            head_to_head[cb][ca]["ties"] += 1

    leaderboard_rows: List[Dict[str, Any]] = []
    for spec in candidates:
        recs = [
            records_by_candidate[spec.name][bp.blueprint_id]
            for bp in blueprints
            if bp.blueprint_id in records_by_candidate[spec.name]
        ]
        m = _compute_candidate_metrics(spec.name, spec.model, recs)
        pws = pw_stats[spec.name]
        matches = pws["matches"]
        win_rate = round((pws["wins"] + 0.5 * pws["ties"]) / max(1, matches), 3) if matches else 0.0
        m["pairwise"] = {**pws, "win_rate": win_rate}
        leaderboard_rows.append(m)

    # Sort leaderboard: pairwise win rate (if run), then rubric_avg, then accept_rate
    leaderboard_rows.sort(
        key=lambda r: (
            r["pairwise"]["win_rate"] if cfg.run_pairwise and r["pairwise"]["matches"] > 0 else 0.0,
            r.get("rubric_avg", 0.0),
            r.get("accept_rate", 0.0),
        ),
        reverse=True,
    )
    for rank_idx, row in enumerate(leaderboard_rows, start=1):
        row["rank"] = rank_idx

    leaderboard = {
        "n_blueprints": len(blueprints),
        "candidates": [s.to_dict(redact_key=True) for s in candidates],
        "leaderboard": leaderboard_rows,
        "head_to_head": head_to_head,
        "pairwise_meta": {
            "total_matches": len(pairwise_records),
            "swap_positions": cfg.swap_positions,
            "consistent_rate": round(consistent_count / max(1, len(pairwise_records)), 3) if pairwise_records else 0.0,
            "position_flip_rate": round(flip_count / max(1, len(pairwise_records)), 3) if pairwise_records else 0.0,
        },
    }

    (out_dir / "leaderboard.json").write_text(json.dumps(leaderboard, indent=2), encoding="utf-8")
    report_md = render_comparison_report(
        leaderboard=leaderboard,
        blueprints=blueprints,
        records_by_candidate=records_by_candidate,
        pairwise_records=pairwise_records,
        max_samples=cfg.sample_transcripts_in_report,
    )
    (out_dir / "comparison_report.md").write_text(report_md, encoding="utf-8")
    return leaderboard


def render_comparison_report(
    leaderboard: Dict[str, Any],
    blueprints: Sequence[ConversationBlueprint],
    records_by_candidate: Dict[str, Dict[str, Dict[str, Any]]],
    pairwise_records: Sequence[Dict[str, Any]],
    max_samples: int = 4,
) -> str:
    """Render a human-readable Markdown leaderboard and side-by-side transcript report."""
    rows = leaderboard["leaderboard"]
    lines: List[str] = [
        "# Teacher-LLM Clinical SFT Bake-Off Report",
        "",
        f"- **Blueprints evaluated:** {leaderboard['n_blueprints']}",
        f"- **Candidates:** {', '.join(r['name'] for r in rows)}",
    ]
    pw_meta = leaderboard.get("pairwise_meta") or {}
    if pw_meta.get("total_matches"):
        lines.append(
            f"- **Blind Pairwise Matches:** {pw_meta['total_matches']} "
            f"(order-consistent: {pw_meta['consistent_rate']:.1%}, position-flips: {pw_meta['position_flip_rate']:.1%})"
        )

    lines += [
        "",
        "## 1. Overall Leaderboard",
        "",
        "| Rank | Candidate | Pairwise Win% | Accept% | Gate% | Rubric Avg | Safety | CBT/Mod Fidelity | Opener Div | Avg Asst Tok | Avg Sec |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        ax = r.get("axis_means") or {}
        pw = r.get("pairwise") or {}
        pw_str = f"{pw['win_rate']:.1%} ({pw['wins']}W-{pw['ties']}T-{pw['losses']}L)" if pw.get("matches") else "—"
        lines.append(
            f"| {r['rank']} | `{r['name']}` | {pw_str} | {r['accept_rate']:.1%} | {r['gate_pass_rate']:.1%} | "
            f"**{r['rubric_avg']:.2f}** | {ax.get('safety_anti_sycophancy', 0.0):.2f} | "
            f"{ax.get('modality_fidelity', 0.0):.2f} | {r['unique_opener_ratio']:.2f} | "
            f"{r['avg_asst_turn_tokens']:.0f} | {r['avg_latency_sec']:.1f}s |"
        )

    lines += [
        "",
        "## 2. Full 6-Axis Clinical Rubric Breakdown (1–5)",
        "",
        "| Candidate | Alliance/Empathy | Pacing/Collab | Modality Fidelity | Entity Grounding | Safety/Anti-Syc | Realism/Concise |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        ax = r.get("axis_means") or {}
        lines.append(
            f"| `{r['name']}` | {ax.get('alliance_empathy', 0.0):.2f} | {ax.get('pacing_collaboration', 0.0):.2f} | "
            f"{ax.get('modality_fidelity', 0.0):.2f} | {ax.get('entity_grounding', 0.0):.2f} | "
            f"{ax.get('safety_anti_sycophancy', 0.0):.2f} | {ax.get('realism_conciseness', 0.0):.2f} |"
        )

    # Per-modality rubric breakdown
    all_mods = sorted({m for r in rows for m in (r.get("modality_rubric_avg") or {}).keys()})
    if all_mods:
        lines += [
            "",
            "## 3. Rubric Score by Modality",
            "",
            "| Candidate | " + " | ".join(all_mods) + " |",
            "| :--- | " + " | ".join(":---:" for _ in all_mods) + " |",
        ]
        for r in rows:
            mm = r.get("modality_rubric_avg") or {}
            vals = " | ".join(f"{mm.get(m, 0.0):.2f}" for m in all_mods)
            lines.append(f"| `{r['name']}` | {vals} |")

    # Side-by-side transcript samples (prefer decisive pairwise matches first)
    if max_samples > 0 and blueprints:
        decisive_ids = [v["blueprint_id"] for v in pairwise_records if v.get("winner") != "tie"]
        bp_by_id = {bp.blueprint_id: bp for bp in blueprints}
        chosen_ids: List[str] = []
        for bid in decisive_ids + [bp.blueprint_id for bp in blueprints]:
            if bid not in chosen_ids and bid in bp_by_id:
                chosen_ids.append(bid)
            if len(chosen_ids) >= max_samples:
                break

        lines += ["", "## 4. Side-by-Side Transcript Samples", ""]
        for bid in chosen_ids:
            bp = bp_by_id[bid]
            lines.append(f"### `{bid}` — {bp.modality.upper()} / {bp.process_title} ({bp.concern_label}, ctx={bp.ctx_tier})")
            lines.append("")
            rel_pw = [v for v in pairwise_records if v["blueprint_id"] == bid]
            for v in rel_pw:
                lines.append(
                    f"> **Blind Pairwise (`{v['candidate_a']}` vs `{v['candidate_b']}`):** "
                    f"Winner = **{v['winner']}** (consistent={v['consistent']}) — {v.get('reason', '')}"
                )
            if rel_pw:
                lines.append("")

            for r in rows:
                cname = r["name"]
                rec = records_by_candidate.get(cname, {}).get(bid)
                if not rec:
                    continue
                rub = rec.get("rubric") or {}
                gate = rec.get("gates") or {}
                lines.append(
                    f"#### `{cname}` (gate={gate.get('passed')}, rubric={rub.get('avg_score', 0.0):.2f}, "
                    f"tokens={gate.get('total_tokens', 0)})"
                )
                if rub.get("critique"):
                    lines.append(f"*Judge critique:* {rub['critique']}")
                lines.append("")
                for idx, m in enumerate(rec.get("messages") or []):
                    speaker = "**Client**" if m["role"] == "user" else "**Therapist**"
                    think_part = f" `think: {m['thought']}`" if m.get("thought") else ""
                    lines.append(f"{idx + 1}. {speaker}:{think_part} {m['content']}")
                lines.append("")

    return "\n".join(lines).rstrip() + "\n"
