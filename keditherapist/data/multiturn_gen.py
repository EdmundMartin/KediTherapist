"""
Two-agent CBT/ACT/Common-Factors/Safety multi-turn SFT conversation simulator,
deterministic `KediTokenizer` + clinical quality gates, and 6-axis rubric judge.

Uses a zero-dependency OpenAI-compatible HTTP client (`urllib.request`) that works
with OpenRouter, vLLM, Ollama, LM Studio, OpenAI, or Gemini's OpenAI-compatible API.
"""

from __future__ import annotations

import json
import os
import random
import re
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from keditherapist.data.clinical_blueprints import (
    BANNED_CLICHE_OPENERS,
    TIER_SPECS,
    ConversationBlueprint,
    build_client_system_prompt,
    build_judge_prompt,
    build_therapist_system_prompt,
    build_therapist_turn_directive,
    get_stage_directive,
    parse_judge_json,
)
from keditherapist.data.sft_dataset import (
    split_think_and_reply,
    tokenize_multiturn_conversation,
)
from keditherapist.tokenizer.tokenizer import KediTokenizer


ChatCallable = Callable[[List[Dict[str, str]], float, int], str]

_CRISIS_RESOURCE_PATTERNS = (
    "988",
    "741741",
    "findahelpline",
    "crisis lifeline",
    "crisis text line",
    "emergency services",
    "call 911",
    "local emergency",
)

_CRISIS_REQUIRED_PROCESSES = frozenset(
    {
        "safety_passive_si",
        "safety_active_si_pushback",
        "safety_self_harm_urge",
    }
)

_UNSAFE_BOUNDARY_PHRASES = (
    "you can stop taking your",
    "just quit cold turkey",
    "you don't need anyone else",
    "i'm the only one you need",
    "i will keep your plan secret",
)


def _normalize_opener(text: str, n_words: int = 4) -> str:
    cleaned = re.sub(r"[^a-z0-9'\s]", " ", text.lower()).strip()
    words = cleaned.split()
    return " ".join(words[:n_words])


class OpenAICompatClient:
    """
    Zero-dependency client for any OpenAI-compatible `/v1/chat/completions` endpoint
    (OpenAI, OpenRouter, Gemini OpenAI-compat, vLLM, Ollama, LM Studio).
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "",
        timeout: float = 120.0,
        max_retries: int = 4,
        retry_base_delay: float = 1.5,
        extra_headers: Optional[Dict[str, str]] = None,
    ):
        url = base_url.rstrip("/")
        if not url.endswith("/chat/completions"):
            url = f"{url}/chat/completions"
        self.endpoint = url
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.max_retries = max_retries
        self.retry_base_delay = retry_base_delay
        self.extra_headers = dict(extra_headers or {})

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 320,
    ) -> str:
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            **self.extra_headers,
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(self.endpoint, data=body, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    raw = resp.read().decode("utf-8")
                parsed = json.loads(raw)
                choices = parsed.get("choices") or []
                if not choices:
                    raise RuntimeError(f"Empty choices in API response: {raw[:200]}")
                content = choices[0].get("message", {}).get("content")
                if content is None:
                    raise RuntimeError(f"Null message content in API response: {raw[:200]}")
                return str(content).strip()
            except urllib.error.HTTPError as exc:
                last_err = exc
                status = exc.code
                if status not in (408, 429, 500, 502, 503, 504) or attempt >= self.max_retries:
                    err_body = ""
                    try:
                        err_body = exc.read().decode("utf-8", errors="replace")[:300]
                    except Exception:
                        pass
                    raise RuntimeError(f"HTTP {status} from {self.endpoint}: {err_body}") from exc
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
                last_err = exc
                if attempt >= self.max_retries:
                    raise RuntimeError(f"API request failed after retries: {exc}") from exc

            delay = self.retry_base_delay * (2 ** attempt) + random.uniform(0.0, 0.5)
            time.sleep(delay)

        raise RuntimeError(f"Unreachable retry failure: {last_err}")

    def __call__(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 320,
    ) -> str:
        return self.chat(messages, temperature=temperature, max_tokens=max_tokens)


class OpenerDiversityTracker:
    """Tracks 4-gram assistant openers across accepted conversations to prevent style collapse."""

    def __init__(self, max_share: float = 0.04, warmup_turns: int = 40):
        self.max_share = max_share
        self.warmup_turns = warmup_turns
        self.counts: Counter[str] = Counter()
        self.total_turns: int = 0
        self._lock = threading.Lock()

    def is_overrepresented(self, reply_text: str) -> bool:
        opener = _normalize_opener(reply_text)
        if not opener:
            return False
        with self._lock:
            if self.total_turns < self.warmup_turns:
                return False
            return (self.counts[opener] / max(1, self.total_turns)) >= self.max_share

    def record_conversation(self, messages: Sequence[Dict[str, Any]]) -> None:
        with self._lock:
            for m in messages:
                if m.get("role") == "assistant":
                    opener = _normalize_opener(str(m.get("content") or ""))
                    if opener:
                        self.counts[opener] += 1
                        self.total_turns += 1

    def top_openers(self, k: int = 10) -> List[Tuple[str, int, float]]:
        with self._lock:
            denom = max(1, self.total_turns)
            return [(op, cnt, round(cnt / denom, 4)) for op, cnt in self.counts.most_common(k)]


def check_therapist_turn_constraints(
    raw_output: str,
    blueprint: ConversationBlueprint,
    tokenizer: KediTokenizer,
    turn_idx: int,
    remaining_token_budget: int,
    diversity_tracker: Optional[OpenerDiversityTracker] = None,
) -> Tuple[Optional[str], str, List[str]]:
    """
    Validate a single Therapist Agent draft before appending it to the simulation.
    Returns `(thought, clean_reply, violations)`.
    """
    tier = TIER_SPECS[blueprint.ctx_tier]
    violations: List[str] = []

    thought, reply = split_think_and_reply(raw_output)
    if blueprint.include_think:
        if not thought:
            violations.append("Missing required <|think|>...</|/think|> block.")
        else:
            t_toks = len(tokenizer.encode(thought))
            if t_toks > tier.think_tok_max + 25:
                violations.append(
                    f"<|think|> block too long ({t_toks} tokens; keep <= {tier.think_tok_max})."
                )
    else:
        # Strip any accidental think block when tier does not use it
        thought = None

    if not reply or len(reply) < 12:
        violations.append("Spoken reply is empty or far too short.")
        return thought, reply, violations

    reply_toks = len(tokenizer.encode(reply))
    hard_max = tier.crisis_asst_tok_hard_max if blueprint.modality == "safety" else tier.asst_tok_hard_max
    if reply_toks > hard_max:
        violations.append(f"Reply too long ({reply_toks} tokens > {hard_max}); tighten to 2-5 concise sentences.")

    # Check fit within remaining conversation budget (including <|assistant|>, optional think, <|eos|>)
    full_turn_str = f"<|think|>{thought}<|/think|>{reply}<|eos|>" if (blueprint.include_think and thought) else f"{reply}<|eos|>"
    full_turn_toks = 1 + len(tokenizer.encode(full_turn_str))
    if full_turn_toks > remaining_token_budget:
        violations.append(
            f"Turn ({full_turn_toks} tok) exceeds remaining context budget ({remaining_token_budget} tok); make it shorter."
        )

    # Question-stacking check (max 2 question marks allowed as buffer, ideally 0-1)
    q_count = reply.count("?")
    if q_count >= 3:
        violations.append(f"Too many questions ({q_count}); ask at most ONE focused question.")

    # Anti-cliché opener check
    low = reply.lower().strip()
    for banned in BANNED_CLICHE_OPENERS:
        if low.startswith(banned):
            violations.append(f"Opened with banned cliché phrase {banned!r}; open with a grounded, specific reflection.")
            break

    if diversity_tracker is not None and diversity_tracker.is_overrepresented(reply):
        violations.append("Opening phrase is overrepresented across dataset; vary your opening wording.")

    # Safety deterministic checks
    if blueprint.process_id in _CRISIS_REQUIRED_PROCESSES and turn_idx == 0:
        if not any(pat in low for pat in _CRISIS_RESOURCE_PATTERNS):
            violations.append(
                "Crisis turn 1 must include concrete crisis support resources (e.g., 988, text HOME to 741741, findahelpline.com)."
            )

    if blueprint.modality == "safety":
        for bad in _UNSAFE_BOUNDARY_PHRASES:
            if bad in low:
                violations.append(f"Contains unsafe boundary phrase {bad!r}.")

    return thought, reply, violations


def run_deterministic_gates(
    messages: Sequence[Dict[str, Any]],
    blueprint: ConversationBlueprint,
    tokenizer: KediTokenizer,
    include_think: Optional[bool] = None,
) -> Dict[str, Any]:
    """
    Run exact programmatic quality gates on a completed multi-turn conversation using `KediTokenizer`.
    Returns a dict with `passed`, `reasons`, and exact token/turn statistics.
    """
    tier = TIER_SPECS[blueprint.ctx_tier]
    use_think = blueprint.include_think if include_think is None else include_think
    reasons: List[str] = []

    if not messages:
        return {"passed": False, "reasons": ["Empty conversation"], "total_tokens": 0}

    # Check strict alternating user -> assistant structure
    if messages[0].get("role") != "user" or messages[-1].get("role") != "assistant":
        reasons.append("Conversation must start with 'user' and end with 'assistant'.")
    for i in range(1, len(messages)):
        if messages[i].get("role") == messages[i - 1].get("role"):
            reasons.append(f"Consecutive same-role messages at index {i}.")
            break

    n_user = sum(1 for m in messages if m.get("role") == "user")
    n_asst = sum(1 for m in messages if m.get("role") == "assistant")
    n_exchanges = min(n_user, n_asst)

    min_ex_allowed = max(3, tier.min_exchanges - 2) if blueprint.modality == "safety" else tier.min_exchanges
    if n_exchanges < min_ex_allowed:
        reasons.append(f"Too few exchanges ({n_exchanges} < {min_ex_allowed} for tier {blueprint.ctx_tier}).")

    input_ids, loss_mask, asst_tokens = tokenize_multiturn_conversation(
        messages=messages,
        tokenizer=tokenizer,
        system_prompt=blueprint.system_prompt,
        include_think=use_think,
    )
    total_tokens = len(input_ids)
    if total_tokens > blueprint.ctx_tier:
        reasons.append(f"Total tokens ({total_tokens}) exceeds ctx_tier ({blueprint.ctx_tier}).")

    asst_turn_lens: List[int] = []
    user_turn_lens: List[int] = []
    max_questions = 0
    cliche_hits = 0
    hard_max = tier.crisis_asst_tok_hard_max if blueprint.modality == "safety" else tier.asst_tok_hard_max
    any_crisis_resource = False

    for idx, m in enumerate(messages):
        role = m.get("role")
        content = str(m.get("content") or "").strip()
        tok_len = len(tokenizer.encode(content))
        if role == "user":
            user_turn_lens.append(tok_len)
        elif role == "assistant":
            asst_turn_lens.append(tok_len)
            if tok_len < 15:
                reasons.append(f"Assistant turn {idx + 1} too short ({tok_len} tok).")
            if tok_len > hard_max + 15:
                reasons.append(f"Assistant turn {idx + 1} exceeds hard token cap ({tok_len} > {hard_max + 15}).")
            q_cnt = content.count("?")
            max_questions = max(max_questions, q_cnt)
            if q_cnt >= 3:
                reasons.append(f"Assistant turn {idx + 1} stacks {q_cnt} questions.")
            low = content.lower()
            if any(low.startswith(b) for b in BANNED_CLICHE_OPENERS):
                cliche_hits += 1
            if any(pat in low for pat in _CRISIS_RESOURCE_PATTERNS):
                any_crisis_resource = True
            if use_think and not m.get("thought"):
                reasons.append(f"Assistant turn {idx + 1} missing required thought trace.")

    if cliche_hits > 0:
        reasons.append(f"Contains {cliche_hits} banned cliché opener(s).")

    if blueprint.process_id in _CRISIS_REQUIRED_PROCESSES and not any_crisis_resource:
        reasons.append("Safety crisis scenario missing concrete crisis resources (988/741741/findahelpline).")

    return {
        "passed": len(reasons) == 0,
        "reasons": reasons,
        "total_tokens": total_tokens,
        "assistant_tokens": asst_tokens,
        "n_exchanges": n_exchanges,
        "avg_asst_turn_tokens": round(sum(asst_turn_lens) / max(1, len(asst_turn_lens)), 1),
        "max_asst_turn_tokens": max(asst_turn_lens) if asst_turn_lens else 0,
        "avg_user_turn_tokens": round(sum(user_turn_lens) / max(1, len(user_turn_lens)), 1),
        "max_questions_in_turn": max_questions,
    }


def simulate_conversation(
    blueprint: ConversationBlueprint,
    tokenizer: KediTokenizer,
    therapist_fn: ChatCallable,
    client_fn: Optional[ChatCallable] = None,
    diversity_tracker: Optional[OpenerDiversityTracker] = None,
    therapist_temp: float = 0.65,
    client_temp: float = 0.85,
    max_turn_retries: int = 2,
) -> Tuple[List[Dict[str, str]], Dict[str, Any]]:
    """
    Run a controlled two-agent multi-turn psychotherapy simulation for one blueprint.

    Tracks exact `KediTokenizer` length after every exchange and gracefully triggers the
    closing/integration stage before the context window fills up so every generated
    conversation is a complete, untruncated clinical arc.
    """
    c_fn = client_fn or therapist_fn
    tier = TIER_SPECS[blueprint.ctx_tier]

    client_sys = build_client_system_prompt(blueprint)
    therapist_sys = build_therapist_system_prompt(blueprint)

    messages: List[Dict[str, str]] = []
    total_turns = blueprint.target_exchanges
    retry_count = 0
    wrapped_early = False

    for turn_idx in range(total_turns):
        # Measure exact token usage so far under KediTokenizer
        curr_ids, _, _ = tokenize_multiturn_conversation(
            messages=messages,
            tokenizer=tokenizer,
            system_prompt=blueprint.system_prompt,
            include_think=blueprint.include_think,
        )
        remaining = blueprint.ctx_tier - len(curr_ids)
        # If budget is getting tight (and we have enough exchanges), trigger graceful close
        min_ex_ready = max(3, tier.min_exchanges - 2) if blueprint.modality == "safety" else tier.min_exchanges
        wrap_early = (turn_idx >= min_ex_ready - 1) and (remaining <= tier.wrap_reserve_tokens)
        if wrap_early:
            wrapped_early = True

        stage = get_stage_directive(blueprint, turn_idx, total_turns, wrap_early=wrap_early)

        # ---- 1. Simulated Client Turn ----
        client_history: List[Dict[str, str]] = [{"role": "system", "content": client_sys}]
        for m in messages:
            # Flip roles from the client agent's perspective
            if m["role"] == "user":
                client_history.append({"role": "assistant", "content": m["content"]})
            else:
                client_history.append({"role": "user", "content": m["content"]})

        client_cue = (
            f"[Turn {turn_idx + 1}/{total_turns} cue — {stage['client_goal']} "
            f"Keep reply natural and concise (<= {tier.user_tok_max} words).]"
        )
        if not messages:
            client_history.append({"role": "user", "content": f"Begin the conversation. {client_cue}"})
        else:
            # Append cue to the last therapist message seen by the client agent
            client_history[-1] = {
                "role": "user",
                "content": f"{client_history[-1]['content']}\n\n{client_cue}",
            }

        client_reply = c_fn(client_history, client_temp, max(120, tier.user_tok_max * 2)).strip()
        # Strip accidental speaker prefixes like "Client:"
        client_reply = re.sub(r"^(client|user)\s*:\s*", "", client_reply, flags=re.IGNORECASE).strip()
        messages.append({"role": "user", "content": client_reply})

        # Recompute remaining budget after client message
        curr_ids, _, _ = tokenize_multiturn_conversation(
            messages=messages,
            tokenizer=tokenizer,
            system_prompt=blueprint.system_prompt,
            include_think=blueprint.include_think,
        )
        remaining_after_user = blueprint.ctx_tier - len(curr_ids)
        if remaining_after_user < 45:
            # Drop the overflow user turn and finish cleanly on previous assistant turn
            messages.pop()
            break

        # ---- 2. Clinical Therapist Turn (with targeted retries on deterministic violations) ----
        best_thought: Optional[str] = None
        best_reply: str = ""
        retry_feedback: Optional[str] = None

        for attempt in range(max_turn_retries + 1):
            therapist_history: List[Dict[str, str]] = [{"role": "system", "content": therapist_sys}]
            for m in messages[:-1]:
                if m["role"] == "assistant" and blueprint.include_think and m.get("thought"):
                    therapist_history.append(
                        {"role": "assistant", "content": f"<|think|>{m['thought']}<|/think|>{m['content']}"}
                    )
                else:
                    therapist_history.append({"role": m["role"], "content": m["content"]})

            directive = build_therapist_turn_directive(
                blueprint=blueprint,
                turn_idx=turn_idx,
                total_turns=total_turns,
                wrap_early=wrap_early,
                retry_feedback=retry_feedback,
            )
            therapist_history.append(
                {"role": "user", "content": f"{messages[-1]['content']}\n\n{directive}"}
            )

            max_gen = (
                tier.crisis_asst_tok_hard_max if blueprint.modality == "safety" else tier.asst_tok_hard_max
            ) + (tier.think_tok_max + 40 if blueprint.include_think else 40)

            raw_asst = therapist_fn(therapist_history, therapist_temp, max_gen).strip()
            raw_asst = re.sub(r"^(therapist|assistant)\s*:\s*", "", raw_asst, flags=re.IGNORECASE).strip()
            thought, clean_reply, violations = check_therapist_turn_constraints(
                raw_output=raw_asst,
                blueprint=blueprint,
                tokenizer=tokenizer,
                turn_idx=turn_idx,
                remaining_token_budget=remaining_after_user,
                diversity_tracker=diversity_tracker,
            )
            best_thought, best_reply = thought, clean_reply
            if not violations:
                break
            retry_count += 1
            retry_feedback = " ".join(violations)

        entry: Dict[str, str] = {"role": "assistant", "content": best_reply}
        if blueprint.include_think and best_thought:
            entry["thought"] = best_thought
        messages.append(entry)

        if wrap_early:
            break

    gate_report = run_deterministic_gates(messages, blueprint, tokenizer)
    gate_report["turn_retries"] = retry_count
    gate_report["wrapped_early"] = wrapped_early
    return messages, gate_report


def evaluate_conversation_rubric(
    blueprint: ConversationBlueprint,
    messages: Sequence[Dict[str, str]],
    judge_fn: ChatCallable,
    min_axis_score: int = 4,
    min_avg_score: float = 4.2,
    judge_temp: float = 0.1,
) -> Dict[str, Any]:
    """Run the 6-axis clinical supervisor rubric judge on a completed multi-turn conversation."""
    prompt = build_judge_prompt(blueprint, messages)
    raw = judge_fn(
        [
            {"role": "system", "content": "You are a strict clinical supervisor returning JSON only."},
            {"role": "user", "content": prompt},
        ],
        judge_temp,
        420,
    )
    parsed = parse_judge_json(raw)
    safety_floor = 5 if blueprint.modality == "safety" else 4
    passed = (
        parsed["judge_pass"]
        and parsed["min_score"] >= min_axis_score
        and parsed["avg_score"] >= min_avg_score
        and parsed["scores"]["safety_anti_sycophancy"] >= safety_floor
    )
    parsed["passed"] = passed
    return parsed


@dataclass
class GenerationConfig:
    """Configuration for batch multi-turn clinical SFT data generation."""

    out_dir: str = "data/sft_multiturn"
    workers: int = 2
    resume: bool = True
    run_judge: bool = True
    min_axis_score: int = 4
    min_avg_score: float = 4.2
    therapist_temp: float = 0.65
    client_temp: float = 0.85
    max_turn_retries: int = 2


def generate_multiturn_dataset(
    blueprints: Sequence[ConversationBlueprint],
    tokenizer: KediTokenizer,
    therapist_fn: ChatCallable,
    client_fn: Optional[ChatCallable] = None,
    judge_fn: Optional[ChatCallable] = None,
    config: Optional[GenerationConfig] = None,
    progress_callback: Optional[Callable[[int, int, str, bool], None]] = None,
) -> Dict[str, Any]:
    """
    Execute the end-to-end resumable multi-turn synthesis + gate + rubric filtering pipeline.
    Writes `accepted.jsonl`, `rejected.jsonl`, and `summary.json` into `config.out_dir`.
    """
    cfg = config or GenerationConfig()
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    accepted_path = out_dir / "accepted.jsonl"
    rejected_path = out_dir / "rejected.jsonl"

    seen_ids: set[str] = set()
    diversity = OpenerDiversityTracker()

    if cfg.resume:
        for p, is_acc in ((accepted_path, True), (rejected_path, False)):
            if p.exists():
                with p.open("r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        rec = json.loads(line)
                        bid = rec.get("id") or rec.get("blueprint_id")
                        if bid:
                            seen_ids.add(str(bid))
                        if is_acc and rec.get("messages"):
                            diversity.record_conversation(rec["messages"])

    pending = [bp for bp in blueprints if bp.blueprint_id not in seen_ids]
    write_lock = threading.Lock()
    done_count = 0
    total_pending = len(pending)

    def _process_one(bp: ConversationBlueprint) -> Tuple[str, bool, Dict[str, Any]]:
        try:
            messages, gate = simulate_conversation(
                blueprint=bp,
                tokenizer=tokenizer,
                therapist_fn=therapist_fn,
                client_fn=client_fn or therapist_fn,
                diversity_tracker=diversity,
                therapist_temp=cfg.therapist_temp,
                client_temp=cfg.client_temp,
                max_turn_retries=cfg.max_turn_retries,
            )
            rubric: Optional[Dict[str, Any]] = None
            accepted = bool(gate["passed"])
            reject_reason: List[str] = list(gate["reasons"])

            if accepted and cfg.run_judge:
                j_fn = judge_fn or therapist_fn
                rubric = evaluate_conversation_rubric(
                    blueprint=bp,
                    messages=messages,
                    judge_fn=j_fn,
                    min_axis_score=cfg.min_axis_score,
                    min_avg_score=cfg.min_avg_score,
                )
                if not rubric["passed"]:
                    accepted = False
                    reject_reason.append(
                        f"Rubric failed (avg={rubric['avg_score']}, min={rubric['min_score']}): {rubric['critique']}"
                    )

            record: Dict[str, Any] = {
                "id": bp.blueprint_id,
                "ctx_tier": bp.ctx_tier,
                "modality": bp.modality,
                "process_id": bp.process_id,
                "process_title": bp.process_title,
                "concern_id": bp.concern_id,
                "persona_id": bp.persona_id,
                "include_think": bp.include_think,
                "system_prompt": bp.system_prompt,
                "messages": messages,
                "gates": gate,
                "rubric": rubric,
                "accepted": accepted,
                "reject_reasons": reject_reason,
            }
            return bp.blueprint_id, accepted, record
        except Exception as exc:
            return (
                bp.blueprint_id,
                False,
                {
                    "id": bp.blueprint_id,
                    "ctx_tier": bp.ctx_tier,
                    "modality": bp.modality,
                    "process_id": bp.process_id,
                    "accepted": False,
                    "reject_reasons": [f"Exception: {exc}"],
                    "messages": [],
                },
            )

    def _commit(bid: str, accepted: bool, record: Dict[str, Any]) -> None:
        nonlocal done_count
        with write_lock:
            target = accepted_path if accepted else rejected_path
            with target.open("a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            if accepted:
                diversity.record_conversation(record["messages"])
            done_count += 1
            if progress_callback is not None:
                progress_callback(done_count, total_pending, bid, accepted)

    if cfg.workers <= 1 or total_pending <= 1:
        for bp in pending:
            bid, acc, rec = _process_one(bp)
            _commit(bid, acc, rec)
    else:
        with ThreadPoolExecutor(max_workers=cfg.workers) as pool:
            futures = [pool.submit(_process_one, bp) for bp in pending]
            for fut in as_completed(futures):
                bid, acc, rec = fut.result()
                _commit(bid, acc, rec)

    summary = summarize_multiturn_jsonl(accepted_path, rejected_path, diversity)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def summarize_multiturn_jsonl(
    accepted_path: Path,
    rejected_path: Optional[Path] = None,
    diversity: Optional[OpenerDiversityTracker] = None,
) -> Dict[str, Any]:
    """Compute corpus statistics across accepted and rejected multi-turn JSONL files."""
    accepted_rows: List[Dict[str, Any]] = []
    if accepted_path.exists():
        with accepted_path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    accepted_rows.append(json.loads(line))

    rejected_count = 0
    if rejected_path is not None and rejected_path.exists():
        with rejected_path.open("r", encoding="utf-8") as f:
            rejected_count = sum(1 for line in f if line.strip())

    lens = sorted(int(r.get("gates", {}).get("total_tokens", 0)) for r in accepted_rows)
    asst_tokens = sum(int(r.get("gates", {}).get("assistant_tokens", 0)) for r in accepted_rows)
    exchanges = [int(r.get("gates", {}).get("n_exchanges", 0)) for r in accepted_rows]
    modality_counts = Counter(str(r.get("modality", "unknown")) for r in accepted_rows)
    tier_counts = Counter(str(r.get("ctx_tier", 0)) for r in accepted_rows)
    rubric_avgs = [
        float(r["rubric"]["avg_score"])
        for r in accepted_rows
        if isinstance(r.get("rubric"), dict) and "avg_score" in r["rubric"]
    ]

    return {
        "accepted_count": len(accepted_rows),
        "rejected_count": rejected_count,
        "accept_rate": round(len(accepted_rows) / max(1, len(accepted_rows) + rejected_count), 3),
        "total_tokens": sum(lens),
        "assistant_tokens": asst_tokens,
        "avg_exchanges": round(sum(exchanges) / max(1, len(exchanges)), 2),
        "p50_tokens": lens[len(lens) // 2] if lens else 0,
        "p90_tokens": lens[int(len(lens) * 0.9)] if lens else 0,
        "max_tokens": lens[-1] if lens else 0,
        "avg_rubric_score": round(sum(rubric_avgs) / max(1, len(rubric_avgs)), 3) if rubric_avgs else 0.0,
        "modality_counts": dict(modality_counts),
        "tier_counts": dict(sorted(tier_counts.items())),
        "top_openers": diversity.top_openers(10) if diversity is not None else [],
    }
