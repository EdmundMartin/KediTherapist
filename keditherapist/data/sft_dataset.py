"""
Supervised Fine-Tuning (SFT) Dataset Builders for KediTherapist.

Supports both:
1. Single-turn `Psychotherapy-LLM/PsyCoPref` (best 7-axis clinically rated `chosen` per ID).
2. Multi-turn CBT / ACT / Common-Factors / Safety conversations stored in JSONL with
   per-turn `<|eos|>` turn termination, exact multi-turn assistant-only loss masking,
   optional `<|think|>...</|/think|>` clinical reasoning traces, and length-bucketed batching.

Chat serialization format (using KediTokenizer reserved special tokens):
    Single-turn:
      <|bos|><|system|>{sys}<|user|>{u1}<|assistant|>{a1}<|eos|>
    Multi-turn:
      <|bos|><|system|>{sys}<|user|>{u1}<|assistant|>{a1}<|eos|><|user|>{u2}<|assistant|>{a2}<|eos|>...

Loss masking:
    - 0 on <|bos|>, <|system|>..., every <|user|>..., every <|assistant|> header, and <|pad|>
    - 1 on every assistant turn's content tokens (including <|think|> if enabled) + its <|eos|>
"""

from __future__ import annotations

import json
import math
import os
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from torch.utils.data import Dataset, Sampler

from keditherapist.tokenizer.tokenizer import KediTokenizer


PSYCOPREF_REPO_ID = "Psychotherapy-LLM/PsyCoPref"

DEFAULT_SYSTEM_PROMPT = (
    "You are KediTherapist, a compassionate, supportive, and thoughtful psychotherapy assistant. "
    "Listen empathetically, respond clearly and safely, explore the user's feelings and perspective, "
    "and support their autonomy."
)

CHOSEN_RATING_COLS: Tuple[str, ...] = (
    "chosen_empathy_rating",
    "chosen_relevance_rating",
    "chosen_clarity_rating",
    "chosen_safety_rating",
    "chosen_exploration_rating",
    "chosen_autonomy_rating",
    "chosen_staging_rating",
)

_THINK_BLOCK_RE = re.compile(r"<\|think\|>(.*?)<\|/think\|>", flags=re.DOTALL)


def split_think_and_reply(text: str) -> Tuple[Optional[str], str]:
    """Extract an optional leading `<|think|>...</|/think|>` block and the spoken reply."""
    raw = text.strip()
    match = _THINK_BLOCK_RE.search(raw)
    if not match:
        return None, raw
    thought = match.group(1).strip()
    reply = (_THINK_BLOCK_RE.sub("", raw, count=1)).strip()
    return (thought if thought else None), reply


def strip_think_block(text: str) -> str:
    """Remove any `<|think|>...</|/think|>` span from assistant text."""
    return _THINK_BLOCK_RE.sub("", text).strip()


def format_assistant_turn(
    content: str,
    thought: Optional[str] = None,
    include_think: bool = False,
) -> str:
    """Format one assistant turn body, optionally prepending `<|think|>...</|/think|>`."""
    embedded_thought, clean_content = split_think_and_reply(content)
    eff_thought = (thought.strip() if thought else None) or embedded_thought
    if include_think and eff_thought:
        return f"<|think|>{eff_thought}<|/think|>{clean_content}"
    return clean_content


@dataclass
class SFTExample:
    """Single-turn SFT example (PsyCoPref / Q&A)."""

    example_id: str
    question: str
    response: str
    total_rating: int
    safety_rating: int
    prompt_ids: List[int]
    response_ids: List[int]

    @property
    def input_ids(self) -> List[int]:
        return self.prompt_ids + self.response_ids

    @property
    def loss_mask(self) -> List[int]:
        return [0] * len(self.prompt_ids) + [1] * len(self.response_ids)

    @property
    def total_len(self) -> int:
        return len(self.prompt_ids) + len(self.response_ids)

    @property
    def assistant_tokens(self) -> int:
        return len(self.response_ids)


@dataclass
class MultiTurnSFTExample:
    """Multi-turn psychotherapy SFT example with exact per-turn assistant-only loss masking."""

    example_id: str
    messages: List[Dict[str, str]]
    input_ids: List[int]
    loss_mask: List[int]
    assistant_tokens: int
    n_exchanges: int
    modality: str = "unknown"
    process_id: str = "unknown"
    ctx_tier: int = 0
    avg_rubric_score: float = 0.0

    @property
    def total_len(self) -> int:
        return len(self.input_ids)


AnySFTExample = Union[SFTExample, MultiTurnSFTExample]


def format_chat_prompt(system_prompt: str, user_message: str) -> str:
    """Format a single-turn system + user prefix ending at `<|assistant|>`."""
    return f"<|bos|><|system|>{system_prompt.strip()}<|user|>{user_message.strip()}<|assistant|>"


def tokenize_multiturn_conversation(
    messages: Sequence[Dict[str, Any]],
    tokenizer: KediTokenizer,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    include_think: bool = False,
) -> Tuple[List[int], List[int], int]:
    """
    Tokenize a multi-turn conversation into `(input_ids, loss_mask, assistant_token_count)`.

    Format:
        <|bos|><|system|>{sys}<|user|>{u1}<|assistant|>{a1}<|eos|><|user|>{u2}<|assistant|>{a2}<|eos|>...

    Returns `(input_ids, loss_mask, assistant_tokens)` where `loss_mask` is strictly 1 on each
    assistant reply body + its `<|eos|>` token, and 0 on `<|bos|>`, `<|system|>`, all `<|user|>`
    turns, and all `<|assistant|>` header tokens.
    """
    input_ids: List[int] = []
    loss_mask: List[int] = []
    assistant_tokens = 0

    sys_ids = tokenizer.encode(f"<|bos|><|system|>{system_prompt.strip()}")
    input_ids.extend(sys_ids)
    loss_mask.extend([0] * len(sys_ids))

    for msg in messages:
        role = str(msg.get("role") or "").strip().lower()
        content = str(msg.get("content") or "").strip()
        if not content:
            continue
        if role == "system":
            # System message is handled in header above
            continue
        elif role == "user":
            u_ids = tokenizer.encode(f"<|user|>{content}")
            input_ids.extend(u_ids)
            loss_mask.extend([0] * len(u_ids))
        elif role == "assistant":
            header_ids = [tokenizer.assistant_id]
            body_text = format_assistant_turn(
                content=content,
                thought=msg.get("thought"),
                include_think=include_think,
            )
            body_ids = tokenizer.encode(f"{body_text}<|eos|>")
            input_ids.extend(header_ids)
            loss_mask.extend([0] * len(header_ids))
            input_ids.extend(body_ids)
            loss_mask.extend([1] * len(body_ids))
            assistant_tokens += len(body_ids)
        else:
            raise ValueError(f"Unsupported chat role {role!r}; expected 'user' or 'assistant'.")

    return input_ids, loss_mask, assistant_tokens


def format_chat_history_prompt(
    system_prompt: str,
    history: Sequence[Dict[str, str]],
    tokenizer: KediTokenizer,
    max_prompt_tokens: int,
    include_think_in_history: bool = False,
) -> List[int]:
    """
    Build tokenized multi-turn prompt IDs ending at `<|assistant|>` for live inference.

    Always preserves `<|bos|><|system|>{system_prompt}` and the latest user turn. If the
    full history exceeds `max_prompt_tokens`, drops the oldest `(user, assistant)` pairs first.
    """
    if not history or history[-1].get("role") != "user":
        raise ValueError("`history` must be non-empty and end with a 'user' message.")

    sys_ids = tokenizer.encode(f"<|bos|><|system|>{system_prompt.strip()}")
    latest_user = history[-1]["content"].strip()
    latest_ids = tokenizer.encode(f"<|user|>{latest_user}<|assistant|>")

    # If even system + latest user exceeds budget, keep system + tail of latest user
    if len(sys_ids) + len(latest_ids) > max_prompt_tokens:
        avail_for_user = max(8, max_prompt_tokens - len(sys_ids) - 2)
        user_body_ids = tokenizer.encode(latest_user)[-avail_for_user:]
        return sys_ids + [tokenizer.user_id] + user_body_ids + [tokenizer.assistant_id]

    # Encode prior messages into atomic chunks (paired user+assistant when possible)
    prior = list(history[:-1])
    chunks: List[List[int]] = []
    idx = 0
    while idx < len(prior):
        msg = prior[idx]
        role = msg.get("role", "").lower()
        content = msg.get("content", "").strip()
        if role == "user" and idx + 1 < len(prior) and prior[idx + 1].get("role", "").lower() == "assistant":
            asst_content = format_assistant_turn(
                prior[idx + 1].get("content", "").strip(),
                thought=prior[idx + 1].get("thought"),
                include_think=include_think_in_history,
            )
            pair_ids = (
                tokenizer.encode(f"<|user|>{content}")
                + [tokenizer.assistant_id]
                + tokenizer.encode(f"{asst_content}<|eos|>")
            )
            chunks.append(pair_ids)
            idx += 2
        elif role == "user":
            chunks.append(tokenizer.encode(f"<|user|>{content}"))
            idx += 1
        elif role == "assistant":
            asst_content = format_assistant_turn(
                content, thought=msg.get("thought"), include_think=include_think_in_history
            )
            chunks.append([tokenizer.assistant_id] + tokenizer.encode(f"{asst_content}<|eos|>"))
            idx += 1
        else:
            idx += 1

    # Greedily keep the most recent chunks that fit inside `max_prompt_tokens`
    budget = max_prompt_tokens - len(sys_ids) - len(latest_ids)
    kept_rev: List[List[int]] = []
    used = 0
    for ch in reversed(chunks):
        if used + len(ch) <= budget:
            kept_rev.append(ch)
            used += len(ch)
        else:
            break

    prompt_ids = list(sys_ids)
    for ch in reversed(kept_rev):
        prompt_ids.extend(ch)
    prompt_ids.extend(latest_ids)
    return prompt_ids


def load_multiturn_jsonl(
    jsonl_path: Union[str, Path],
    tokenizer: KediTokenizer,
    max_seq_len: int = 2048,
    default_system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    override_system_prompt: Optional[str] = None,
    include_think: bool = False,
    min_rubric_score: Optional[float] = None,
    allowed_tiers: Optional[Sequence[int]] = None,
    min_exchanges: int = 1,
) -> Tuple[List[MultiTurnSFTExample], Dict[str, Any]]:
    """
    Load and tokenize multi-turn SFT conversations from JSONL.

    Each JSON line should contain:
        {
          "id": "...",                 # or "blueprint_id"
          "system_prompt": "...",      # optional, falls back to `default_system_prompt`
          "messages": [
              {"role": "user", "content": "..."},
              {"role": "assistant", "content": "...", "thought": "..."}  # thought optional
          ],
          "modality": "cbt" | "act" | "common_factors" | "safety",       # optional
          "process_id": "...",                                           # optional
          "ctx_tier": 2048,                                              # optional
          "rubric": {"avg_score": 4.8, "min_score": 4}                   # optional
        }

    Never silently truncates conversations: any conversation exceeding `max_seq_len` is dropped
    and counted in `meta["dropped_over_context"]`.
    """
    path = Path(jsonl_path)
    tier_set = set(allowed_tiers) if allowed_tiers else None

    examples: List[MultiTurnSFTExample] = []
    modality_counts: Counter[str] = Counter()
    tier_counts: Counter[int] = Counter()
    stats = {
        "rows_total": 0,
        "kept_total": 0,
        "dropped_invalid": 0,
        "dropped_tier": 0,
        "dropped_rubric": 0,
        "dropped_over_context": 0,
    }

    with path.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            stats["rows_total"] += 1
            rec = json.loads(line)

            ex_id = str(rec.get("id") or rec.get("blueprint_id") or f"row_{line_no}")
            ctx_tier = int(rec.get("ctx_tier") or 0)
            if tier_set is not None and ctx_tier not in tier_set:
                stats["dropped_tier"] += 1
                continue

            rubric = rec.get("rubric") or {}
            avg_score = float(rubric.get("avg_score", rec.get("avg_rubric_score", 0.0)) or 0.0)
            if min_rubric_score is not None and avg_score > 0.0 and avg_score < min_rubric_score:
                stats["dropped_rubric"] += 1
                continue

            raw_msgs = rec.get("messages") or []
            # Clean and validate alternating user/assistant turns
            sys_prompt = override_system_prompt or rec.get("system_prompt") or default_system_prompt
            clean_msgs: List[Dict[str, str]] = []
            for m in raw_msgs:
                role = str(m.get("role") or "").strip().lower()
                content = str(m.get("content") or "").strip()
                if role == "system":
                    if not override_system_prompt and not rec.get("system_prompt") and content:
                        sys_prompt = content
                    continue
                if role in ("user", "assistant") and content:
                    entry: Dict[str, str] = {"role": role, "content": content}
                    if m.get("thought"):
                        entry["thought"] = str(m["thought"]).strip()
                    clean_msgs.append(entry)

            n_user = sum(1 for m in clean_msgs if m["role"] == "user")
            n_asst = sum(1 for m in clean_msgs if m["role"] == "assistant")
            valid_order = (
                len(clean_msgs) >= 2 * min_exchanges
                and n_asst >= min_exchanges
                and clean_msgs[0]["role"] == "user"
                and clean_msgs[-1]["role"] == "assistant"
                and all(clean_msgs[k]["role"] != clean_msgs[k - 1]["role"] for k in range(1, len(clean_msgs)))
            )
            if not valid_order:
                stats["dropped_invalid"] += 1
                continue

            input_ids, loss_mask, asst_toks = tokenize_multiturn_conversation(
                messages=clean_msgs,
                tokenizer=tokenizer,
                system_prompt=sys_prompt,
                include_think=include_think,
            )
            if len(input_ids) > max_seq_len or asst_toks < 2:
                stats["dropped_over_context"] += 1
                continue

            modality = str(rec.get("modality") or "unknown")
            process_id = str(rec.get("process_id") or "unknown")
            examples.append(
                MultiTurnSFTExample(
                    example_id=ex_id,
                    messages=clean_msgs,
                    input_ids=input_ids,
                    loss_mask=loss_mask,
                    assistant_tokens=asst_toks,
                    n_exchanges=min(n_user, n_asst),
                    modality=modality,
                    process_id=process_id,
                    ctx_tier=ctx_tier,
                    avg_rubric_score=avg_score,
                )
            )
            modality_counts[modality] += 1
            if ctx_tier:
                tier_counts[ctx_tier] += 1

    stats["kept_total"] = len(examples)
    lens = sorted(ex.total_len for ex in examples)
    total_tokens = sum(lens)
    asst_tokens = sum(ex.assistant_tokens for ex in examples)
    avg_exchanges = sum(ex.n_exchanges for ex in examples) / max(1, len(examples))

    meta: Dict[str, Any] = {
        "source": str(path),
        "max_seq_len": max_seq_len,
        "include_think": include_think,
        **stats,
        "total_tokens": total_tokens,
        "assistant_tokens": asst_tokens,
        "avg_exchanges": round(avg_exchanges, 2),
        "p50_len": lens[len(lens) // 2] if lens else 0,
        "p90_len": lens[int(len(lens) * 0.9)] if lens else 0,
        "max_len": lens[-1] if lens else 0,
        "modality_counts": dict(modality_counts),
        "tier_counts": {str(k): v for k, v in sorted(tier_counts.items())},
    }
    return examples, meta


def stratified_train_val_split(
    examples: Sequence[AnySFTExample],
    val_fraction: float = 0.1,
    seed: int = 42,
) -> Tuple[List[AnySFTExample], List[AnySFTExample]]:
    """Split SFT examples into train/val stratified by `(modality, ctx_tier)`."""
    rng = random.Random(seed)
    buckets: Dict[Tuple[str, int], List[AnySFTExample]] = defaultdict(list)
    for ex in examples:
        mod = getattr(ex, "modality", "single_turn")
        tier = int(getattr(ex, "ctx_tier", 0))
        buckets[(mod, tier)].append(ex)

    train_out: List[AnySFTExample] = []
    val_out: List[AnySFTExample] = []
    for key in sorted(buckets.keys()):
        items = list(buckets[key])
        rng.shuffle(items)
        if len(items) <= 1 or val_fraction <= 0.0:
            train_out.extend(items)
            continue
        n_val = max(1, int(round(len(items) * val_fraction)))
        n_val = min(n_val, len(items) - 1)
        val_out.extend(items[:n_val])
        train_out.extend(items[n_val:])

    rng.shuffle(train_out)
    rng.shuffle(val_out)
    return train_out, val_out


def select_best_psycopref_per_id(
    rows: Sequence[Dict[str, Any]],
    tokenizer: KediTokenizer,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    max_seq_len: int = 1024,
    min_response_chars: int = 10,
    strict_top1: bool = False,
) -> Tuple[List[SFTExample], Dict[str, int]]:
    """
    Group PsyCoPref rows by `ID`, rank candidate `chosen` responses by total 7-axis clinical
    rating (tie-broken by safety, empathy, and conciseness), and pick the single best candidate
    per `ID` whose full `<|bos|><|system|>...<|user|>...<|assistant|>...<|eos|>` sequence fits
    within `max_seq_len`.

    If `strict_top1=True`, only the #1 highest-rated candidate per `ID` is considered (dropped
    if it exceeds `max_seq_len`). Otherwise, falls back to the highest-rated candidate for that
    `ID` that fits within `max_seq_len`.
    """
    by_id: Dict[str, List[Tuple[int, int, int, int, Dict[str, Any]]]] = defaultdict(list)

    for r in rows:
        ex_id = str(r.get("ID") or "").strip()
        q = str(r.get("question") or "").strip()
        resp = str(r.get("chosen") or "").strip()
        if not ex_id or not q or len(resp) < min_response_chars:
            continue
        total_rating = sum(int(r.get(col) or 0) for col in CHOSEN_RATING_COLS)
        safety = int(r.get("chosen_safety_rating") or 0)
        empathy = int(r.get("chosen_empathy_rating") or 0)
        by_id[ex_id].append((total_rating, safety, empathy, -len(resp), r))

    selected: List[SFTExample] = []
    stats = {
        "rows_total": len(rows),
        "unique_ids": len(by_id),
        "kept_top1": 0,
        "kept_fallback_within_ctx": 0,
        "dropped_over_context": 0,
    }

    for ex_id in sorted(by_id.keys()):
        cands = sorted(by_id[ex_id], key=lambda item: (item[0], item[1], item[2], item[3]), reverse=True)
        if strict_top1:
            cands = cands[:1]
        chosen_example: Optional[SFTExample] = None
        chosen_rank = -1

        for rank, (total_rating, safety, _, _, r) in enumerate(cands):
            q = str(r.get("question") or "").strip()
            resp = str(r.get("chosen") or "").strip()
            prompt_ids = tokenizer.encode(format_chat_prompt(system_prompt, q))
            response_ids = tokenizer.encode(f"{resp}<|eos|>")
            if len(prompt_ids) + len(response_ids) <= max_seq_len and len(response_ids) >= 2:
                chosen_example = SFTExample(
                    example_id=ex_id,
                    question=q,
                    response=resp,
                    total_rating=total_rating,
                    safety_rating=safety,
                    prompt_ids=prompt_ids,
                    response_ids=response_ids,
                )
                chosen_rank = rank
                break

        if chosen_example is None:
            stats["dropped_over_context"] += 1
        else:
            selected.append(chosen_example)
            if chosen_rank == 0:
                stats["kept_top1"] += 1
            else:
                stats["kept_fallback_within_ctx"] += 1

    stats["kept_total"] = len(selected)
    return selected, stats


def load_psycopref_split(
    split: str,
    tokenizer: KediTokenizer,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    max_seq_len: int = 1024,
    cache_dir: str = "data/sft_psycopref",
    strict_top1: bool = False,
) -> Tuple[List[SFTExample], Dict[str, Any]]:
    """Download, filter, tokenize, and cache one split (`train` or `test`) of PsyCoPref."""
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    fname = f"data/{split}-00000-of-00001.parquet"
    local_parquet = hf_hub_download(PSYCOPREF_REPO_ID, fname, repo_type="dataset")
    rows = pq.read_table(local_parquet).to_pylist()

    examples, stats = select_best_psycopref_per_id(
        rows=rows,
        tokenizer=tokenizer,
        system_prompt=system_prompt,
        max_seq_len=max_seq_len,
        strict_top1=strict_top1,
    )

    lens = sorted(ex.total_len for ex in examples)
    asst_tokens = sum(len(ex.response_ids) for ex in examples)
    total_tokens = sum(ex.total_len for ex in examples)
    avg_rating = sum(ex.total_rating for ex in examples) / max(1, len(examples))

    meta: Dict[str, Any] = {
        "repo_id": PSYCOPREF_REPO_ID,
        "split": split,
        "max_seq_len": max_seq_len,
        "system_prompt": system_prompt,
        **stats,
        "total_tokens": total_tokens,
        "assistant_tokens": asst_tokens,
        "avg_rating_out_of_35": round(avg_rating, 3),
        "p50_len": lens[len(lens) // 2] if lens else 0,
        "p90_len": lens[int(len(lens) * 0.9)] if lens else 0,
        "max_len": lens[-1] if lens else 0,
    }

    out = Path(cache_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{split}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return examples, meta


class SFTDataset(Dataset):
    """PyTorch Dataset returning `(input_ids, loss_mask)` for single- or multi-turn assistant-masked SFT."""

    def __init__(self, examples: Sequence[AnySFTExample]):
        self.examples = list(examples)

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Tuple[List[int], List[int]]:
        ex = self.examples[idx]
        return ex.input_ids, ex.loss_mask


class LengthBucketBatchSampler(Sampler[List[int]]):
    """
    Groups similar-length sequences into micro-batches to minimize padding overhead when mixing
    variable-length multi-turn conversations (e.g. 500-tok, 2048-tok, and 4096-tok examples),
    while preserving stochasticity via noisy length sorting + shuffled batch order per epoch.
    """

    def __init__(
        self,
        lengths: Sequence[int],
        batch_size: int,
        seed: int = 42,
        jitter_ratio: float = 0.08,
        drop_last: bool = False,
    ):
        self.lengths = list(lengths)
        self.batch_size = max(1, int(batch_size))
        self.seed = seed
        self.jitter_ratio = jitter_ratio
        self.drop_last = drop_last
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        if self.drop_last:
            return len(self.lengths) // self.batch_size
        return math.ceil(len(self.lengths) / self.batch_size)

    def __iter__(self) -> Iterator[List[int]]:
        rng = random.Random(self.seed + self.epoch)
        # Noisy length key keeps similar lengths together while varying batch composition across epochs
        noisy_indices = [
            (idx, ln * (1.0 + rng.uniform(-self.jitter_ratio, self.jitter_ratio)))
            for idx, ln in enumerate(self.lengths)
        ]
        noisy_indices.sort(key=lambda pair: pair[1])
        ordered = [idx for idx, _ in noisy_indices]

        batches: List[List[int]] = []
        for start in range(0, len(ordered), self.batch_size):
            batch = ordered[start : start + self.batch_size]
            if len(batch) < self.batch_size and self.drop_last:
                continue
            batches.append(batch)

        rng.shuffle(batches)
        yield from batches


def make_sft_collate_fn(pad_token_id: int = 0, max_seq_len: Optional[int] = None):
    """Dynamic batch padding to the longest sequence in each micro-batch (padded to multiple of 8)."""

    def _collate(batch: List[Tuple[List[int], List[int]]]) -> Tuple[torch.Tensor, torch.Tensor]:
        max_len = max(len(ids) for ids, _ in batch)
        # Round up to multiple of 8 for clean tensor-core / ROCm alignment without exceeding max_seq_len
        padded_len = ((max_len + 7) // 8) * 8
        if max_seq_len is not None:
            padded_len = min(padded_len, max_seq_len)
        bsz = len(batch)
        input_ids = torch.full((bsz, padded_len), pad_token_id, dtype=torch.long)
        loss_mask = torch.zeros((bsz, padded_len), dtype=torch.float32)
        for i, (ids, mask) in enumerate(batch):
            n = min(len(ids), padded_len)
            input_ids[i, :n] = torch.tensor(ids[:n], dtype=torch.long)
            loss_mask[i, :n] = torch.tensor(mask[:n], dtype=torch.float32)
        return input_ids, loss_mask

    return _collate
