"""
Zero-shot Log-Likelihood Benchmark Suite for KediTherapist.

Supported benchmarks (all scored via continuation log-likelihood for base models):
1. `blimp`           - BLiMP linguistic minimal pairs (nyu-mll/blimp, up to 67,000 items across 67 phenomena)
2. `sciq_psych`      - Psychology / neuroscience / behavioral subset of SciQ (allenai/sciq)
3. `sciq`            - Full SciQ science QA (allenai/sciq, 2,000 validation+test items)
4. `mmlu_hs_psych`   - MMLU High School Psychology (cais/mmlu, ~605 validation+test items)
5. `mmlu_prof_psych` - MMLU Professional Psychology (cais/mmlu, ~681 validation+test items)
6. `social_iqa`      - SocialIQA interpersonal & emotional commonsense (validation, 3-way MC)

Computes both discrete accuracy (`acc`, `acc_norm`) and smooth continuous early-signal metrics
(`gold_prob`, `margin`, `gold_bpb`) so progress is visible even on small (`pico`) models.
"""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from huggingface_hub import HfApi, hf_hub_download

from keditherapist.models.model import KediTherapistModel
from keditherapist.tokenizer.tokenizer import KediTokenizer


BENCHMARK_NAMES: List[str] = [
    "blimp",
    "sciq_psych",
    "sciq",
    "mmlu_hs_psych",
    "mmlu_prof_psych",
    "social_iqa",
    "hellaswag",
]

DEFAULT_BENCHMARKS: List[str] = [
    "blimp",
    "sciq_psych",
    "mmlu_hs_psych",
    "mmlu_prof_psych",
    "social_iqa",
]

_BLANK_RE = re.compile(r"_{2,}")

# Whole-word lexical matcher for extracting psychology, behavioral, and neuroscience items from SciQ.
_SCIQ_PSYCH_RE = re.compile(
    r"\b("
    r"psycholog\w*|psychiatr\w*|psychotherap\w*|therap\w*|counsel(?:ing|ling|or|lor)|"
    r"cognit\w*|percept\w*|memory|memories|hippocampus|amygdala|cerebral|cerebellum|cortex|prefrontal|"
    r"brain|brains|neuron\w*|synap\w*|neurotransmitt\w*|dopamine|serotonin|endorphin\w*|cortisol|oxytocin|"
    r"nervous system|central nervous|autonomic|sympathetic|parasympathetic|reflex(?:es)?|"
    r"emotion\w*|anxiety|anxious|depress\w*|stress(?:or|ors|ed|ful)?|trauma\w*|phobia\w*|addict\w*|"
    r"behavior\w*|behaviour\w*|conditioning|pavlov\w*|operant|reinforcement|habituation|imprinting|"
    r"social\w*|attachment|empathy|personality|consciousness|unconscious|subconscious|sleep|rem sleep|"
    r"circadian|sensory|stimulus|stimuli|perception|attention|motivation|instinct\w*|mental\w*|"
    r"schizophren\w*|bipolar|autis\w*|adhd|alzheimer\w*|dementia|hormone\w*|endocrine|pituitary|hypothalamus"
    r")\b",
    re.IGNORECASE,
)


def is_sciq_psychology_item(question: str, support: str = "", answer: str = "") -> bool:
    """Return True if a SciQ item pertains to psychology, neuroscience, cognition, or behavior."""
    combined = f"{question} {support} {answer}"
    return bool(_SCIQ_PSYCH_RE.search(combined))


@dataclass
class BenchmarkItem:
    """Unified multiple-choice / cloze / minimal-pair evaluation item."""
    benchmark: str
    item_id: str
    context: str              # Shared prompt prefix (empty string for full-sentence minimal pairs like BLiMP)
    choices: List[str]        # Candidate continuations (or full sentences if context == "")
    gold_idx: int             # Index of correct choice in `choices`
    category: str = ""


def _parse_qa_context(context: str) -> Tuple[str, str]:
    """Extract `(support, question)` from cached `Context: ...\nQuestion: ...\nAnswer:` strings."""
    text = context.strip()
    if text.endswith("\nAnswer:"):
        text = text[: -len("\nAnswer:")].strip()
    elif text.endswith("Answer:"):
        text = text[: -len("Answer:")].strip()

    support = ""
    question = text
    if "\nQuestion:" in text:
        pre, post = text.split("\nQuestion:", 1)
        support = pre[len("Context:") :].strip() if pre.startswith("Context:") else pre.strip()
        question = post.strip()
    elif text.startswith("Question:"):
        question = text[len("Question:") :].strip()
    return support, question


def apply_prompt_style(item: BenchmarkItem, prompt_style: str = "cloze") -> BenchmarkItem:
    """
    Format a BenchmarkItem for either:
    - `cloze` (recommended for base/small models):
        * BLiMP & HellaSwag: pure natural sentence / continuation scoring as-is
        * Items containing blanks (`___`): in-place blank substitution, conditioning on text before the blank
          and scoring `<choice><suffix>` so the model judges both fit and continuation coherence
        * Sentence stems (no trailing `?`): direct prose continuation with no `Question:/Answer:` wrapper
        * Interrogative items: natural prose continuation (`{support}\n\n{question} {choice}`) without labels
    - `qa`: ChonkyKedi-style `Context: ...\nQuestion: ...\nAnswer: <choice>` formatting.
    """
    if prompt_style == "qa" or item.benchmark in ("blimp", "hellaswag") or not item.context:
        return item
    if prompt_style != "cloze":
        raise ValueError(f"Unknown prompt_style '{prompt_style}'. Choose 'cloze' or 'qa'.")

    support, question = _parse_qa_context(item.context)
    match = _BLANK_RE.search(question)
    if match:
        q_pre = question[: match.start()].rstrip()
        q_post = question[match.end() :]
        prefix = f"{support}\n\n{q_pre}".strip() if support else q_pre
        cloze_choices: List[str] = []
        for ch in item.choices:
            c = ch.strip()
            needs_space = bool(prefix) and bool(c) and c[0] not in ".,;:!?)']\""
            sep = " " if needs_space else ""
            cloze_choices.append(f"{sep}{c}{q_post}")
        return BenchmarkItem(
            benchmark=item.benchmark,
            item_id=item.item_id,
            context=prefix,
            choices=cloze_choices,
            gold_idx=item.gold_idx,
            category=item.category,
        )

    prefix = f"{support}\n\n{question}".strip() if support else question
    cloze_choices = [" " + ch.strip() for ch in item.choices]
    return BenchmarkItem(
        benchmark=item.benchmark,
        item_id=item.item_id,
        context=prefix,
        choices=cloze_choices,
        gold_idx=item.gold_idx,
        category=item.category,
    )


class BenchmarkSuite:
    """Downloads, caches, and serves evaluation items for KediTherapist benchmarks."""

    def __init__(self, cache_dir: str = "data/benchmarks"):
        self.cache_dir = cache_dir
        os.makedirs(self.cache_dir, exist_ok=True)
        self.items: Dict[str, List[BenchmarkItem]] = {}

    def load_benchmarks(
        self,
        names: Optional[Sequence[str]] = None,
        max_per_benchmark: Optional[int] = None,
        full_blimp: bool = False,
    ) -> Dict[str, List[BenchmarkItem]]:
        target_names = list(names or DEFAULT_BENCHMARKS)
        for name in target_names:
            if name not in BENCHMARK_NAMES:
                raise ValueError(f"Unknown benchmark '{name}'. Choose from {BENCHMARK_NAMES}")
            self.items[name] = self.load_benchmark(
                name,
                max_items=max_per_benchmark,
                full_blimp=full_blimp,
            )
        return self.items

    def load_benchmark(
        self,
        name: str,
        max_items: Optional[int] = None,
        full_blimp: bool = False,
    ) -> List[BenchmarkItem]:
        cache_name = f"{name}_full.jsonl" if (name == "blimp" and full_blimp) else f"{name}.jsonl"
        cache_file = os.path.join(self.cache_dir, cache_name)
        if os.path.exists(cache_file):
            items: List[BenchmarkItem] = []
            with open(cache_file, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        items.append(BenchmarkItem(**json.loads(line)))
            if items:
                return items[:max_items] if max_items is not None else items

        print(f"[BenchmarkSuite] Downloading '{name}' from HuggingFace Hub...", flush=True)
        if name == "blimp":
            if full_blimp:
                items = self._download_blimp(max_items=10**9, n_files=10**6)
            else:
                items = self._download_blimp(max_items=1000, n_files=20)
        elif name == "sciq":
            items = self._download_sciq(psych_only=False)
        elif name == "sciq_psych":
            items = self._download_sciq(psych_only=True)
        elif name == "mmlu_hs_psych":
            items = self._download_mmlu_subject("high_school_psychology", benchmark_name=name)
        elif name == "mmlu_prof_psych":
            items = self._download_mmlu_subject("professional_psychology", benchmark_name=name)
        elif name == "social_iqa":
            items = self._download_social_iqa()
        elif name == "hellaswag":
            items = self._download_hellaswag()
        else:
            raise ValueError(f"Unknown benchmark: {name}")

        with open(cache_file, "w", encoding="utf-8") as f:
            for item in items:
                f.write(json.dumps(asdict(item), ensure_ascii=False) + "\n")
        print(f"[BenchmarkSuite] Cached {len(items):,} items for '{name}' -> {cache_file}", flush=True)

        return items[:max_items] if max_items is not None else items

    def _download_parquet_rows(
        self,
        repo_id: str,
        substrings: Sequence[str],
        max_rows: Optional[int] = None,
        revision: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        api = HfApi()
        files = api.list_repo_files(repo_id=repo_id, repo_type="dataset", revision=revision)
        parquet_files = sorted(f for f in files if f.endswith(".parquet"))
        if substrings:
            filtered = [
                f for f in parquet_files
                if any(s.lower() in f.lower() for s in substrings)
            ]
            if filtered:
                parquet_files = filtered

        rows: List[Dict[str, Any]] = []
        for pf in parquet_files:
            local_path = hf_hub_download(
                repo_id=repo_id,
                filename=pf,
                repo_type="dataset",
                revision=revision,
            )
            table = pq.read_table(local_path)
            rows.extend(table.to_pylist())
            if max_rows is not None and len(rows) >= max_rows:
                break
        return rows[:max_rows] if max_rows is not None else rows

    def _download_blimp(self, max_items: int = 1000, n_files: int = 20) -> List[BenchmarkItem]:
        """Download linguistic minimal pairs across BLiMP subtasks."""
        api = HfApi()
        files = api.list_repo_files(repo_id="nyu-mll/blimp", repo_type="dataset")
        parquet_files = sorted(f for f in files if f.endswith(".parquet"))
        step = max(1, len(parquet_files) // n_files)
        selected_files = parquet_files[::step][:n_files]
        per_file = max(10, max_items // max(1, len(selected_files))) if max_items < 10**8 else 10**9

        items: List[BenchmarkItem] = []
        for pf in selected_files:
            local_path = hf_hub_download(repo_id="nyu-mll/blimp", filename=pf, repo_type="dataset")
            rows = pq.read_table(local_path).to_pylist()[:per_file]
            for idx, r in enumerate(rows):
                good = str(r.get("sentence_good", "")).strip()
                bad = str(r.get("sentence_bad", "")).strip()
                cat = str(r.get("UID", r.get("field", "linguistics")))
                if good and bad:
                    items.append(
                        BenchmarkItem(
                            benchmark="blimp",
                            item_id=f"blimp_{cat}_{idx}",
                            context="",
                            choices=[good, bad],
                            gold_idx=0,
                            category=cat,
                        )
                    )
        return items[:max_items] if max_items < 10**8 else items

    def _download_sciq(self, psych_only: bool = False) -> List[BenchmarkItem]:
        rows = self._download_parquet_rows("allenai/sciq", ["validation", "test"])
        items: List[BenchmarkItem] = []
        bname = "sciq_psych" if psych_only else "sciq"
        for idx, r in enumerate(rows):
            q = str(r.get("question", "")).strip()
            support = str(r.get("support", "")).strip()
            correct = str(r.get("correct_answer", "")).strip()
            d1 = str(r.get("distractor1", "")).strip()
            d2 = str(r.get("distractor2", "")).strip()
            d3 = str(r.get("distractor3", "")).strip()
            if not q or not correct:
                continue
            if psych_only and not is_sciq_psychology_item(q, support, correct):
                continue
            ctx = f"Context: {support}\nQuestion: {q}\nAnswer:" if support else f"Question: {q}\nAnswer:"
            choices = [correct, d1, d2, d3]
            shift = idx % 4
            rotated = choices[shift:] + choices[:shift]
            gold_idx = (4 - shift) % 4
            items.append(
                BenchmarkItem(
                    benchmark=bname,
                    item_id=f"{bname}_{idx}",
                    context=ctx,
                    choices=[" " + c for c in rotated],
                    gold_idx=gold_idx,
                    category="psychology_science" if psych_only else "science",
                )
            )
        return items

    def _download_mmlu_subject(self, subject: str, benchmark_name: str) -> List[BenchmarkItem]:
        rows = self._download_parquet_rows(
            "cais/mmlu",
            [f"{subject}/validation", f"{subject}/test"],
        )
        items: List[BenchmarkItem] = []
        for idx, r in enumerate(rows):
            q = str(r.get("question", "")).strip()
            raw_choices = r.get("choices") or []
            ans = r.get("answer")
            if not q or len(raw_choices) < 2 or ans is None:
                continue
            if isinstance(ans, str):
                letter_map = {"A": 0, "B": 1, "C": 2, "D": 3}
                gold_idx = letter_map.get(ans.strip().upper(), -1)
            else:
                gold_idx = int(ans)
            if gold_idx < 0 or gold_idx >= len(raw_choices):
                continue
            items.append(
                BenchmarkItem(
                    benchmark=benchmark_name,
                    item_id=f"{benchmark_name}_{idx}",
                    context=f"Question: {q}\nAnswer:",
                    choices=[" " + str(c).strip() for c in raw_choices],
                    gold_idx=gold_idx,
                    category=subject,
                )
            )
        return items

    def _download_social_iqa(self) -> List[BenchmarkItem]:
        rows: List[Dict[str, Any]] = []
        for repo, rev, subs in [
            ("allenai/social_i_qa", "refs/convert/parquet", ["validation"]),
            ("lighteval/social_i_qa", None, ["validation"]),
            ("social_i_qa", "refs/convert/parquet", ["validation"]),
        ]:
            try:
                rows = self._download_parquet_rows(repo, subs, revision=rev)
                if rows:
                    break
            except Exception:
                continue

        items: List[BenchmarkItem] = []
        for idx, r in enumerate(rows):
            ctx = str(r.get("context", "")).strip()
            q = str(r.get("question", "")).strip()
            a = str(r.get("answerA", "")).strip()
            b = str(r.get("answerB", "")).strip()
            c = str(r.get("answerC", "")).strip()
            raw_label = str(r.get("label", "")).strip()
            # SocialIQA labels are "1", "2", "3" (or 0-indexed in some mirrors)
            if raw_label in ("1", "2", "3"):
                gold_idx = int(raw_label) - 1
            elif raw_label.upper() in ("A", "B", "C"):
                gold_idx = {"A": 0, "B": 1, "C": 2}[raw_label.upper()]
            else:
                continue
            if not ctx or not q or not (a and b and c):
                continue
            items.append(
                BenchmarkItem(
                    benchmark="social_iqa",
                    item_id=f"social_iqa_{idx}",
                    context=f"Context: {ctx}\nQuestion: {q}\nAnswer:",
                    choices=[" " + a, " " + b, " " + c],
                    gold_idx=gold_idx,
                    category="social_commonsense",
                )
            )
        return items

    def _download_hellaswag(self) -> List[BenchmarkItem]:
        rows = self._download_parquet_rows("Rowan/hellaswag", ["validation"])
        items: List[BenchmarkItem] = []
        for idx, r in enumerate(rows):
            ctx = str(r.get("ctx", "")).strip()
            endings = r.get("endings") or []
            label_str = str(r.get("label", "0")).strip()
            if not ctx or not endings or not label_str.isdigit():
                continue
            gold_idx = int(label_str)
            if gold_idx < 0 or gold_idx >= len(endings):
                continue
            items.append(
                BenchmarkItem(
                    benchmark="hellaswag",
                    item_id=f"hellaswag_{idx}",
                    context=ctx,
                    choices=[" " + str(e).strip() for e in endings],
                    gold_idx=gold_idx,
                    category=str(r.get("activity_label", "context")),
                )
            )
        return items


class BenchmarkEvaluator:
    """
    Fast log-likelihood evaluator for KediTherapist models across linguistic & psychology benchmarks.
    Supports both `cloze` (default, ideal for small base models) and `qa` prompt formatting.
    """

    def __init__(
        self,
        suite: BenchmarkSuite,
        tokenizer: KediTokenizer,
        device: torch.device,
        max_seq_len: int = 1024,
        prompt_style: str = "cloze",
    ):
        self.suite = suite
        self.tokenizer = tokenizer
        self.device = device
        self.max_seq_len = max_seq_len
        self.prompt_style = prompt_style

    @torch.no_grad()
    def evaluate_benchmark(
        self,
        model: KediTherapistModel,
        benchmark_name: str,
        max_samples: Optional[int] = None,
        batch_size: int = 4,
    ) -> Dict[str, float]:
        model.eval()
        items = self.suite.items.get(benchmark_name)
        if items is None:
            items = self.suite.load_benchmark(benchmark_name)
        if max_samples is not None:
            items = items[:max_samples]
        if not items:
            return {
                "acc": 0.0,
                "acc_norm": 0.0,
                "gold_prob": 0.0,
                "margin": 0.0,
                "gold_bpb": 0.0,
                "n_samples": 0.0,
            }

        flat_seqs: List[List[int]] = []
        flat_ctx_lens: List[int] = []
        flat_byte_lens: List[int] = []
        item_slices: List[Tuple[int, int, int]] = []

        for raw_item in items:
            item = apply_prompt_style(raw_item, prompt_style=self.prompt_style)
            ctx_ids = self.tokenizer.encode(item.context, add_bos=True) if item.context else [self.tokenizer.bos_id]
            start_idx = len(flat_seqs)
            for ch in item.choices:
                ch_ids = self.tokenizer.encode(ch, add_bos=False)
                if not ch_ids:
                    ch_ids = [self.tokenizer.eos_id]
                full_ids = (ctx_ids + ch_ids)[-self.max_seq_len :]
                eff_ctx_len = max(1, len(full_ids) - len(ch_ids))
                flat_seqs.append(full_ids)
                flat_ctx_lens.append(eff_ctx_len)
                flat_byte_lens.append(max(1, len(ch.encode("utf-8"))))
            end_idx = len(flat_seqs)
            item_slices.append((start_idx, end_idx, item.gold_idx))

        all_sum_logprobs: List[float] = [0.0] * len(flat_seqs)
        pad_id = self.tokenizer.pad_id
        order = sorted(range(len(flat_seqs)), key=lambda i: -len(flat_seqs[i]))
        use_bf16 = self.device.type == "cuda" and torch.cuda.is_bf16_supported()

        for b_start in range(0, len(order), batch_size):
            idx = order[b_start : b_start + batch_size]
            batch_seqs = [flat_seqs[i] for i in idx]
            max_l = max(len(s) for s in batch_seqs)
            input_tensor = torch.full((len(batch_seqs), max_l), pad_id, dtype=torch.long)
            cont_mask = torch.zeros((len(batch_seqs), max_l - 1), dtype=torch.bool)
            for i, s in enumerate(batch_seqs):
                input_tensor[i, : len(s)] = torch.tensor(s, dtype=torch.long)
                cont_mask[i, flat_ctx_lens[idx[i]] - 1 : len(s) - 1] = True
            input_tensor = input_tensor.to(self.device)

            with torch.amp.autocast(device_type=self.device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = model(input_tensor)
            logits = out["logits"][:, :-1, :].contiguous().float()
            target_ids = input_tensor[:, 1:].contiguous()
            b_dim, seq_dim, vocab_dim = logits.shape

            token_neg_loss = -F.cross_entropy(
                logits.view(-1, vocab_dim),
                target_ids.view(-1),
                reduction="none",
            ).view(b_dim, seq_dim)

            sums = (token_neg_loss * cont_mask.to(self.device)).sum(dim=1).tolist()
            for i, total in zip(idx, sums):
                all_sum_logprobs[i] = total

        correct_raw = 0
        correct_norm = 0
        total_gold_prob = 0.0
        total_margin = 0.0
        total_gold_bpb = 0.0
        n_items = len(item_slices)

        for start_idx, end_idx, gold_idx in item_slices:
            raw_scores = all_sum_logprobs[start_idx:end_idx]
            byte_lens = flat_byte_lens[start_idx:end_idx]
            norm_scores = [s / b_len for s, b_len in zip(raw_scores, byte_lens)]

            pred_raw = int(max(range(len(raw_scores)), key=lambda i: raw_scores[i]))
            pred_norm = int(max(range(len(norm_scores)), key=lambda i: norm_scores[i]))

            if pred_raw == gold_idx:
                correct_raw += 1
            if pred_norm == gold_idx:
                correct_norm += 1

            max_ns = max(norm_scores)
            exps = [math.exp(max(-50.0, (ns - max_ns) * 10.0)) for ns in norm_scores]
            gold_prob = exps[gold_idx] / sum(exps)
            total_gold_prob += gold_prob

            distractor_scores = [ns for i, ns in enumerate(norm_scores) if i != gold_idx]
            margin = norm_scores[gold_idx] - (max(distractor_scores) if distractor_scores else 0.0)
            total_margin += margin

            gold_bpb = -raw_scores[gold_idx] / (math.log(2.0) * byte_lens[gold_idx])
            total_gold_bpb += gold_bpb

        return {
            "acc": correct_raw / max(1, n_items),
            "acc_norm": correct_norm / max(1, n_items),
            "gold_prob": total_gold_prob / max(1, n_items),
            "margin": total_margin / max(1, n_items),
            "gold_bpb": total_gold_bpb / max(1, n_items),
            "n_samples": float(n_items),
        }

    @torch.no_grad()
    def evaluate_all(
        self,
        model: KediTherapistModel,
        benchmark_names: Optional[Sequence[str]] = None,
        max_samples: Optional[int] = None,
        batch_size: int = 4,
    ) -> Dict[str, Any]:
        names = list(benchmark_names or self.suite.items.keys() or DEFAULT_BENCHMARKS)
        results: Dict[str, Any] = {}
        acc_norms: List[float] = []
        gold_probs: List[float] = []
        gold_bpbs: List[float] = []

        for name in names:
            res = self.evaluate_benchmark(model, name, max_samples=max_samples, batch_size=batch_size)
            results[name] = res
            if res["n_samples"] > 0:
                acc_norms.append(res["acc_norm"])
                gold_probs.append(res["gold_prob"])
                gold_bpbs.append(res["gold_bpb"])

        avg_acc_norm = sum(acc_norms) / max(1, len(acc_norms))
        avg_gold_prob = sum(gold_probs) / max(1, len(gold_probs))
        avg_gold_bpb = sum(gold_bpbs) / max(1, len(gold_bpbs))

        results["summary"] = {
            "avg_acc_norm": avg_acc_norm,
            "avg_gold_prob": avg_gold_prob,
            "avg_gold_bpb": avg_gold_bpb,
            "composite_score": 0.5 * avg_acc_norm + 0.5 * avg_gold_prob,
        }
        return results
