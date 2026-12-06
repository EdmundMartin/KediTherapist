"""Custom Byte-Level BPE Tokenizer with Reasoning and Tool-Calling Special Tokens."""

import json
import os
from typing import Any, Dict, Iterable, List, Optional

from tokenizers import AddedToken, Tokenizer, decoders, models, pre_tokenizers, trainers


# Fixed special token table (IDs 0..15 reserved for stability across model scales, matching ChonkyKedi)
SPECIAL_TOKENS: List[str] = [
    "<|pad|>",           # 0
    "<|bos|>",           # 1
    "<|eos|>",           # 2
    "<|unk|>",           # 3
    "<|system|>",        # 4
    "<|user|>",          # 5
    "<|assistant|>",     # 6
    "<|think|>",         # 7  - Reasoning chain-of-thought start
    "<|/think|>",        # 8  - Reasoning chain-of-thought end
    "<|tool_call|>",     # 9  - Structured tool invocation start
    "<|/tool_call|>",    # 10 - Structured tool invocation end
    "<|tool_result|>",   # 11 - Tool execution observation start
    "<|/tool_result|>",  # 12 - Tool execution observation end
    "<|sep|>",           # 13 - Document / turn separator
    "<|fim_prefix|>",    # 14 - Fill-in-the-middle prefix
    "<|fim_suffix|>",    # 15 - Fill-in-the-middle suffix
]


class KediTokenizer:
    """Wrapper around HuggingFace fast `tokenizers.Tokenizer` with chat, reasoning & tool-call helpers."""

    def __init__(self, tokenizer: Tokenizer):
        self.backend = tokenizer
        self._cache_special_ids()

    def _cache_special_ids(self) -> None:
        self.pad_id = self.backend.token_to_id("<|pad|>") or 0
        self.bos_id = self.backend.token_to_id("<|bos|>") or 1
        self.eos_id = self.backend.token_to_id("<|eos|>") or 2
        self.unk_id = self.backend.token_to_id("<|unk|>") or 3
        self.system_id = self.backend.token_to_id("<|system|>") or 4
        self.user_id = self.backend.token_to_id("<|user|>") or 5
        self.assistant_id = self.backend.token_to_id("<|assistant|>") or 6
        self.think_start_id = self.backend.token_to_id("<|think|>") or 7
        self.think_end_id = self.backend.token_to_id("<|/think|>") or 8
        self.tool_call_start_id = self.backend.token_to_id("<|tool_call|>") or 9
        self.tool_call_end_id = self.backend.token_to_id("<|/tool_call|>") or 10
        self.tool_result_start_id = self.backend.token_to_id("<|tool_result|>") or 11
        self.tool_result_end_id = self.backend.token_to_id("<|/tool_result|>") or 12

    @property
    def vocab_size(self) -> int:
        return self.backend.get_vocab_size()

    @classmethod
    def train_from_iterator(
        cls,
        iterator: Iterable[str],
        vocab_size: int = 32768,
        min_frequency: int = 2,
        save_path: Optional[str] = None,
        show_progress: bool = False,
    ) -> "KediTokenizer":
        """Train a Byte-Level BPE tokenizer with individual digit splitting and special tokens."""
        tokenizer = Tokenizer(models.BPE(unk_token="<|unk|>", byte_fallback=True))

        tokenizer.pre_tokenizer = pre_tokenizers.Sequence([
            pre_tokenizers.Digits(individual_digits=True),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True),
        ])
        tokenizer.decoder = decoders.ByteLevel()

        added_special = [
            AddedToken(tok, special=True, single_word=False, lstrip=False, rstrip=False)
            for tok in SPECIAL_TOKENS
        ]

        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=added_special,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=show_progress,
        )

        tokenizer.train_from_iterator(iterator, trainer=trainer)
        tokenizer.add_special_tokens(added_special)

        instance = cls(tokenizer)
        if save_path:
            instance.save(save_path)
        return instance

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        ids = self.backend.encode(text, add_special_tokens=True).ids
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        return ids

    def encode_batch(self, texts: List[str], add_bos: bool = False, add_eos: bool = False) -> List[List[int]]:
        encodings = self.backend.encode_batch(texts, add_special_tokens=True)
        results = []
        for enc in encodings:
            ids = enc.ids
            if add_bos:
                ids = [self.bos_id] + ids
            if add_eos:
                ids = ids + [self.eos_id]
            results.append(ids)
        return results

    def decode(self, ids: List[int], skip_special_tokens: bool = False) -> str:
        return self.backend.decode(ids, skip_special_tokens=skip_special_tokens)

    def format_reasoning_turn(
        self,
        user_prompt: str,
        thought: str,
        answer: str,
        tool_call: Optional[Dict[str, Any]] = None,
        tool_result: Optional[str] = None,
    ) -> str:
        """Format a structured conversation with `<|think|>` reasoning and optional `<|tool_call|>`."""
        parts = [f"<|bos|><|user|>{user_prompt}<|assistant|>"]
        if thought:
            parts.append(f"<|think|>{thought}<|/think|>")
        if tool_call is not None:
            parts.append(f"<|tool_call|>{json.dumps(tool_call)}<|/tool_call|>")
        if tool_result is not None:
            parts.append(f"<|tool_result|>{tool_result}<|/tool_result|>")
        parts.append(f"{answer}<|eos|>")
        return "".join(parts)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.backend.save(path)

    @classmethod
    def load(cls, path: str) -> "KediTokenizer":
        tokenizer = Tokenizer.from_file(path)
        return cls(tokenizer)
