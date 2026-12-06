"""Memory-mapped packed token sequence dataset."""

import os
from typing import List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from keditherapist.tokenizer.tokenizer import KediTokenizer


class PackedTokenDataset(Dataset):
    """
    Packed, fixed-length sequence dataset backed by a contiguous uint16 numpy token array.
    Provides zero-overhead memmap batching for fast local GPU training.
    """

    def __init__(self, token_ids: np.ndarray, seq_len: int = 1024):
        super().__init__()
        self.seq_len = seq_len
        self.tokens = token_ids
        # Each sample needs seq_len tokens (model shifts logits/labels internally)
        self.num_samples = max(0, (len(self.tokens) - 1) // self.seq_len)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> torch.Tensor:
        start = idx * self.seq_len
        end = start + self.seq_len
        chunk = self.tokens[start:end].astype(np.int64)
        return torch.from_numpy(chunk)

    @classmethod
    def from_bin(cls, bin_path: str, seq_len: int = 1024) -> "PackedTokenDataset":
        """Load large token datasets directly using zero-copy memory mapping."""
        if os.path.getsize(bin_path) == 0:
            return cls(np.zeros(0, dtype=np.uint16), seq_len=seq_len)
        arr = np.memmap(bin_path, dtype=np.uint16, mode="r")
        return cls(arr, seq_len=seq_len)

    @classmethod
    def from_documents(
        cls,
        docs: List[str],
        tokenizer: KediTokenizer,
        seq_len: int = 1024,
        cache_bin_path: Optional[str] = None,
    ) -> "PackedTokenDataset":
        if cache_bin_path and os.path.exists(cache_bin_path):
            arr = np.fromfile(cache_bin_path, dtype=np.uint16)
            return cls(arr, seq_len=seq_len)

        all_ids: List[int] = []
        batch_size = 512
        for i in range(0, len(docs), batch_size):
            batch_docs = docs[i : i + batch_size]
            encoded = tokenizer.encode_batch(batch_docs, add_bos=True, add_eos=True)
            for ids in encoded:
                all_ids.extend(ids)

        arr = np.array(all_ids, dtype=np.uint16)
        if cache_bin_path:
            os.makedirs(os.path.dirname(os.path.abspath(cache_bin_path)), exist_ok=True)
            arr.tofile(cache_bin_path)

        return cls(arr, seq_len=seq_len)
