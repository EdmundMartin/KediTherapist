"""
Local Therapy Corpus Builder & 32K BPE Tokenizer Trainer.

Combines:
1. `fineWebTherapy` (Parquet shards from FineWeb-Edu filtered for psychology/therapy/counseling/relationships)
   -> Exactly 1 epoch (deduplicated across subsets/shards; `.parquet.tmp` files strictly ignored).
2. `eBookClean` (sharded JSONL books)
   -> Multiple epochs (default: 4 epochs), with a fresh book-level shuffle per epoch so each epoch
      presents distinct `seq_len` packing boundaries, interleaved evenly across the single pass of
      `fineWebTherapy`.

Validation sets are strictly isolated:
- `val_fineweb_therapy.bin`: held-out tail Parquet shard (or 5% hash split if only 1 shard exists)
- `val_ebook_clean.bin`: held-out full books (book-level split, zero book leakage)
- `val.bin`: combined held-out validation mix

Output directory layout:
    <out_dir>/
        train.bin
        val.bin
        val_fineweb_therapy.bin
        val_ebook_clean.bin
        tokenizer.json
        meta.json
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import random
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Set, Tuple

import numpy as np
import pyarrow.parquet as pq

from keditherapist.tokenizer.tokenizer import KediTokenizer


DEFAULT_FINEWEB_DIR = r"C:\Users\edmar\Documents\fineWebTherapy"
DEFAULT_EBOOK_DIR = r"C:\Users\edmar\Documents\eBookClean"


@dataclass
class TherapyCorpusConfig:
    fineweb_dir: str = DEFAULT_FINEWEB_DIR
    ebook_dir: str = DEFAULT_EBOOK_DIR
    out_dir: str = "data/therapy_mix"
    vocab_size: int = 32768
    fineweb_epochs: int = 1
    ebook_epochs: int = 4
    seed: int = 42
    val_fineweb_shards: int = 1
    val_fineweb_tokens: int = 2_000_000
    ebook_val_fraction: float = 0.05
    tokenizer_path: Optional[str] = None         # Reuse existing tokenizer if provided; else train new BPE
    tokenizer_max_chars: int = 300_000_000       # ~300 MB training sample for BPE (all train books + sampled fineWeb)
    batch_docs: int = 512
    interleave_chunk_tokens: int = 2_000_000     # Write proportional eBook slice every ~2M fineWeb tokens
    min_doc_chars: int = 40
    include_fineweb_subsets: Optional[List[str]] = None  # e.g. ["sample_100BT"] to restrict subsets


def _hash64(text: str) -> int:
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8", errors="ignore"), digest_size=8).digest(), "little")


def _normalize_for_hash(text: str) -> str:
    return " ".join(text.strip().lower().split())


def discover_fineweb_parquet_files(
    root_dir: str,
    include_subsets: Optional[Sequence[str]] = None,
) -> List[Path]:
    """
    Find all finalized `.parquet` files in `fineWebTherapy` (strictly ignoring `.parquet.tmp` and `.cache`).
    Orders `sample_100BT` first (sorted), then any remaining subsets (sorted).
    """
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"fineWebTherapy path not found: {root}")

    if root.is_file():
        if root.suffix != ".parquet":
            raise ValueError(f"Expected a .parquet file, got: {root}")
        return [root]

    search_root = root / "output" if (root / "output").is_dir() else root
    include_set = {s.lower() for s in include_subsets} if include_subsets else None

    files: List[Path] = []
    for p in search_root.rglob("*.parquet"):
        # Strictly skip temp files or anything inside cache/venv dirs
        if not p.is_file() or p.suffix != ".parquet" or p.name.endswith(".tmp"):
            continue
        if any(part.startswith(".") for part in p.relative_to(search_root).parts):
            continue
        if include_set is not None:
            rel_parts = {part.lower() for part in p.relative_to(search_root).parts}
            if not (rel_parts & include_set):
                continue
        files.append(p)

    def _sort_key(p: Path) -> Tuple[int, str, str]:
        parent_name = p.parent.name.lower()
        # Put sample_100BT first as primary subset so its tail shard is held out cleanly for validation
        priority = 0 if "100bt" in parent_name else 1
        return (priority, parent_name, p.name.lower())

    files.sort(key=_sort_key)
    return files


def discover_ebook_jsonl_files(root_dir: str) -> List[Path]:
    """
    Find all clean eBook corpus `.jsonl` or `.jsonl.gz` shard files in `eBookClean`
    (ignoring `rejected.jsonl` and staging files).
    """
    root = Path(root_dir)
    if not root.exists():
        raise FileNotFoundError(f"eBookClean path not found: {root}")

    if root.is_file():
        return [root]

    candidates = [
        root / "corpus_out" / "shards",
        root / "shards",
        root / "corpus_out",
        root,
    ]
    search_root = next((c for c in candidates if c.is_dir()), root)

    files: List[Path] = []
    for pattern in ("*.jsonl", "*.jsonl.gz"):
        for p in sorted(search_root.glob(pattern)):
            if p.name.lower().startswith("rejected"):
                continue
            files.append(p)
    files.sort(key=lambda p: p.name.lower())
    return files


def _open_jsonl(path: Path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, "r", encoding="utf-8")


def load_ebook_records(
    ebook_files: Sequence[Path],
    min_doc_chars: int = 40,
) -> List[Tuple[str, str]]:
    """
    Load and deduplicate `(book_id, text)` records from eBookClean JSONL shards.
    Returns deterministically sorted unique books.
    """
    books: List[Tuple[str, str]] = []
    seen_hashes: Set[int] = set()

    for fp in ebook_files:
        with _open_jsonl(fp) as f:
            for line_idx, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                text = (obj.get("text") or "").strip()
                if len(text) < min_doc_chars:
                    continue
                h = _hash64(_normalize_for_hash(text))
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)
                book_id = str(obj.get("id") or f"{fp.name}:{line_idx}")
                books.append((book_id, text))

    books.sort(key=lambda item: item[0])
    return books


def split_ebook_train_val(
    books: Sequence[Tuple[str, str]],
    val_fraction: float = 0.05,
    seed: int = 42,
) -> Tuple[List[Tuple[str, str]], List[Tuple[str, str]]]:
    """
    Deterministic book-level train/val split.
    Falls back to a 95/5 paragraph split only when the corpus contains a single book (e.g. tiny tests).
    """
    if not books:
        return [], []
    if len(books) == 1:
        book_id, text = books[0]
        paras = [p.strip() for p in text.split("\n\n") if p.strip()]
        if len(paras) >= 2:
            split_idx = max(1, int(len(paras) * (1.0 - val_fraction)))
            train_text = "\n\n".join(paras[:split_idx])
            val_text = "\n\n".join(paras[split_idx:])
            return [(f"{book_id}_train", train_text)], [(f"{book_id}_val", val_text)]
        return list(books), []

    shuffled = list(books)
    rng = random.Random(seed)
    rng.shuffle(shuffled)
    n_val = max(1, min(len(shuffled) - 1, round(len(shuffled) * val_fraction)))
    val_books = shuffled[:n_val]
    train_books = shuffled[n_val:]
    return train_books, val_books


def split_fineweb_shards(
    parquet_files: Sequence[Path],
    val_shards: int = 1,
) -> Tuple[List[Path], List[Path], bool]:
    """
    Partition fineWebTherapy Parquet shards into `(train_shards, val_shards, single_shard_mode)`.
    When >= 2 shards exist, holds out the tail `val_shards` of the primary subset (e.g. `sample_100BT`).
    When only 1 shard exists (small test fixture), enables deterministic 5% doc-hash validation holdout.
    """
    if not parquet_files:
        return [], [], False
    if len(parquet_files) == 1 or val_shards <= 0:
        return list(parquet_files), [], (len(parquet_files) == 1 and val_shards > 0)

    primary_parent = parquet_files[0].parent
    primary = [p for p in parquet_files if p.parent == primary_parent]
    others = [p for p in parquet_files if p.parent != primary_parent]

    if len(primary) > val_shards:
        val_list = primary[-val_shards:]
        train_list = primary[:-val_shards] + others
    else:
        val_list = list(parquet_files[-val_shards:])
        train_list = list(parquet_files[:-val_shards])

    return train_list, val_list, False


def _iter_parquet_docs(
    parquet_files: Sequence[Path],
    min_doc_chars: int = 40,
    batch_size: int = 1024,
) -> Iterator[Tuple[Optional[str], str]]:
    """Stream `(doc_id, text)` from Parquet files with minimal memory footprint."""
    for pf_path in parquet_files:
        pf = pq.ParquetFile(pf_path)
        schema_names = set(pf.schema_arrow.names)
        if "text" not in schema_names:
            raise ValueError(f"Parquet file {pf_path} does not contain a 'text' column (found: {sorted(schema_names)})")
        cols = ["text"]
        has_id = "id" in schema_names
        if has_id:
            cols.append("id")

        for batch in pf.iter_batches(batch_size=batch_size, columns=cols):
            texts = batch.column("text").to_pylist()
            ids = batch.column("id").to_pylist() if has_id else [None] * len(texts)
            for doc_id, raw_text in zip(ids, texts):
                if not isinstance(raw_text, str):
                    continue
                text = raw_text.strip()
                if len(text) < min_doc_chars:
                    continue
                yield (str(doc_id) if doc_id is not None else None), text


def _chunk_text_for_tokenizer(text: str, max_chunk_chars: int = 4096) -> Iterator[str]:
    """Break very long books into paragraph-aligned chunks for fast, low-RAM BPE training."""
    if len(text) <= max_chunk_chars:
        yield text
        return
    buf: List[str] = []
    buf_len = 0
    for para in text.split("\n\n"):
        if not para:
            continue
        if buf_len + len(para) > max_chunk_chars and buf:
            yield "\n\n".join(buf)
            buf = [para]
            buf_len = len(para)
        else:
            buf.append(para)
            buf_len += len(para) + 2
    if buf:
        yield "\n\n".join(buf)


def _iter_tokenizer_training_texts(
    ebook_train_books: Sequence[Tuple[str, str]],
    fineweb_train_shards: Sequence[Path],
    single_shard_mode: bool,
    max_chars: int,
    min_doc_chars: int,
) -> Iterator[str]:
    """
    Yield balanced, leak-free training text chunks for BPE tokenizer training:
    - 100% of `eBookClean` training books (full coverage of clinical/therapy book vocabulary)
    - Evenly strided sample across all `fineWebTherapy` training shards up to `max_chars`.
    """
    chars_yielded = 0

    # 1. All eBookClean training books
    for _, text in ebook_train_books:
        for chunk in _chunk_text_for_tokenizer(text):
            yield chunk
            chars_yielded += len(chunk)

    remaining_chars = max(0, max_chars - chars_yielded)
    if remaining_chars == 0 or not fineweb_train_shards:
        return

    # Estimate total rows in fineWebTherapy training shards to stride evenly across all shards
    total_rows = sum(pq.ParquetFile(p).metadata.num_rows for p in fineweb_train_shards)
    # Typical fineWebTherapy doc is ~4,500 chars; compute stride to sample evenly across the full dataset
    est_target_docs = max(1000, remaining_chars // 4000)
    stride = max(1, total_rows // est_target_docs)

    fineweb_chars = 0
    row_idx = 0
    for doc_id, text in _iter_parquet_docs(fineweb_train_shards, min_doc_chars=min_doc_chars):
        if single_shard_mode and (_hash64(doc_id or text) % 20 == 0):
            continue
        if row_idx % stride == 0:
            for chunk in _chunk_text_for_tokenizer(text):
                yield chunk
                fineweb_chars += len(chunk)
            if fineweb_chars >= remaining_chars:
                break
        row_idx += 1


def _encode_batch_to_uint16(tokenizer: KediTokenizer, texts: List[str]) -> List[np.ndarray]:
    encoded = tokenizer.encode_batch(texts, add_bos=True, add_eos=True)
    return [np.asarray(ids, dtype=np.uint16) for ids in encoded]


def build_therapy_dataset(cfg: TherapyCorpusConfig) -> Dict[str, object]:
    """
    End-to-end local corpus build:
    1. Discovers finalized `fineWebTherapy` Parquet shards and `eBookClean` JSONL shards.
    2. Splits both sources cleanly into train and validation sets (shard-level for fineWeb, book-level for eBooks).
    3. Trains a new 32,768-vocab Byte-Level BPE tokenizer on training text only (or loads `cfg.tokenizer_path`).
    4. Builds `val_fineweb_therapy.bin`, `val_ebook_clean.bin`, and combined `val.bin`.
    5. Tokenizes `eBookClean` training books once, shuffles them freshly for each of `cfg.ebook_epochs` epochs,
       and interleaves them evenly across the single deduplicated epoch of `fineWebTherapy` into `train.bin`.
    """
    t0 = time.time()
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    fineweb_files = discover_fineweb_parquet_files(cfg.fineweb_dir, include_subsets=cfg.include_fineweb_subsets)
    ebook_files = discover_ebook_jsonl_files(cfg.ebook_dir)

    if not fineweb_files:
        raise RuntimeError(f"No finalized .parquet files found under {cfg.fineweb_dir}")
    if not ebook_files:
        raise RuntimeError(f"No eBookClean .jsonl files found under {cfg.ebook_dir}")

    fw_train_shards, fw_val_shards, single_shard_mode = split_fineweb_shards(
        fineweb_files, val_shards=cfg.val_fineweb_shards
    )
    ebook_books = load_ebook_records(ebook_files, min_doc_chars=cfg.min_doc_chars)
    ebook_train_books, ebook_val_books = split_ebook_train_val(
        ebook_books, val_fraction=cfg.ebook_val_fraction, seed=cfg.seed
    )

    total_fw_train_rows = sum(pq.ParquetFile(p).metadata.num_rows for p in fw_train_shards)

    print("=" * 76)
    print("KediTherapist Local Therapy Dataset Builder")
    print("=" * 76)
    print(f"fineWebTherapy shards : {len(fw_train_shards)} train ({total_fw_train_rows:,} rows, "
          f"train epochs: {cfg.fineweb_epochs}x), "
          f"{len(fw_val_shards)} val" + (" [single-shard 5% doc split]" if single_shard_mode else ""))
    print(f"eBookClean books      : {len(ebook_train_books)} train, {len(ebook_val_books)} val "
          f"(train epochs: {cfg.ebook_epochs}x)")
    print(f"Vocab size            : {cfg.vocab_size:,}")
    print(f"Output directory      : {out}")
    print("=" * 76, flush=True)

    # 1. Train or load tokenizer (strictly on training split)
    tok_out_path = out / "tokenizer.json"
    if cfg.tokenizer_path:
        tokenizer = KediTokenizer.load(cfg.tokenizer_path)
        if Path(cfg.tokenizer_path).resolve() != tok_out_path.resolve():
            shutil.copyfile(cfg.tokenizer_path, tok_out_path)
        print(f"[Tokenizer] Loaded existing tokenizer ({tokenizer.vocab_size:,} vocab) from {cfg.tokenizer_path}", flush=True)
    else:
        tok_t0 = time.time()
        print(f"[Tokenizer] Training {cfg.vocab_size:,}-vocab Byte-Level BPE on therapy corpus "
              f"(up to {cfg.tokenizer_max_chars / 1e6:.0f}M chars)...", flush=True)
        text_iter = _iter_tokenizer_training_texts(
            ebook_train_books=ebook_train_books,
            fineweb_train_shards=fw_train_shards,
            single_shard_mode=single_shard_mode,
            max_chars=cfg.tokenizer_max_chars,
            min_doc_chars=cfg.min_doc_chars,
        )
        tokenizer = KediTokenizer.train_from_iterator(
            text_iter,
            vocab_size=cfg.vocab_size,
            min_frequency=2,
            save_path=str(tok_out_path),
            show_progress=False,
        )
        print(f"[Tokenizer] Trained & saved {tokenizer.vocab_size:,}-vocab tokenizer to {tok_out_path} "
              f"in {time.time() - tok_t0:.1f}s", flush=True)

    if tokenizer.vocab_size > 65535:
        raise ValueError(f"vocab_size ({tokenizer.vocab_size}) exceeds uint16 max (65535)")

    # 2. Build validation sets (strictly isolated) & collect validation hashes to block leakage
    val_id_hashes: Set[int] = set()
    val_text_hashes: Set[int] = set()

    # 2a. eBookClean validation (all held-out books)
    ebook_val_arrays: List[np.ndarray] = []
    for _, text in ebook_val_books:
        val_text_hashes.add(_hash64(_normalize_for_hash(text)))
        ids = tokenizer.encode(text, add_bos=True, add_eos=True)
        ebook_val_arrays.append(np.asarray(ids, dtype=np.uint16))
    val_ebook_arr = np.concatenate(ebook_val_arrays) if ebook_val_arrays else np.zeros(0, dtype=np.uint16)
    (out / "val_ebook_clean.bin").write_bytes(val_ebook_arr.tobytes())
    print(f"[Val] eBookClean      : {len(val_ebook_arr):,} tokens from {len(ebook_val_books)} held-out book(s)", flush=True)

    # 2b. fineWebTherapy validation
    fw_val_arrays: List[np.ndarray] = []
    fw_val_tokens_collected = 0
    fw_val_docs_used = 0
    fw_val_batch: List[str] = []

    val_source_files = fw_val_shards if not single_shard_mode else fw_train_shards
    for doc_id, text in _iter_parquet_docs(val_source_files, min_doc_chars=cfg.min_doc_chars):
        if single_shard_mode and (_hash64(doc_id or text) % 20 != 0):
            continue
        if doc_id:
            val_id_hashes.add(_hash64(doc_id))
        val_text_hashes.add(_hash64(_normalize_for_hash(text)))

        if fw_val_tokens_collected < cfg.val_fineweb_tokens:
            fw_val_batch.append(text)
            if len(fw_val_batch) >= cfg.batch_docs:
                for arr in _encode_batch_to_uint16(tokenizer, fw_val_batch):
                    if fw_val_tokens_collected < cfg.val_fineweb_tokens:
                        fw_val_arrays.append(arr)
                        fw_val_tokens_collected += len(arr)
                        fw_val_docs_used += 1
                fw_val_batch.clear()

    if fw_val_batch and fw_val_tokens_collected < cfg.val_fineweb_tokens:
        for arr in _encode_batch_to_uint16(tokenizer, fw_val_batch):
            if fw_val_tokens_collected < cfg.val_fineweb_tokens:
                fw_val_arrays.append(arr)
                fw_val_tokens_collected += len(arr)
                fw_val_docs_used += 1

    val_fw_arr = np.concatenate(fw_val_arrays)[: cfg.val_fineweb_tokens] if fw_val_arrays else np.zeros(0, dtype=np.uint16)
    (out / "val_fineweb_therapy.bin").write_bytes(val_fw_arr.tobytes())
    print(f"[Val] fineWebTherapy  : {len(val_fw_arr):,} tokens from {fw_val_docs_used:,} docs "
          f"(indexed {len(val_text_hashes):,} val hashes for leak prevention)", flush=True)

    # 2c. Combined val.bin: interleave fineWebTherapy and eBookClean in 4096-token chunks so any
    # prefix evaluation (e.g. first N batches during training) reflects both sources.
    val_chunk = 4096
    with open(out / "val.bin", "wb") as f_val:
        fw_off, eb_off = 0, 0
        while fw_off < len(val_fw_arr) or eb_off < len(val_ebook_arr):
            if fw_off < len(val_fw_arr):
                f_val.write(val_fw_arr[fw_off : fw_off + val_chunk].tobytes())
                fw_off += val_chunk
            if eb_off < len(val_ebook_arr):
                f_val.write(val_ebook_arr[eb_off : eb_off + val_chunk].tobytes())
                eb_off += val_chunk
    val_total_tokens = len(val_fw_arr) + len(val_ebook_arr)
    print(f"[Val] Combined val.bin: {val_total_tokens:,} tokens (interleaved)", flush=True)

    # 3. Tokenize eBookClean training books once & build multi-epoch freshly shuffled stream
    eb_t0 = time.time()
    ebook_train_arrays: List[np.ndarray] = []
    for _, text in ebook_train_books:
        ids = tokenizer.encode(text, add_bos=True, add_eos=True)
        ebook_train_arrays.append(np.asarray(ids, dtype=np.uint16))

    ebook_unique_tokens = sum(len(a) for a in ebook_train_arrays)
    ebook_epoch_chunks: List[np.ndarray] = []
    for epoch_idx in range(cfg.ebook_epochs):
        epoch_order = list(ebook_train_arrays)
        random.Random(cfg.seed + 1009 * (epoch_idx + 1)).shuffle(epoch_order)
        if epoch_order:
            ebook_epoch_chunks.append(np.concatenate(epoch_order))
    ebook_all_tokens = np.concatenate(ebook_epoch_chunks) if ebook_epoch_chunks else np.zeros(0, dtype=np.uint16)
    ebook_total_tokens = len(ebook_all_tokens)
    print(
        f"[Train] eBookClean    : {ebook_unique_tokens:,} unique tokens x {cfg.ebook_epochs} epochs "
        f"= {ebook_total_tokens:,} tokens (tokenized in {time.time() - eb_t0:.1f}s)",
        flush=True,
    )

    # 4. Stream fineWebTherapy (cfg.fineweb_epochs epochs, deduplicated within each epoch, freshly shuffled
    #    on epochs > 1) and interleave eBookClean epochs evenly across the full fineWeb stream
    train_t0 = time.time()
    total_fw_rows_all_epochs = total_fw_train_rows * max(1, cfg.fineweb_epochs)

    fw_docs_scanned = 0
    fw_docs_kept = 0
    fw_dupes_skipped = 0
    fw_val_leaks_skipped = 0
    fw_train_tokens = 0
    fw_unique_train_tokens = 0

    ebook_cursor = 0
    ebook_tokens_written = 0
    fw_since_interleave = 0
    last_log_tokens = 0

    batch_texts: List[str] = []

    def _flush_fineweb_batch(f_out) -> None:
        nonlocal fw_train_tokens, fw_since_interleave, ebook_cursor, ebook_tokens_written, last_log_tokens
        if not batch_texts:
            return
        encoded_arrays = _encode_batch_to_uint16(tokenizer, batch_texts)
        batch_texts.clear()
        joined = np.concatenate(encoded_arrays)
        f_out.write(joined.tobytes())
        fw_train_tokens += len(joined)
        fw_since_interleave += len(joined)

        # Interleave proportional slice of multi-epoch eBookClean tokens
        if fw_since_interleave >= cfg.interleave_chunk_tokens and ebook_cursor < ebook_total_tokens:
            progress = min(1.0, fw_docs_scanned / max(1, total_fw_rows_all_epochs))
            target_pos = int(round(progress * ebook_total_tokens))
            if target_pos > ebook_cursor:
                slice_arr = ebook_all_tokens[ebook_cursor:target_pos]
                f_out.write(slice_arr.tobytes())
                ebook_tokens_written += len(slice_arr)
                ebook_cursor = target_pos
            fw_since_interleave = 0

        total_so_far = fw_train_tokens + ebook_tokens_written
        if total_so_far - last_log_tokens >= 25_000_000:
            last_log_tokens = total_so_far
            elapsed = max(1e-3, time.time() - train_t0)
            pct = 100.0 * fw_docs_scanned / max(1, total_fw_rows_all_epochs)
            print(
                f"  [Train] {pct:5.1f}% rows | total {total_so_far / 1e6:6.1f}M tok "
                f"(fineWeb {fw_train_tokens / 1e6:6.1f}M, eBook {ebook_tokens_written / 1e6:4.1f}M) "
                f"| {total_so_far / elapsed:,.0f} tok/s | dupes {fw_dupes_skipped:,}",
                flush=True,
            )

    train_bin_tmp = out / "train.bin.tmp"
    train_bin_final = out / "train.bin"

    with open(train_bin_tmp, "wb") as f_train:
        for fw_epoch in range(max(1, cfg.fineweb_epochs)):
            seen_train_ids: Set[int] = set()
            seen_train_texts: Set[int] = set()
            epoch_shards = list(fw_train_shards)
            epoch_rng = random.Random(cfg.seed + 2027 * fw_epoch)
            if fw_epoch > 0:
                epoch_rng.shuffle(epoch_shards)
                print(
                    f"[Train] Starting fineWebTherapy epoch {fw_epoch + 1}/{cfg.fineweb_epochs} "
                    f"(freshly shuffled shard & batch order)",
                    flush=True,
                )

            tokens_before_epoch = fw_train_tokens
            for shard_path in epoch_shards:
                for doc_id, text in _iter_parquet_docs([shard_path], min_doc_chars=cfg.min_doc_chars):
                    fw_docs_scanned += 1
                    if single_shard_mode and (_hash64(doc_id or text) % 20 == 0):
                        continue

                    id_h = _hash64(doc_id) if doc_id else None
                    txt_h = _hash64(_normalize_for_hash(text))

                    if (id_h is not None and id_h in val_id_hashes) or (txt_h in val_text_hashes):
                        fw_val_leaks_skipped += 1
                        continue
                    if (id_h is not None and id_h in seen_train_ids) or (txt_h in seen_train_texts):
                        fw_dupes_skipped += 1
                        continue

                    if id_h is not None:
                        seen_train_ids.add(id_h)
                    seen_train_texts.add(txt_h)
                    fw_docs_kept += 1
                    batch_texts.append(text)

                    if len(batch_texts) >= cfg.batch_docs:
                        if fw_epoch > 0:
                            epoch_rng.shuffle(batch_texts)
                        _flush_fineweb_batch(f_train)

            # Flush end-of-epoch fineWebTherapy tail before moving to next epoch
            if fw_epoch > 0 and batch_texts:
                epoch_rng.shuffle(batch_texts)
            _flush_fineweb_batch(f_train)
            if fw_epoch == 0:
                fw_unique_train_tokens = fw_train_tokens - tokens_before_epoch

        # Flush any remaining eBookClean tokens
        if ebook_cursor < ebook_total_tokens:
            rem = ebook_all_tokens[ebook_cursor:]
            f_train.write(rem.tobytes())
            ebook_tokens_written += len(rem)
            ebook_cursor = ebook_total_tokens

    os.replace(train_bin_tmp, train_bin_final)

    total_train_tokens = fw_train_tokens + ebook_tokens_written
    elapsed_total = time.time() - t0

    meta: Dict[str, object] = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "config": asdict(cfg),
        "vocab_size": tokenizer.vocab_size,
        "dtype": "uint16",
        "total_train_tokens": total_train_tokens,
        "per_source_tokens": {
            "fineweb_therapy": fw_train_tokens,
            "ebook_clean": ebook_tokens_written,
        },
        "fineweb_therapy": {
            "epochs": cfg.fineweb_epochs,
            "train_shards": [str(p) for p in fw_train_shards],
            "val_shards": [str(p) for p in fw_val_shards],
            "single_shard_mode": single_shard_mode,
            "docs_scanned": fw_docs_scanned,
            "docs_kept": fw_docs_kept,
            "dupes_skipped": fw_dupes_skipped,
            "val_leaks_skipped": fw_val_leaks_skipped,
            "unique_train_tokens": fw_unique_train_tokens,
            "train_tokens": fw_train_tokens,
            "val_tokens": int(len(val_fw_arr)),
        },
        "ebook_clean": {
            "epochs": cfg.ebook_epochs,
            "source_files": [str(p) for p in ebook_files],
            "train_books": len(ebook_train_books),
            "val_books": len(ebook_val_books),
            "val_book_ids": [b[0] for b in ebook_val_books],
            "unique_train_tokens": ebook_unique_tokens,
            "total_train_tokens": ebook_tokens_written,
            "val_tokens": int(len(val_ebook_arr)),
        },
        "val_tokens": val_total_tokens,
        "val_tokens_per_source": {
            "fineweb_therapy": int(len(val_fw_arr)),
            "ebook_clean": int(len(val_ebook_arr)),
        },
        "build_seconds": round(elapsed_total, 2),
    }

    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    fw_share = 100.0 * fw_train_tokens / max(1, total_train_tokens)
    eb_share = 100.0 * ebook_tokens_written / max(1, total_train_tokens)
    print("=" * 76)
    print(f"[Done] Built therapy dataset in {elapsed_total / 60:.1f} min -> {out}")
    print(f"  train.bin             : {total_train_tokens:,} tokens ({total_train_tokens * 2 / 1e9:.2f} GB)")
    print(f"    fineWebTherapy ({cfg.fineweb_epochs}x) : {fw_train_tokens:,} tokens ({fw_share:.1f}%, {fw_docs_kept:,} kept doc-passes)")
    print(f"    eBookClean ({cfg.ebook_epochs}x)     : {ebook_tokens_written:,} tokens ({eb_share:.1f}%, "
          f"{ebook_unique_tokens:,} unique x {cfg.ebook_epochs})")
    print(f"  val_fineweb_therapy   : {len(val_fw_arr):,} tokens")
    print(f"  val_ebook_clean       : {len(val_ebook_arr):,} tokens")
    print(f"  tokenizer.json        : {tokenizer.vocab_size:,} vocab")
    print("=" * 76, flush=True)
    return meta
