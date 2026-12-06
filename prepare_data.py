"""
Prepare the local KediTherapist training dataset and 32,768-vocab BPE tokenizer.

Combines:
- fineWebTherapy (Parquet shards, 1 epoch, deduplicated, `.parquet.tmp` ignored)
- eBookClean (clean book JSONL shards, N epochs [default 4], freshly shuffled per epoch and
  interleaved evenly across fineWebTherapy)

Usage:
    .venv\\Scripts\\python -u prepare_data.py
    .venv\\Scripts\\python -u prepare_data.py --ebook-epochs 4 --vocab-size 32768 --out-dir data/therapy_mix
"""

from __future__ import annotations

import argparse

from keditherapist.data.therapy_builder import (
    DEFAULT_EBOOK_DIR,
    DEFAULT_FINEWEB_DIR,
    TherapyCorpusConfig,
    build_therapy_dataset,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--fineweb-dir",
        type=str,
        default=DEFAULT_FINEWEB_DIR,
        help="Path to fineWebTherapy root or output directory.",
    )
    parser.add_argument(
        "--ebook-dir",
        type=str,
        default=DEFAULT_EBOOK_DIR,
        help="Path to eBookClean root, corpus_out, or shards directory.",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="data/therapy_mix",
        help="Output directory for train.bin, val*.bin, tokenizer.json, and meta.json.",
    )
    parser.add_argument("--vocab-size", type=int, default=32768, help="BPE tokenizer vocabulary size.")
    parser.add_argument(
        "--fineweb-epochs",
        type=int,
        default=1,
        help="Number of deduplicated epochs of fineWebTherapy (freshly shuffled on epochs > 1).",
    )
    parser.add_argument(
        "--ebook-epochs",
        type=int,
        default=4,
        help="Number of epochs to run eBookClean (interleaved evenly across fineWebTherapy).",
    )
    parser.add_argument(
        "--tokenizer-path",
        type=str,
        default=None,
        help="Optional existing tokenizer.json to reuse instead of training a new BPE tokenizer.",
    )
    parser.add_argument(
        "--tokenizer-max-chars",
        type=int,
        default=300_000_000,
        help="Max characters used to train the BPE tokenizer (all train books + sampled fineWebTherapy).",
    )
    parser.add_argument(
        "--val-fineweb-shards",
        type=int,
        default=1,
        help="Number of tail fineWebTherapy shards held out for validation.",
    )
    parser.add_argument(
        "--val-fineweb-tokens",
        type=int,
        default=2_000_000,
        help="Max tokens written to val_fineweb_therapy.bin.",
    )
    parser.add_argument(
        "--ebook-val-fraction",
        type=float,
        default=0.05,
        help="Fraction of eBookClean books held out at book level for val_ebook_clean.bin.",
    )
    parser.add_argument(
        "--subsets",
        nargs="+",
        default=None,
        help="Optional fineWebTherapy subset folder filter (e.g. sample_100BT).",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = TherapyCorpusConfig(
        fineweb_dir=args.fineweb_dir,
        ebook_dir=args.ebook_dir,
        out_dir=args.out_dir,
        vocab_size=args.vocab_size,
        fineweb_epochs=args.fineweb_epochs,
        ebook_epochs=args.ebook_epochs,
        seed=args.seed,
        val_fineweb_shards=args.val_fineweb_shards,
        val_fineweb_tokens=args.val_fineweb_tokens,
        ebook_val_fraction=args.ebook_val_fraction,
        tokenizer_path=args.tokenizer_path,
        tokenizer_max_chars=args.tokenizer_max_chars,
        include_fineweb_subsets=args.subsets,
    )
    build_therapy_dataset(cfg)


if __name__ == "__main__":
    main()
