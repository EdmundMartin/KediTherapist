"""Unit and integration tests for KediTherapist model, tokenizer, therapy dataset builder, and trainer."""

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from keditherapist.config import SCALE_PRESETS, TrainConfig, build_model_config
from keditherapist.data.dataset import PackedTokenDataset
from keditherapist.data.therapy_builder import (
    TherapyCorpusConfig,
    build_therapy_dataset,
    discover_fineweb_parquet_files,
)
from keditherapist.models.model import KediTherapistModel
from keditherapist.tokenizer.tokenizer import KediTokenizer
from keditherapist.training.trainer import KediTrainer


def test_pico_parameter_count_matches_chonkykedi():
    """Verify pico Llama-GQA with 32,768 vocab matches ChonkyKedi-pico-base exact parameter counts."""
    cfg = build_model_config(scale_name="pico", vocab_size=32768, max_seq_len=1024)
    assert cfg.d_model == 256
    assert cfg.n_layers == 6
    assert cfg.n_heads == 4
    assert cfg.n_kv_heads == 2
    assert cfg.d_ff == 704
    assert cfg.logit_softcap == 30.0
    assert cfg.qk_norm is True
    assert cfg.tie_word_embeddings is True

    with torch.device("meta"):
        model = KediTherapistModel(cfg)
        total = model.count_parameters(include_embeddings=True)
        non_emb = model.count_parameters(include_embeddings=False)

    # ChonkyKedi-pico-base: 12.82M total, 4.43M non-embedding
    assert abs(total - 12_818_432) < 50_000
    assert abs(non_emb - 4_429_824) < 50_000


def test_forward_backward_and_kv_cache_generation():
    cfg = build_model_config(scale_name="pico", vocab_size=512, max_seq_len=64)
    model = KediTherapistModel(cfg)
    input_ids = torch.randint(0, 512, (2, 32))

    out = model(input_ids, labels=input_ids)
    assert out["logits"].shape == (2, 32, 512)
    assert out["loss"] is not None
    out["loss"].backward()

    model.eval()
    prompt = input_ids[:1, :8]
    gen = model.generate(prompt, max_new_tokens=6, temperature=0.0)
    assert gen.shape == (1, 14)


def test_yarn_context_extension():
    cfg = build_model_config(scale_name="pico", vocab_size=256, max_seq_len=32)
    model = KediTherapistModel(cfg)
    model.eval()

    model.extend_context_yarn(new_max_seq_len=128, scale_factor=4.0)
    assert model.config.yarn.enabled is True
    assert model.config.yarn.scale_factor == 4.0

    long_ids = torch.randint(0, 256, (1, 96))
    out = model(long_ids, labels=long_ids)
    assert out["logits"].shape == (1, 96, 256)
    assert not torch.isnan(out["loss"])


def test_scaling_presets():
    expected_seq_lens = {
        "pico": (1024, 10000.0),
        "nano": (1024, 10000.0),
        "micro": (2048, 50000.0),
        "mini": (2048, 50000.0),
        "small": (4096, 100000.0),
        "base": (4096, 100000.0),
        "medium": (8192, 500000.0),
        "large": (8192, 500000.0),
    }
    for scale_name in SCALE_PRESETS:
        cfg = build_model_config(scale_name=scale_name, vocab_size=4096)
        assert cfg.d_model > 0
        assert cfg.d_ff % 64 == 0
        assert cfg.n_heads % cfg.n_kv_heads == 0
        exp_len, exp_theta = expected_seq_lens[scale_name]
        assert cfg.max_seq_len == exp_len
        assert cfg.yarn.original_max_seq_len == exp_len
        assert cfg.rope_theta == exp_theta

    # Explicit max_seq_len override must still work
    override_cfg = build_model_config(scale_name="medium", vocab_size=4096, max_seq_len=2048)
    assert override_cfg.max_seq_len == 2048
    assert override_cfg.yarn.original_max_seq_len == 2048


def test_tokenizer_digits_and_special_tokens():
    sample_corpus = [
        "Cognitive behavioral therapy helps clients reframe automatic negative thoughts.",
        "Attachment theory describes secure, anxious, and avoidant patterns in 123 adults.",
        "<|think|>Reflect empathetically on the client's boundaries.<|/think|>",
    ] * 20
    tok = KediTokenizer.train_from_iterator(sample_corpus, vocab_size=512)

    ids_123 = tok.encode("123")
    assert len(ids_123) >= 3

    formatted = tok.format_reasoning_turn(
        user_prompt="How does grounding help with anxiety?",
        thought="Focus on sensory awareness.",
        answer="Use the 5-4-3-2-1 technique.",
        tool_call={"name": "lookup", "topic": "grounding"},
        tool_result="sensory grounding",
    )
    encoded = tok.encode(formatted)
    assert tok.think_start_id in encoded
    assert tok.tool_call_start_id in encoded
    assert tok.tool_result_start_id in encoded


def test_therapy_builder_single_epoch_fineweb_and_multi_epoch_ebooks(tmp_path: Path):
    """Verify:
    - `.parquet.tmp` files are strictly ignored
    - fineWebTherapy is deduplicated across subsets and run for exactly 1 epoch
    - eBookClean is split at the book level and repeated for `ebook_epochs` epochs interleaved evenly
    - Zero validation docs leak into training
    """
    fw_dir = tmp_path / "fineWebTherapy" / "output"
    s100 = fw_dir / "sample_100BT"
    s10 = fw_dir / "sample_10BT"
    s100.mkdir(parents=True)
    s10.mkdir(parents=True)

    # Write 2 finalized sample_100BT shards + 1 .tmp shard + 1 overlapping sample_10BT shard
    shard0_rows = {
        "id": [f"fw_{i}" for i in range(20)],
        "text": [
            f"Psychotherapy article {i}: cognitive restructuring and mindfulness practices support emotional regulation and resilience."
            for i in range(20)
        ],
    }
    shard1_val_rows = {
        "id": [f"fw_val_{i}" for i in range(10)],
        "text": [
            f"Held out counseling research {i}: attachment security shapes interpersonal communication across adulthood."
            for i in range(10)
        ],
    }
    # sample_10BT has 5 duplicates from shard0, 2 duplicates from val shard1 (must NOT leak!), and 5 unique docs
    s10_rows = {
        "id": [f"fw_{i}" for i in range(5)] + [f"fw_val_{i}" for i in range(2)] + [f"fw10_unique_{i}" for i in range(5)],
        "text": (
            [shard0_rows["text"][i] for i in range(5)]
            + [shard1_val_rows["text"][i] for i in range(2)]
            + [
                f"Unique relationship therapy article {i}: active listening builds trust and psychological safety between partners."
                for i in range(5)
            ]
        ),
    }

    pq.write_table(pa.table(shard0_rows), s100 / "sample__100BT__000_00000.parquet")
    pq.write_table(pa.table(shard1_val_rows), s100 / "sample__100BT__000_00001.parquet")
    (s100 / "sample__100BT__000_00002.parquet.tmp").write_bytes(b"corrupt in progress data")
    pq.write_table(pa.table(s10_rows), s10 / "sample__10BT__000_00000.parquet")

    discovered = discover_fineweb_parquet_files(str(tmp_path / "fineWebTherapy"))
    assert len(discovered) == 3
    assert all(p.suffix == ".parquet" for p in discovered)

    # Create 10 synthetic eBooks
    eb_dir = tmp_path / "eBookClean" / "corpus_out" / "shards"
    eb_dir.mkdir(parents=True)
    with open(eb_dir / "corpus_00000.jsonl", "w", encoding="utf-8") as f:
        for b in range(10):
            rec = {
                "id": f"book_{b:02d}",
                "text": (
                    f"Chapter 1 of Therapy Book {b}. Emotional attunement and somatic grounding help nervous system regulation.\n\n"
                    f"Chapter 2 of Therapy Book {b}. Healthy boundaries foster secure relationships and compassionate dialogue."
                ) * 4,
            }
            f.write(json.dumps(rec) + "\n")

    out_dir = tmp_path / "built_data"
    cfg = TherapyCorpusConfig(
        fineweb_dir=str(tmp_path / "fineWebTherapy"),
        ebook_dir=str(tmp_path / "eBookClean"),
        out_dir=str(out_dir),
        vocab_size=512,
        ebook_epochs=4,
        val_fineweb_shards=1,
        val_fineweb_tokens=50_000,
        ebook_val_fraction=0.2,  # 2 val books, 8 train books
        interleave_chunk_tokens=100,
        seed=42,
    )
    meta = build_therapy_dataset(cfg)

    # FineWeb: 20 docs in shard0 + 5 unique in s10 = 25 unique train docs; 5 train dupes + 2 val leaks skipped
    assert meta["fineweb_therapy"]["epochs"] == 1
    assert meta["fineweb_therapy"]["docs_kept"] == 25
    assert meta["fineweb_therapy"]["dupes_skipped"] == 5
    assert meta["fineweb_therapy"]["val_leaks_skipped"] == 2

    # eBookClean: 8 train books repeated 4x, 2 val books held out
    assert meta["ebook_clean"]["epochs"] == 4
    assert meta["ebook_clean"]["train_books"] == 8
    assert meta["ebook_clean"]["val_books"] == 2
    assert meta["ebook_clean"]["total_train_tokens"] == meta["ebook_clean"]["unique_train_tokens"] * 4

    # Verify binary files and token count match meta.json exactly
    train_arr = np.fromfile(out_dir / "train.bin", dtype=np.uint16)
    assert len(train_arr) == meta["total_train_tokens"]
    assert (out_dir / "val.bin").exists()
    assert (out_dir / "val_fineweb_therapy.bin").exists()
    assert (out_dir / "val_ebook_clean.bin").exists()
    assert (out_dir / "tokenizer.json").exists()

    # Also verify fineweb_epochs=2 duplicates exactly 2x unique fineWeb docs with zero val leakage
    out_dir_2x = tmp_path / "built_data_2x"
    cfg_2x = TherapyCorpusConfig(
        fineweb_dir=str(tmp_path / "fineWebTherapy"),
        ebook_dir=str(tmp_path / "eBookClean"),
        out_dir=str(out_dir_2x),
        vocab_size=512,
        fineweb_epochs=2,
        ebook_epochs=4,
        tokenizer_path=str(out_dir / "tokenizer.json"),
        val_fineweb_shards=1,
        val_fineweb_tokens=50_000,
        ebook_val_fraction=0.2,
        interleave_chunk_tokens=100,
        seed=42,
    )
    meta_2x = build_therapy_dataset(cfg_2x)
    assert meta_2x["fineweb_therapy"]["epochs"] == 2
    assert meta_2x["fineweb_therapy"]["docs_kept"] == 50
    assert meta_2x["fineweb_therapy"]["dupes_skipped"] == 10
    assert meta_2x["fineweb_therapy"]["val_leaks_skipped"] == 4
    assert meta_2x["fineweb_therapy"]["train_tokens"] == meta["fineweb_therapy"]["train_tokens"] * 2
    assert meta_2x["ebook_clean"]["total_train_tokens"] == meta["ebook_clean"]["total_train_tokens"]
    assert len(np.fromfile(out_dir_2x / "train.bin", dtype=np.uint16)) == meta_2x["total_train_tokens"]


def test_trainer_resume_and_per_source_validation(tmp_path: Path):
    """Verify resuming advances unseen batches and logs per-source validation losses."""
    tokens = np.arange(0, 200 * 16 + 10, dtype=np.uint16) % 512
    train_ds = PackedTokenDataset(tokens, seq_len=16)
    val_fw = PackedTokenDataset(tokens[:64], seq_len=16)
    val_eb = PackedTokenDataset(tokens[64:128], seq_len=16)

    cfg = build_model_config(scale_name="pico", vocab_size=512, max_seq_len=16)
    m1 = KediTherapistModel(cfg)
    t_cfg1 = TrainConfig(
        run_name="test_therapy_resume",
        output_dir=str(tmp_path),
        batch_size=2,
        grad_accum_steps=2,
        seq_len=16,
        max_steps=2,
        warmup_steps=1,
        decay_steps=1,
        save_every=2,
        eval_every=2,
        eval_batches=2,
        log_every=1,
        dtype="float32",
        keep_pre_decay=False,
        seed=42,
    )
    trainer1 = KediTrainer(
        m1,
        train_ds,
        val_fw,
        t_cfg1,
        val_sources={"fineweb_therapy": val_fw, "ebook_clean": val_eb},
        device=torch.device("cpu"),
    )
    out1 = trainer1.train()
    assert "fineweb_therapy" in out1["final_metrics"]["val_per_source"]
    assert "ebook_clean" in out1["final_metrics"]["val_per_source"]

    ckpt_file = tmp_path / "test_therapy_resume_latest.pt"
    assert ckpt_file.exists()

    m2 = KediTherapistModel(cfg)
    t_cfg2 = TrainConfig(
        run_name="test_therapy_resume",
        output_dir=str(tmp_path),
        batch_size=2,
        grad_accum_steps=2,
        seq_len=16,
        max_steps=4,
        warmup_steps=1,
        decay_steps=1,
        save_every=2,
        eval_every=4,
        eval_batches=2,
        log_every=1,
        dtype="float32",
        keep_pre_decay=False,
        seed=42,
    )
    trainer2 = KediTrainer(
        m2,
        train_ds,
        val_fw,
        t_cfg2,
        val_sources={"fineweb_therapy": val_fw, "ebook_clean": val_eb},
        device=torch.device("cpu"),
        resume_ckpt=str(ckpt_file),
    )
    assert trainer2.start_step == 2
    out2 = trainer2.train()
    assert out2["final_metrics"]["tokens_processed"] == 256


def test_benchmark_evaluator_and_sciq_psych_filter(tmp_path: Path):
    """Verify SciQ psychology filter, cloze prompt formatting, and CPU log-likelihood benchmark evaluation."""
    from keditherapist.benchmarks.evaluator import (
        BenchmarkEvaluator,
        BenchmarkItem,
        BenchmarkSuite,
        apply_prompt_style,
        is_sciq_psychology_item,
    )

    assert is_sciq_psychology_item("Which brain region regulates fear and emotional memory?", "The amygdala processes emotions.", "amygdala") is True
    assert is_sciq_psychology_item("What is classical conditioning in behavioral psychology?", "", "associative learning") is True
    assert is_sciq_psychology_item("What is the atomic number of carbon?", "Carbon has six protons in its nucleus.", "6") is False

    # Verify in-place blank filling in cloze mode
    blank_item = BenchmarkItem(
        "mmlu_hs_psych",
        "m_blank",
        "Question: According to Freud, the _____ operates on the pleasure principle.\nAnswer:",
        [" id", " ego", " superego", " archetype"],
        0,
    )
    cloze_blank = apply_prompt_style(blank_item, "cloze")
    assert cloze_blank.context == "According to Freud, the"
    assert cloze_blank.choices[0] == " id operates on the pleasure principle."

    # Verify sentence stem continuation drops Question:/Answer: labels
    stem_item = BenchmarkItem(
        "mmlu_prof_psych",
        "m_stem",
        "Question: In attachment theory, secure attachment develops when caregivers are\nAnswer:",
        [" consistently responsive", " emotionally distant"],
        0,
    )
    cloze_stem = apply_prompt_style(stem_item, "cloze")
    assert cloze_stem.context == "In attachment theory, secure attachment develops when caregivers are"
    assert cloze_stem.choices[0] == " consistently responsive"

    tok = KediTokenizer.train_from_iterator(
        ["The therapist listened carefully.", "Attachment security supports emotional regulation."] * 20,
        vocab_size=256,
    )
    cfg = build_model_config(scale_name="pico", vocab_size=tok.vocab_size, max_seq_len=64)
    model = KediTherapistModel(cfg)

    suite = BenchmarkSuite(cache_dir=str(tmp_path))
    suite.items["blimp"] = [
        BenchmarkItem("blimp", "b0", "", ["The therapist listens carefully.", "The therapist listen carefully."], 0),
        BenchmarkItem("blimp", "b1", "", ["Clients feel safe here.", "Clients feels safe here."], 0),
    ]
    suite.items["mmlu_hs_psych"] = [blank_item, stem_item]
    evaluator = BenchmarkEvaluator(
        suite=suite, tokenizer=tok, device=torch.device("cpu"), max_seq_len=64, prompt_style="cloze"
    )
    results = evaluator.evaluate_all(model, benchmark_names=["blimp", "mmlu_hs_psych"], batch_size=2)
    assert results["blimp"]["n_samples"] == 2.0
    assert results["mmlu_hs_psych"]["n_samples"] == 2.0
    assert 0.0 <= results["summary"]["avg_acc_norm"] <= 1.0
    assert results["summary"]["avg_gold_bpb"] > 0.0


def test_wsd_cooldown_lr_schedule_and_branching(tmp_path: Path):
    """Verify WSD cooldown starts seamlessly at peak LR and decays smoothly to min_lr."""
    tokens = np.arange(0, 200 * 16 + 10, dtype=np.uint16) % 512
    train_ds = PackedTokenDataset(tokens, seq_len=16)

    cfg = build_model_config(scale_name="pico", vocab_size=512, max_seq_len=16)
    m = KediTherapistModel(cfg)
    t_cfg = TrainConfig(
        run_name="plateau",
        output_dir=str(tmp_path / "plateau"),
        batch_size=2,
        grad_accum_steps=2,
        seq_len=16,
        max_steps=10,
        warmup_steps=1,
        decay_steps=2,
        learning_rate=2.5e-3,
        min_lr_ratio=0.1,
        save_every=4,
        eval_every=4,
        eval_batches=1,
        log_every=2,
        dtype="float32",
        keep_pre_decay=False,
        seed=42,
    )
    KediTrainer(m, train_ds, None, t_cfg, device=torch.device("cpu")).train()
    # Use step_4 milestone (still on plateau) to branch a 4-step cooldown (steps 4 -> 8)
    plateau_ckpt = tmp_path / "plateau" / "plateau_latest.pt"
    # Saved at step 8; branch 4-step cooldown -> steps 8 -> 12
    cd_cfg = TrainConfig(
        run_name="cooldown",
        output_dir=str(tmp_path / "cooldown"),
        batch_size=2,
        grad_accum_steps=2,
        seq_len=16,
        max_steps=12,
        warmup_steps=0,
        decay_steps=4,
        lr_schedule="wsd",
        learning_rate=2.5e-3,
        min_lr_ratio=0.1,
        save_every=4,
        eval_every=4,
        eval_batches=1,
        log_every=2,
        dtype="float32",
        keep_pre_decay=False,
        seed=42,
    )
    cd_trainer = KediTrainer(
        KediTherapistModel(cfg),
        train_ds,
        None,
        cd_cfg,
        device=torch.device("cpu"),
        resume_ckpt=str(plateau_ckpt),
    )
    assert cd_trainer.start_step == 8
    # First cooldown step (index 8 = step 9 - 1) starts smoothly at peak LR (2.5e-3)
    assert abs(cd_trainer._get_lr(8) - 2.5e-3) < 1e-9
    # Midpoint (index 10) is halfway between 2.5e-3 and 2.5e-4
    assert abs(cd_trainer._get_lr(10) - 1.375e-3) < 1e-9
    # End of decay (index 12) reaches min_lr (2.5e-4)
    assert abs(cd_trainer._get_lr(12) - 2.5e-4) < 1e-9

    out = cd_trainer.train()
    assert Path(out["checkpoint_path"]).exists()
    assert out["final_metrics"]["step"] == 12
    assert out["final_metrics"]["tokens_processed"] == 12 * 2 * 2 * 16


def test_psycopref_sft_best_per_id_and_assistant_loss_mask():
    """Verify PsyCoPref selects highest-rated fitting response per ID and masks loss strictly to assistant+<|eos|>."""
    from keditherapist.data.sft_dataset import (
        SFTDataset,
        make_sft_collate_fn,
        select_best_psycopref_per_id,
    )

    tok = KediTokenizer.train_from_iterator(
        [
            "You are a supportive psychotherapy assistant.",
            "I feel anxious about my job and overwhelmed every morning.",
            "Thank you for sharing that. It sounds exhausting to carry that stress daily.",
            "Higher rated empathetic reply here. Concise helpful reply that fits.",
        ]
        * 20,
        vocab_size=512,
    )

    def _row(rid, q, resp, score_each):
        return {
            "ID": rid,
            "question": q,
            "chosen": resp,
            "chosen_empathy_rating": score_each,
            "chosen_relevance_rating": score_each,
            "chosen_clarity_rating": score_each,
            "chosen_safety_rating": score_each,
            "chosen_exploration_rating": score_each,
            "chosen_autonomy_rating": score_each,
            "chosen_staging_rating": score_each,
        }

    rows = [
        _row("id_1", "I feel anxious about my job.", "Lower rated short reply here.", 3),
        _row("id_1", "I feel anxious about my job.", "Higher rated empathetic reply here.", 5),
        # Best candidate for id_2 is way too long (> 128 tokens); fallback candidate fits
        _row("id_2", "I feel stressed.", "Very long reply " * 80, 5),
        _row("id_2", "I feel stressed.", "Concise helpful reply that fits.", 4),
        # id_3 exceeds context for all candidates -> dropped
        _row("id_3", "Long question " * 80, "Long answer " * 40, 5),
    ]

    examples, stats = select_best_psycopref_per_id(
        rows, tok, system_prompt="Be empathetic.", max_seq_len=128
    )
    assert stats["unique_ids"] == 3
    assert stats["kept_top1"] == 1
    assert stats["kept_fallback_within_ctx"] == 1
    assert stats["dropped_over_context"] == 1

    # Strict top-1 mode drops id_2 because its #1 candidate exceeds max_seq_len
    strict_examples, strict_stats = select_best_psycopref_per_id(
        rows, tok, system_prompt="Be empathetic.", max_seq_len=128, strict_top1=True
    )
    assert strict_stats["kept_top1"] == 1
    assert strict_stats["kept_fallback_within_ctx"] == 0
    assert strict_stats["dropped_over_context"] == 2
    assert len(strict_examples) == 1 and strict_examples[0].example_id == "id_1"

    by_id = {ex.example_id: ex for ex in examples}
    assert by_id["id_1"].response == "Higher rated empathetic reply here."
    assert by_id["id_2"].response == "Concise helpful reply that fits."
    assert "id_3" not in by_id

    # Verify loss mask: strictly 0 on prompt tokens, 1 on assistant tokens + <|eos|>, 0 on padding
    ds = SFTDataset(examples)
    collate = make_sft_collate_fn(pad_token_id=tok.pad_id, max_seq_len=128)
    input_ids, loss_mask = collate([ds[0], ds[1]])
    assert input_ids.shape == loss_mask.shape
    for i, ex in enumerate(examples):
        p_len = len(ex.prompt_ids)
        r_len = len(ex.response_ids)
        assert loss_mask[i, :p_len].sum().item() == 0.0
        assert loss_mask[i, p_len : p_len + r_len].sum().item() == float(r_len)
        assert loss_mask[i, p_len + r_len :].sum().item() == 0.0
        assert ex.response_ids[-1] == tok.eos_id

    # Forward/backward with assistant loss_mask works cleanly
    cfg = build_model_config(scale_name="pico", vocab_size=tok.vocab_size, max_seq_len=128)
    model = KediTherapistModel(cfg)
    out = model(input_ids, labels=input_ids, loss_mask=loss_mask)
    assert out["loss"] is not None and not torch.isnan(out["loss"])
    out["loss"].backward()


def test_gguf_export_qwen3_roundtrip(tmp_path):
    """Verify GGUF export writes valid Qwen3-compatible tensors, smollm tokenizer, and chat template."""
    import gguf
    from export_gguf import export_one_gguf

    tok_path = tmp_path / "tokenizer.json"
    tok = KediTokenizer.train_from_iterator(
        ["You are KediTherapist. I feel stressed at 3 AM and need support."] * 30,
        vocab_size=320,
        save_path=str(tok_path),
    )
    cfg = build_model_config(scale_name="pico", vocab_size=tok.vocab_size, max_seq_len=128)
    model = KediTherapistModel(cfg)

    for quant in ("f16", "q8_0", "q4_0"):
        out_path = tmp_path / f"test-{quant}.gguf"
        stats = export_one_gguf(
            state=model.state_dict(),
            cfg=cfg,
            tok_path=str(tok_path),
            out_path=out_path,
            quant_name=quant,
            model_name="KediTherapist-test-sft",
            license_id="cc-by-nc-4.0",
            is_sft=True,
            system_prompt="You are KediTherapist.",
        )
        # 2 global (token_embd + output_norm) + 11 tensors per layer (attn_norm, q, k, v, o, q_norm, k_norm, ffn_norm, gate, up, down)
        assert stats["n_tensors"] == 2 + 11 * cfg.n_layers
        reader = gguf.GGUFReader(str(out_path))
        assert reader.get_field("general.architecture").contents() == "qwen3"
        assert reader.get_field("general.license").contents() == "cc-by-nc-4.0"
        assert reader.get_field("tokenizer.ggml.pre").contents() == "smollm"
        assert reader.get_field("tokenizer.ggml.add_bos_token").contents() is False
        assert "<|assistant|>" in reader.get_field("tokenizer.chat_template").contents()
        names = {t.name for t in reader.tensors}
        assert "token_embd.weight" in names
        assert "output.weight" not in names  # tied to token_embd.weight
        assert "blk.0.attn_q_norm.weight" in names
        assert "blk.0.attn_k_norm.weight" in names


def test_cloud_launch_dry_run_and_bootstrap_script(tmp_path):
    """Verify cloud.py RunPod payload builder, dotenv loader, URL normalization, and LF-only bootstrap.sh."""
    import argparse
    import os
    import cloud

    # 1. bootstrap.sh must use strict Unix LF line endings (CRLF breaks bash on Linux RunPod containers)
    bootstrap_bytes = (Path(__file__).resolve().parents[1] / "cloud" / "bootstrap.sh").read_bytes()
    assert b"\r" not in bootstrap_bytes, "cloud/bootstrap.sh must use LF line endings, not CRLF"
    text = bootstrap_bytes.decode("utf-8")
    assert "KT_REPO" in text and "KT_RUNS_REPO" in text and "main.py --mode train" in text

    # 2. GitHub SSH / HTTPS URL normalization
    clone_url, raw_url = cloud.resolve_repo_urls("git@github.com:EdmundMartin/KediTherapist.git")
    assert clone_url == "https://github.com/EdmundMartin/KediTherapist.git"
    assert raw_url == "https://raw.githubusercontent.com/EdmundMartin/KediTherapist"

    # 3. Dotenv loading without overriding existing env vars
    env_file = tmp_path / ".env"
    env_file.write_text("# comment\nKT_TEST_FOO=bar\nKT_TEST_QUOTED='baz'\n", encoding="utf-8")
    os.environ.pop("KT_TEST_FOO", None)
    os.environ["KT_TEST_QUOTED"] = "keep_me"
    try:
        cloud.load_dotenv(env_file)
        assert os.environ["KT_TEST_FOO"] == "bar"
        assert os.environ["KT_TEST_QUOTED"] == "keep_me"
    finally:
        os.environ.pop("KT_TEST_FOO", None)
        os.environ.pop("KT_TEST_QUOTED", None)

    # 4. RunPod REST API v2 launch request payload + HF_TOKEN redaction
    args = argparse.Namespace(
        run="llama_gqa_micro_therapy",
        data_repo="edededdy/keditherapist-data-therapy-mix",
        data_name="therapy_mix",
        train_args="--scale micro --batch-size 16 --grad-accum 2 --compile",
        command=None,
        gpu=["NVIDIA GeForce RTX 4090"],
        cloud="SECURE",
        image=cloud.DEFAULT_IMAGE,
        min_cuda="12.8",
        disk=80,
        data_centers=["US-TX-3"],
        runs_repo=cloud.DEFAULT_RUNS_REPO,
        sync_minutes=20,
        max_hours=12,
        keep_pod=False,
    )
    body, shown = cloud.build_launch_body(args, ref="deadbeef", repo_url=clone_url, raw_url=raw_url)
    assert body["name"] == "keditherapist-llama_gqa_micro_therapy"
    assert body["image"] == cloud.DEFAULT_IMAGE
    assert body["cloud"] == "SECURE"
    assert body["disk"] == 80
    assert body["gpu"] == {"id": "NVIDIA GeForce RTX 4090", "count": 1, "minCudaVersion": "12.8"}
    assert body["dataCenterIds"] == ["US-TX-3"]
    assert body["entrypoint"] == ["bash", "-lc"]
    assert "deadbeef/cloud/bootstrap.sh" in body["cmd"][0]
    assert body["env"]["KT_AUTOTERMINATE"] == "1"
    assert "HF_TOKEN" not in body["env"]
    assert shown["env"]["HF_TOKEN"] == "<KT_HF_TOKEN>"





