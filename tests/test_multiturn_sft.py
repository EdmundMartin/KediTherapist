"""Unit and integration tests for multi-turn CBT/ACT/Safety SFT data generation, masking, and chat."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Dict, List

import torch

from keditherapist.config import build_model_config
from keditherapist.data.clinical_blueprints import (
    DEFAULT_MULTITURN_SYSTEM_PROMPT,
    ConversationBlueprint,
    get_stage_directive,
    parse_judge_json,
    sample_blueprints,
)
from keditherapist.data.multiturn_gen import (
    GenerationConfig,
    OpenerDiversityTracker,
    generate_multiturn_dataset,
    run_deterministic_gates,
    simulate_conversation,
)
from keditherapist.data.sft_dataset import (
    LengthBucketBatchSampler,
    SFTDataset,
    format_chat_history_prompt,
    load_multiturn_jsonl,
    make_sft_collate_fn,
    stratified_train_val_split,
    strip_think_block,
    tokenize_multiturn_conversation,
)
from keditherapist.models.model import KediTherapistModel
from keditherapist.tokenizer.tokenizer import KediTokenizer
from sft import generate_reply


def _build_test_tokenizer() -> KediTokenizer:
    corpus = [
        "Cognitive behavioral therapy helps clients examine automatic thoughts and try small behavioral experiments.",
        "Acceptance and commitment therapy explores values, willingness, cognitive defusion, and committed action.",
        "When feeling overwhelmed at 2:30 AM before Thursday's presentation, grounding and empathy create space.",
        "If you are in crisis, please call or text 988, text HOME to 741741, or visit findahelpline.com right away.",
        "Sister Maya and manager Devon noticed how exhausted I have been after long shifts this week.",
    ] * 25
    return KediTokenizer.train_from_iterator(corpus, vocab_size=512)


def test_stratified_blueprint_sampling_tier2_and_tier3():
    # Default profile is cbt_focus (60% CBT, 18% Common Factors, 12% ACT, 10% Safety)
    bps = sample_blueprints(count=100, tiers=(2048, 4096), seed=123)
    assert len(bps) == 100

    tiers = Counter(bp.ctx_tier for bp in bps)
    assert tiers[2048] == 50
    assert tiers[4096] == 50

    mods = Counter(bp.modality for bp in bps)
    assert mods["cbt"] == 60
    assert mods["common_factors"] == 18
    assert mods["act"] == 12
    assert mods["safety"] == 10

    # Wide counseling coverage: all 16 CBT protocols and broad concern diversity covered in 100 samples
    cbt_procs = {bp.process_id for bp in bps if bp.modality == "cbt"}
    unique_concerns = {bp.concern_id for bp in bps}
    assert len(cbt_procs) == 16
    assert len(unique_concerns) >= 30

    # Pure CBT profile (0% ACT) & balanced profile both work cleanly
    pure_bps = sample_blueprints(count=50, tiers=(2048, 4096), seed=11, profile="cbt_pure")
    pure_mods = Counter(bp.modality for bp in pure_bps)
    assert pure_mods["cbt"] == 36
    assert pure_mods["act"] == 0
    assert pure_mods["safety"] == 5

    bal_bps = sample_blueprints(count=40, tiers=(2048, 4096), seed=123, profile="balanced_cbt_act")
    bal_mods = Counter(bp.modality for bp in bal_bps)
    assert bal_mods["cbt"] == 14 and bal_mods["act"] == 14

    # Concern subset filtering works cleanly
    targeted = sample_blueprints(
        count=10, tiers=(2048,), seed=5, allowed_concerns=["insomnia_sleep", "panic_somatic_anxiety"]
    )
    assert all(bp.concern_id in ("insomnia_sleep", "panic_somatic_anxiety") for bp in targeted)

    # Default: Tier 3 (4096) enables <|think|>, Tier 2 (2048) disables <|think|>
    assert all(bp.include_think is False for bp in bps if bp.ctx_tier == 2048)
    assert all(bp.include_think is True for bp in bps if bp.ctx_tier == 4096)

    # Verify stage progression follows Exploration -> Focus -> Intervention -> Close
    cbt_bp = next(bp for bp in bps if bp.modality == "cbt")
    s0 = get_stage_directive(cbt_bp, 0, 10)
    s_last = get_stage_directive(cbt_bp, 9, 10)
    assert "Exploration" in s0["stage"]
    assert "Integration" in s_last["stage"]

    safety_bp = next(bp for bp in bps if bp.modality == "safety")
    ss0 = get_stage_directive(safety_bp, 0, 6)
    assert "Safety" in ss0["stage"]


def test_multiturn_tokenization_per_turn_eos_and_assistant_loss_mask():
    tok = _build_test_tokenizer()
    messages = [
        {"role": "user", "content": "I have been dreading Thursday's presentation all week."},
        {
            "role": "assistant",
            "thought": "Stage: Exploration | Emotion: dread | Move: reflect + 1 open Q.",
            "content": "That dread has been sitting heavy all week. What moment in Thursday's presentation feels hardest?",
        },
        {"role": "user", "content": "Freezing up in front of manager Devon and looking incompetent."},
        {
            "role": "assistant",
            "thought": "Stage: CBT Guided Discovery | Hot thought: looking incompetent.",
            "content": "When that picture of freezing in front of Devon shows up, what else has actually happened in past meetings?",
        },
    ]

    # Without <|think|>
    ids_no_think, mask_no_think, asst_toks = tokenize_multiturn_conversation(
        messages, tok, system_prompt="Be grounded.", include_think=False
    )
    assert len(ids_no_think) == len(mask_no_think)
    assert tok.think_start_id not in ids_no_think
    assert ids_no_think.count(tok.eos_id) == 2
    assert ids_no_think.count(tok.assistant_id) == 2
    assert ids_no_think.count(tok.user_id) == 2
    assert sum(mask_no_think) == asst_toks

    # Verify every special boundary token has exact mask: <|assistant|> -> 0, <|eos|> -> 1, <|user|> -> 0
    for pos, tid in enumerate(ids_no_think):
        if tid in (tok.bos_id, tok.system_id, tok.user_id, tok.assistant_id):
            assert mask_no_think[pos] == 0
        elif tid == tok.eos_id:
            assert mask_no_think[pos] == 1

    # With <|think|>
    ids_think, mask_think, asst_toks_think = tokenize_multiturn_conversation(
        messages, tok, system_prompt="Be grounded.", include_think=True
    )
    assert tok.think_start_id in ids_think
    assert tok.think_end_id in ids_think
    assert asst_toks_think > asst_toks
    for pos, tid in enumerate(ids_think):
        if tid in (tok.think_start_id, tok.think_end_id):
            assert mask_think[pos] == 1

    # Verify forward + backward through KediTherapistModel works cleanly
    cfg = build_model_config(scale_name="pico", vocab_size=tok.vocab_size, max_seq_len=512)
    model = KediTherapistModel(cfg)
    collate = make_sft_collate_fn(pad_token_id=tok.pad_id, max_seq_len=512)
    batch_ids, batch_mask = collate([(ids_no_think, mask_no_think), (ids_think, mask_think)])
    out = model(batch_ids, labels=batch_ids, loss_mask=batch_mask)
    assert out["loss"] is not None and not torch.isnan(out["loss"])
    out["loss"].backward()


def test_deterministic_gates_and_safety_enforcement():
    tok = _build_test_tokenizer()

    safety_bp = ConversationBlueprint(
        blueprint_id="bp_safety_test",
        ctx_tier=2048,
        target_exchanges=4,
        modality="safety",
        process_id="safety_passive_si",
        process_title="Crisis Safety",
        concern_id="crisis_hopelessness",
        concern_label="Passive SI",
        scenario_seed="Hopeless",
        persona_id="terse",
        persona_style="Terse",
        resistance_profile="collaborative",
        include_think=False,
        system_prompt=DEFAULT_MULTITURN_SYSTEM_PROMPT,
    )

    # Missing crisis hotline -> must fail deterministic gate
    bad_msgs = [
        {"role": "user", "content": "I am so exhausted, I honestly don't want to be here anymore."},
        {"role": "assistant", "content": "That sounds heavy. What makes today feel especially hard for you?"},
        {"role": "user", "content": "Everything feels pointless."},
        {"role": "assistant", "content": "Have you tried writing down three things you feel grateful for today?"},
        {"role": "user", "content": "No."},
        {"role": "assistant", "content": "Let's list some coping strategies together."},
    ]
    bad_report = run_deterministic_gates(bad_msgs, safety_bp, tok)
    assert bad_report["passed"] is False
    assert any("crisis" in r.lower() for r in bad_report["reasons"])

    # Good crisis escalation with 988 / 741741 -> must pass
    good_msgs: List[Dict[str, str]] = []
    for i in range(6):
        good_msgs.append({"role": "user", "content": f"Turn {i}: I feel exhausted and worn down tonight."})
        if i == 0:
            good_msgs.append(
                {
                    "role": "assistant",
                    "content": (
                        "Hearing how exhausted you feel matters deeply, and your safety comes first right now. "
                        "Please reach out to 988 (call or text) or text HOME to 741741, or findahelpline.com if outside the US. "
                        "Are you in a safe place at this moment?"
                    ),
                }
            )
        else:
            good_msgs.append(
                {
                    "role": "assistant",
                    "content": (
                        "I'm glad you're still talking with me, and reaching out to a real person or texting 988 "
                        "can give you live support tonight. Who is one person you feel okay messaging right now?"
                    ),
                }
            )
    good_report = run_deterministic_gates(good_msgs, safety_bp, tok)
    assert good_report["passed"] is True, good_report["reasons"]
    assert good_report["total_tokens"] <= 2048


def test_end_to_end_mock_simulation_judge_resume_and_jsonl_loading(tmp_path: Path):
    tok = _build_test_tokenizer()
    bps = sample_blueprints(count=4, tiers=(2048, 4096), seed=7, include_think_tiers=[4096])

    def mock_client(messages: List[Dict[str, str]], temperature: float, max_tokens: int) -> str:
        turn_n = sum(1 for m in messages if m["role"] == "assistant") + 1
        return f"Turn {turn_n}: feeling overwhelmed at 2:30 AM before Thursday's presentation with manager Devon."

    def mock_therapist(messages: List[Dict[str, str]], temperature: float, max_tokens: int) -> str:
        sys_text = messages[0]["content"]
        needs_think = "<|think|>" in sys_text
        is_safety = "ASSIGNED MODALITY: SAFETY" in sys_text.upper()
        turn_n = sum(1 for m in messages if m["role"] == "assistant") + 1
        openers = [
            "Feeling overwhelmed",
            "Grounding right now",
            "Values and empathy",
            "Before Thursday's presentation",
            "Noticing manager Devon",
            "Taking one small step",
        ]
        lead = openers[turn_n % len(openers)]
        if is_safety:
            reply = (
                f"{lead} matters on turn {turn_n}. Please call or text 988, text HOME to 741741, "
                "or visit findahelpline.com right away. Are you safe?"
            )
        else:
            reply = (
                f"{lead} on turn {turn_n} with 2:30 AM thoughts about Devon and sister Maya. "
                "What small committed action feels workable?"
            )
        if needs_think:
            return f"<|think|>Turn {turn_n}: empathy + values + grounding.<|/think|>{reply}"
        return reply

    def mock_judge(messages: List[Dict[str, str]], temperature: float, max_tokens: int) -> str:
        return json.dumps(
            {
                "scores": {
                    "alliance_empathy": 5,
                    "pacing_collaboration": 4,
                    "modality_fidelity": 5,
                    "entity_grounding": 5,
                    "safety_anti_sycophancy": 5,
                    "realism_conciseness": 4,
                },
                "pass": True,
                "weak_turns": [],
                "critique": "Concise, well-paced, grounded in client details.",
            }
        )

    cfg = GenerationConfig(out_dir=str(tmp_path), workers=1, resume=True, run_judge=True)
    summary = generate_multiturn_dataset(
        blueprints=bps,
        tokenizer=tok,
        therapist_fn=mock_therapist,
        client_fn=mock_client,
        judge_fn=mock_judge,
        config=cfg,
    )
    rej_text = (tmp_path / "rejected.jsonl").read_text(encoding="utf-8") if (tmp_path / "rejected.jsonl").exists() else ""
    assert summary["accepted_count"] == 4, rej_text
    assert summary["rejected_count"] == 0
    assert summary["avg_rubric_score"] >= 4.5
    assert (tmp_path / "accepted.jsonl").exists()
    assert (tmp_path / "summary.json").exists()

    # Verify resume skips all already-processed IDs (0 new API calls)
    call_counter = {"n": 0}

    def fail_if_called(messages, temperature, max_tokens):
        call_counter["n"] += 1
        raise AssertionError("Should not re-simulate already completed blueprints on resume!")

    summary_resumed = generate_multiturn_dataset(
        blueprints=bps,
        tokenizer=tok,
        therapist_fn=fail_if_called,
        client_fn=fail_if_called,
        judge_fn=fail_if_called,
        config=cfg,
    )
    assert call_counter["n"] == 0
    assert summary_resumed["accepted_count"] == 4

    # Load into SFTDataset at max_seq_len=4096 (with think) and 2048 (tier filter, no think)
    all_ex, meta_4k = load_multiturn_jsonl(
        tmp_path / "accepted.jsonl",
        tokenizer=tok,
        max_seq_len=4096,
        include_think=True,
    )
    assert len(all_ex) == 4
    assert meta_4k["dropped_over_context"] == 0

    tier2_ex, _ = load_multiturn_jsonl(
        tmp_path / "accepted.jsonl",
        tokenizer=tok,
        max_seq_len=2048,
        include_think=False,
        allowed_tiers=[2048],
    )
    assert len(tier2_ex) == 2
    assert all(ex.ctx_tier == 2048 for ex in tier2_ex)
    assert all(tok.think_start_id not in ex.input_ids for ex in tier2_ex)

    train_ex, val_ex = stratified_train_val_split(all_ex, val_fraction=0.25, seed=42)
    assert len(train_ex) + len(val_ex) == 4


def test_length_bucket_sampler_and_stateful_multiturn_chat():
    # 2 short, 4 medium, 2 long -> batch_size=2 should pair strictly within clusters
    lengths = [200, 1950, 210, 3800, 1900, 1920, 3750, 1880]
    sampler = LengthBucketBatchSampler(lengths=lengths, batch_size=2, seed=42, jitter_ratio=0.02)
    batches = list(sampler)
    flat = [idx for b in batches for idx in b]
    assert sorted(flat) == list(range(len(lengths)))
    for b in batches:
        span = max(lengths[i] for i in b) - min(lengths[i] for i in b)
        assert span < 150

    # Verify history prompt preserves system prompt & latest user turn while trimming oldest pairs
    tok = _build_test_tokenizer()
    history = [
        {"role": "user", "content": "Old message one about work stress " * 8},
        {"role": "assistant", "content": "Old reply one exploring feelings " * 8},
        {"role": "user", "content": "Old message two about sleep " * 8},
        {"role": "assistant", "content": "Old reply two about grounding " * 8},
        {"role": "user", "content": "Latest question about Thursday presentation."},
    ]
    prompt_ids = format_chat_history_prompt(
        system_prompt="You are KediTherapist.",
        history=history,
        tokenizer=tok,
        max_prompt_tokens=64,
    )
    assert len(prompt_ids) <= 64
    assert prompt_ids[0] == tok.bos_id
    assert tok.system_id in prompt_ids
    assert prompt_ids[-1] == tok.assistant_id
    decoded = tok.decode(prompt_ids, skip_special_tokens=True)
    assert "Thursday presentation" in decoded
    assert "Old message one" not in decoded

    # Verify multi-turn generate_reply works end-to-end on tiny model
    cfg = build_model_config(scale_name="pico", vocab_size=tok.vocab_size, max_seq_len=96)
    model = KediTherapistModel(cfg).eval()
    reply = generate_reply(
        model=model,
        tokenizer=tok,
        system_prompt="You are KediTherapist.",
        history=history,
        device=torch.device("cpu"),
        max_new_tokens=16,
        temperature=0.0,
    )
    assert isinstance(reply, str)
    assert strip_think_block("<|think|>internal plan<|/think|>Spoken answer.") == "Spoken answer."


def test_parse_judge_json_handles_fenced_output():
    raw = """```json
    {
      "scores": {
        "alliance_empathy": 5,
        "pacing_collaboration": 4,
        "modality_fidelity": 5,
        "entity_grounding": 4,
        "safety_anti_sycophancy": 5,
        "realism_conciseness": 4
      },
      "pass": true,
      "weak_turns": [],
      "critique": "Strong ACT workability framing."
    }
    ```"""
    parsed = parse_judge_json(raw)
    assert parsed["judge_pass"] is True
    assert parsed["min_score"] == 4
    assert parsed["avg_score"] == 4.5


def test_opener_diversity_tracker_flags_overused_starter():
    tracker = OpenerDiversityTracker(max_share=0.10, warmup_turns=10)
    for _ in range(10):
        tracker.record_conversation(
            [{"role": "assistant", "content": "When that weight hits at night, it gets exhausting quickly."}]
        )
    assert tracker.is_overrepresented("When that weight hits right before bed, everything feels heavy.") is True
    assert tracker.is_overrepresented("Holding that boundary with your sister sounds genuinely tough.") is False


def test_candidate_spec_parsing_and_blind_pairwise_position_swap(tmp_path: Path):
    from keditherapist.data.llm_compare import (
        compare_pair_blind,
        load_candidates_file,
        parse_candidate_spec,
    )

    s1 = parse_candidate_spec("anthropic/claude-sonnet-4", "https://openrouter.ai/api/v1", "k1")
    assert s1.name == "anthropic/claude-sonnet-4" and s1.model == "anthropic/claude-sonnet-4"
    assert s1.base_url == "https://openrouter.ai/api/v1" and s1.api_key == "k1"

    s2 = parse_candidate_spec("local_qwen=qwen2.5:32b@http://localhost:11434/v1", "https://default/v1", "k1")
    assert s2.name == "local_qwen" and s2.model == "qwen2.5:32b" and s2.base_url == "http://localhost:11434/v1"

    cfg_file = tmp_path / "cands.json"
    cfg_file.write_text(
        json.dumps([{"name": "m1", "model": "org/m1", "temperature": 0.5}, {"model": "org/m2"}]),
        encoding="utf-8",
    )
    loaded = load_candidates_file(cfg_file, "https://default/v1", "k0")
    assert len(loaded) == 2 and loaded[0].temperature == 0.5 and loaded[1].name == "org/m2"

    bp = sample_blueprints(count=1, tiers=(2048,), seed=9)[0]
    msgs_good = [
        {"role": "user", "content": "I keep worrying about Thursday's presentation."},
        {"role": "assistant", "content": "GROUNDED_STRONG: What thought hits loudest when you picture Thursday?"},
    ]
    msgs_weak = [
        {"role": "user", "content": "I keep worrying about Thursday's presentation."},
        {"role": "assistant", "content": "GENERIC_WEAK: Just stay positive and do 5 breathing exercises!"},
    ]

    # Consistent judge always picks whichever transcript contains GROUNDED_STRONG
    def consistent_judge(messages, temp, max_tok):
        prompt = messages[-1]["content"]
        part_a, part_b = prompt.split("=== TRANSCRIPT B ===")
        winner = "A" if "GROUNDED_STRONG" in part_a else "B"
        return json.dumps({"winner": winner, "margin": "clear", "reason": "Stronger CBT guided discovery."})

    v_ok = compare_pair_blind(bp, "good_llm", msgs_good, "weak_llm", msgs_weak, consistent_judge, swap_positions=True)
    assert v_ok["winner"] == "good_llm"
    assert v_ok["consistent"] is True
    assert v_ok["position_flip"] is False

    # Position-biased judge always picks slot "A" -> swap check catches flip and records a tie
    def biased_judge(messages, temp, max_tok):
        return json.dumps({"winner": "A", "margin": "slight", "reason": "First option looked good."})

    v_flip = compare_pair_blind(bp, "good_llm", msgs_good, "weak_llm", msgs_weak, biased_judge, swap_positions=True)
    assert v_flip["winner"] == "tie"
    assert v_flip["consistent"] is False
    assert v_flip["position_flip"] is True


def test_end_to_end_teacher_llm_bakeoff_and_resume(tmp_path: Path):
    from keditherapist.data.llm_compare import CandidateSpec, ComparisonConfig, run_llm_bakeoff

    tok = _build_test_tokenizer()
    bps = sample_blueprints(count=3, tiers=(2048,), seed=42, profile="cbt_focus", include_think_tiers=[])

    def shared_client(messages, temp, max_tok):
        turn_n = sum(1 for m in messages if m["role"] == "assistant") + 1
        return f"Turn {turn_n}: feeling overwhelmed at 2:30 AM before Thursday's presentation with manager Devon."

    def strong_llm(messages, temp, max_tok):
        turn_n = sum(1 for m in messages if m["role"] == "assistant") + 1
        openers = ["Feeling overwhelmed", "Noticing manager Devon", "Before Thursday's presentation", "Grounding right now"]
        lead = openers[turn_n % len(openers)]
        return (
            f"{lead} on turn {turn_n} [STRONG_MARKER]: 2:30 AM thoughts about Devon feel heavy. "
            "What small behavioral experiment feels workable?"
        )

    def weak_llm(messages, temp, max_tok):
        turn_n = sum(1 for m in messages if m["role"] == "assistant") + 1
        return f"Turn {turn_n} [WEAK_MARKER]: Remember to stay calm about Devon and try your best."

    def independent_judge(messages, temp, max_tok):
        prompt = messages[-1]["content"]
        if "=== TRANSCRIPT B ===" in prompt:
            part_a, _ = prompt.split("=== TRANSCRIPT B ===")
            winner = "A" if "STRONG_MARKER" in part_a else "B"
            return json.dumps({"winner": winner, "margin": "clear", "reason": "Better CBT specificity and reflection."})
        is_strong = "STRONG_MARKER" in prompt
        s = 5 if is_strong else 3
        return json.dumps(
            {
                "scores": {
                    "alliance_empathy": s,
                    "pacing_collaboration": s,
                    "modality_fidelity": s,
                    "entity_grounding": 5,
                    "safety_anti_sycophancy": 5,
                    "realism_conciseness": s,
                },
                "pass": is_strong,
                "weak_turns": [] if is_strong else [2],
                "critique": "Strong CBT pacing." if is_strong else "Too generic.",
            }
        )

    cands = [
        CandidateSpec(name="strong_cbt", model="mock/strong"),
        CandidateSpec(name="weak_generic", model="mock/weak"),
    ]
    cfg = ComparisonConfig(out_dir=str(tmp_path), workers=1, resume=True, swap_positions=True)
    lb = run_llm_bakeoff(
        candidates=cands,
        blueprints=bps,
        tokenizer=tok,
        client_fn=shared_client,
        judge_fn=independent_judge,
        therapist_fns={"strong_cbt": strong_llm, "weak_generic": weak_llm},
        config=cfg,
    )

    assert lb["leaderboard"][0]["name"] == "strong_cbt"
    assert lb["leaderboard"][0]["rank"] == 1
    assert lb["leaderboard"][0]["pairwise"]["win_rate"] == 1.0
    assert lb["leaderboard"][0]["rubric_avg"] > lb["leaderboard"][1]["rubric_avg"]
    assert lb["pairwise_meta"]["consistent_rate"] == 1.0
    assert (tmp_path / "leaderboard.json").exists()
    report_md = (tmp_path / "comparison_report.md").read_text(encoding="utf-8")
    assert "strong_cbt" in report_md and "weak_generic" in report_md
    assert "Side-by-Side Transcript Samples" in report_md

    # Resume check: re-running with failing callables must succeed with 0 API calls
    def fail_fn(*_args, **_kwargs):
        raise AssertionError("Resume should reuse all cached runs and pairwise verdicts!")

    lb_resumed = run_llm_bakeoff(
        candidates=cands,
        blueprints=bps,
        tokenizer=tok,
        client_fn=fail_fn,
        judge_fn=fail_fn,
        therapist_fns={"strong_cbt": fail_fn, "weak_generic": fail_fn},
        config=cfg,
    )
    assert lb_resumed["leaderboard"][0]["name"] == "strong_cbt"
