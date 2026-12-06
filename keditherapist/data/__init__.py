"""Dataset loading, multi-turn clinical SFT generation, and local therapy corpus building utilities."""

from keditherapist.data.clinical_blueprints import (
    DEFAULT_MULTITURN_SYSTEM_PROMPT,
    DEFAULT_PROFILE,
    MODALITY_PROFILES,
    TIER_SPECS,
    ConversationBlueprint,
    sample_blueprints,
)
from keditherapist.data.dataset import PackedTokenDataset
from keditherapist.data.llm_compare import (
    CandidateSpec,
    ComparisonConfig,
    compare_pair_blind,
    parse_candidate_spec,
    run_llm_bakeoff,
)
from keditherapist.data.multiturn_gen import (
    GenerationConfig,
    OpenAICompatClient,
    generate_multiturn_dataset,
    run_deterministic_gates,
    simulate_conversation,
)
from keditherapist.data.sft_dataset import (
    LengthBucketBatchSampler,
    MultiTurnSFTExample,
    SFTDataset,
    SFTExample,
    format_chat_history_prompt,
    load_multiturn_jsonl,
    tokenize_multiturn_conversation,
)
from keditherapist.data.therapy_builder import (
    TherapyCorpusConfig,
    build_therapy_dataset,
    discover_ebook_jsonl_files,
    discover_fineweb_parquet_files,
)

__all__ = [
    "CandidateSpec",
    "ComparisonConfig",
    "ConversationBlueprint",
    "DEFAULT_MULTITURN_SYSTEM_PROMPT",
    "DEFAULT_PROFILE",
    "GenerationConfig",
    "LengthBucketBatchSampler",
    "MODALITY_PROFILES",
    "MultiTurnSFTExample",
    "OpenAICompatClient",
    "PackedTokenDataset",
    "SFTDataset",
    "SFTExample",
    "TIER_SPECS",
    "TherapyCorpusConfig",
    "build_therapy_dataset",
    "compare_pair_blind",
    "discover_ebook_jsonl_files",
    "discover_fineweb_parquet_files",
    "format_chat_history_prompt",
    "generate_multiturn_dataset",
    "load_multiturn_jsonl",
    "parse_candidate_spec",
    "run_deterministic_gates",
    "run_llm_bakeoff",
    "sample_blueprints",
    "simulate_conversation",
    "tokenize_multiturn_conversation",
]
