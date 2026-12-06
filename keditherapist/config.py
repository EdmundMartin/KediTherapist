"""Configuration definitions for KediTherapist Llama-style GQA models and training."""

from dataclasses import dataclass, field, asdict
from typing import Optional, Dict, Any
import json
import math


@dataclass
class YaRNConfig:
    """Configuration for YaRN (Yet another RoPE extensioN) context window scaling."""
    enabled: bool = False
    scale_factor: float = 1.0           # Context extension factor s = L' / L
    original_max_seq_len: int = 1024    # Base training sequence length L
    beta_fast: float = 32.0             # High-frequency extrapolation threshold
    beta_slow: float = 1.0              # Low-frequency interpolation threshold
    mscale: float = 1.0                 # Attention temperature scaling multiplier
    mscale_all_dim: float = 0.0         # Optional all-dim mscale factor

    def get_mscale(self) -> float:
        if not self.enabled or self.scale_factor <= 1.0:
            return 1.0
        if self.mscale_all_dim > 0:
            return 0.1 * self.mscale_all_dim * math.log(self.scale_factor) + 1.0
        return 0.1 * self.mscale * math.log(self.scale_factor) + 1.0


@dataclass
class ModelConfig:
    """Configuration for the KediTherapist dense Llama-style GQA Transformer."""
    arch_type: str = "llama_gqa"
    scale_name: str = "pico"

    # Core dimensions
    vocab_size: int = 32768
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 4
    n_kv_heads: int = 2
    d_ff: Optional[int] = None          # Defaults to ~8/3 * d_model rounded up to multiple of 64
    max_seq_len: int = 1024

    # Normalization & stability
    norm_eps: float = 1e-6
    qk_norm: bool = True                # QK-Norm stabilizes training across scales (Gemma2/Qwen3/OLMo2)
    tie_word_embeddings: bool = True
    rope_theta: float = 10000.0
    dropout: float = 0.0
    logit_softcap: float = 30.0         # Optional logit soft-capping (0.0 = disabled)

    # YaRN context extension config
    yarn: YaRNConfig = field(default_factory=YaRNConfig)

    # Special token IDs (aligned with KediTokenizer)
    pad_token_id: int = 0
    bos_token_id: int = 1
    eos_token_id: int = 2
    unk_token_id: int = 3
    think_start_id: int = 7
    think_end_id: int = 8
    tool_call_start_id: int = 9
    tool_call_end_id: int = 10
    tool_result_start_id: int = 11
    tool_result_end_id: int = 12

    def __post_init__(self):
        if self.d_ff is None:
            # Standard SwiGLU intermediate size: ~8/3 * d_model rounded up to multiple of 64
            raw_ff = int(2 * (4 * self.d_model) / 3)
            self.d_ff = max(64, ((raw_ff + 63) // 64) * 64)
        if isinstance(self.yarn, dict):
            self.yarn = YaRNConfig(**self.yarn)
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "ModelConfig":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(**data)


# Scaling ladder matching ChonkyKedi dimensions with native context windows & RoPE bases per tier
SCALE_PRESETS: Dict[str, Dict[str, Any]] = {
    "pico": {
        # ~12.8M total / 4.4M non-embedding (vocab 32768): fast local Radeon 890M training
        "d_model": 256,
        "n_layers": 6,
        "n_heads": 4,
        "n_kv_heads": 2,
        "max_seq_len": 1024,
        "rope_theta": 10000.0,
    },
    "nano": {
        # ~25.2M total / 12.6M non-embedding (vocab 32768)
        "d_model": 384,
        "n_layers": 8,
        "n_heads": 6,
        "n_kv_heads": 2,
        "max_seq_len": 1024,
        "rope_theta": 10000.0,
    },
    "micro": {
        # ~45.0M total / 28.2M non-embedding (vocab 32768)
        "d_model": 512,
        "n_layers": 10,
        "n_heads": 8,
        "n_kv_heads": 2,
        "max_seq_len": 2048,
        "rope_theta": 50000.0,
    },
    "mini": {
        # ~72.6M total / 51.6M non-embedding (vocab 32768)
        "d_model": 640,
        "n_layers": 12,
        "n_heads": 10,
        "n_kv_heads": 2,
        "max_seq_len": 2048,
        "rope_theta": 50000.0,
    },
    "small": {
        # ~138.4M total / 113.3M non-embedding (vocab 32768)
        "d_model": 768,
        "n_layers": 18,
        "n_heads": 12,
        "n_kv_heads": 4,
        "max_seq_len": 4096,
        "rope_theta": 100000.0,
    },
    "base": {
        # ~299.4M total / 265.9M non-embedding (vocab 32768)
        "d_model": 1024,
        "n_layers": 24,
        "n_heads": 16,
        "n_kv_heads": 4,
        "max_seq_len": 4096,
        "rope_theta": 100000.0,
    },
    "medium": {
        # ~1.13B total / 1.06B non-embedding (vocab 32768)
        "d_model": 2048,
        "n_layers": 24,
        "n_heads": 16,
        "n_kv_heads": 4,
        "max_seq_len": 8192,
        "rope_theta": 500000.0,
    },
    "large": {
        # ~2.92B total / 2.82B non-embedding (vocab 32768)
        "d_model": 3072,
        "n_layers": 28,
        "n_heads": 24,
        "n_kv_heads": 8,
        "max_seq_len": 8192,
        "rope_theta": 500000.0,
    },
}


def build_model_config(
    scale_name: str = "pico",
    vocab_size: int = 32768,
    max_seq_len: Optional[int] = None,
    arch_type: str = "llama_gqa",
    **overrides: Any,
) -> ModelConfig:
    """Create a ModelConfig from a scale preset (uses the preset's native max_seq_len & rope_theta by default)."""
    if scale_name not in SCALE_PRESETS:
        raise ValueError(f"Unknown scale_name '{scale_name}'. Choose from {list(SCALE_PRESETS.keys())}")
    if arch_type != "llama_gqa":
        raise ValueError(f"Unsupported arch_type '{arch_type}'. KediTherapist uses 'llama_gqa'.")
    params = dict(SCALE_PRESETS[scale_name])
    eff_max_seq_len = max_seq_len if max_seq_len is not None else int(params.get("max_seq_len", 1024))
    params.update(
        arch_type=arch_type,
        scale_name=scale_name,
        vocab_size=vocab_size,
        max_seq_len=eff_max_seq_len,
    )
    if "yarn" not in overrides:
        params["yarn"] = YaRNConfig(original_max_seq_len=eff_max_seq_len)
    params.update(overrides)
    return ModelConfig(**params)


@dataclass
class TrainConfig:
    """Training configuration for KediTherapist pretraining."""
    run_name: str = "llama_gqa_pico_therapy"
    output_dir: str = "checkpoints/pico_therapy"
    batch_size: int = 4
    grad_accum_steps: int = 4
    seq_len: int = 1024
    max_steps: int = 50000
    warmup_steps: int = 1500
    decay_steps: int = 7500             # For WSD (Warmup-Stable-Decay) schedule
    lr_schedule: str = "wsd"            # "wsd" or "cosine"
    learning_rate: float = 2.5e-3
    min_lr_ratio: float = 0.1
    weight_decay: float = 0.1
    max_grad_norm: float = 1.0
    eval_every: int = 500
    eval_batches: int = 32
    log_every: int = 50
    save_every: int = 500
    dtype: str = "bfloat16"             # "bfloat16", "float16", or "float32"
    seed: int = 42
    milestone_every: Optional[int] = None  # Keep <run>_step_N.pt every N steps (None = 2 * save_every, 0 = never)
    keep_pre_decay: bool = True         # Keep <run>_pre_decay.pt at the last constant-LR (WSD) step
    compile: bool = False               # torch.compile the training forward pass
    compile_backend: str = "inductor"   # torch.compile backend ("inductor", "cudagraphs", "aot_eager")
