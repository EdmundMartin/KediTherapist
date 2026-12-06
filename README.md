# KediTherapist

Dense Llama-style Grouped-Query Attention (GQA) language model replicated from `ChonkyKedi` (`llama_gqa`), trained from scratch on therapy, psychology, counseling, and relationship corpora (`fineWebTherapy` + `eBookClean`) on local AMD ROCm (`gfx1150`).

## Architecture (`llama_gqa`)

- **Pre-norm RMSNorm** (`eps = 1e-6`, fp32 accumulation)
- **Grouped-Query Attention (GQA)** with **QK-Norm** and **RoPE + YaRN** context extension (`theta = 10000`)
- **SwiGLU MLP** (`d_ff ≈ 8/3 * d_model`, rounded up to a multiple of 64)
- **Tied input/output embeddings** + **logit soft-capping** (`30.0 * tanh(logits / 30.0)`)
- **32,768-vocab Byte-Level BPE tokenizer** trained on the therapy corpus with individual digit splitting and chat/reasoning/tool-calling special tokens (`<|bos|>`, `<|eos|>`, `<|user|>`, `<|assistant|>`, `<|think|>`, `<|tool_call|>`, etc.)
- **Scaling ladder** (with native context window & RoPE base per tier):
  - `pico` (12.8M total / 4.4M non-emb): `seq_len=1024`, `rope_theta=10,000`
  - `nano` (25.2M total / 12.6M non-emb): `seq_len=1024`, `rope_theta=10,000`
  - `micro` (45.0M total / 28.2M non-emb): `seq_len=2048`, `rope_theta=50,000`
  - `mini` (72.6M total / 51.6M non-emb): `seq_len=2048`, `rope_theta=50,000`
  - `small` (138.4M total / 113.3M non-emb): `seq_len=4096`, `rope_theta=100,000`
  - `base` (299.4M total / 265.9M non-emb): `seq_len=4096`, `rope_theta=100,000`
  - `medium` (1.13B total / 1.06B non-emb): `seq_len=8192`, `rope_theta=500,000`
  - `large` (2.92B total / 2.82B non-emb): `seq_len=8192`, `rope_theta=500,000`

## Setup (Windows AMD ROCm — Radeon 890M / gfx1150)

```powershell
& "C:\Users\edmar\AppData\Local\Python\pythoncore-3.12-64\python.exe" -m venv .venv
.venv\Scripts\python -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "torch[device-gfx1150]==2.13.0+rocm10.0.0"
.venv\Scripts\python -m pip install numpy "tokenizers>=0.23.2" pyarrow safetensors pytest
```

Verify GPU detection:

```powershell
.venv\Scripts\python main.py --mode check-gpu
.venv\Scripts\python main.py --mode scaling-table
```

## 1. Prepare Dataset & Train 32K Therapy BPE Tokenizer

Builds `data/therapy_mix/`:
- **1 epoch** of `fineWebTherapy` (deduplicated across subsets, `.parquet.tmp` ignored, tail shard held out for `val_fineweb_therapy.bin`)
- **4 epochs** of `eBookClean` (book-level 5% validation split into `val_ebook_clean.bin`, training books freshly shuffled per epoch and interleaved evenly across `fineWebTherapy`)

```powershell
.venv\Scripts\python -u prepare_data.py --ebook-epochs 4 --vocab-size 32768 --out-dir data/therapy_mix
```

## 2. Train `pico` Locally on ROCm GPU

Omitting `--steps` automatically trains for **exact 1 pass over `train.bin`** (1 epoch `fineWebTherapy` + 4 epochs `eBookClean`) with WSD learning rate schedule (`warmup=3%`, `decay=15%`), `bf16` autocast, and per-source validation loss tracking:

```powershell
# Launch or auto-resume via helper script:
.\train_pico.ps1

# Or invoke directly:
.venv\Scripts\python -u main.py --mode train --scale pico --data-dir data/therapy_mix --batch-size 4 --grad-accum 4 --lr 2.5e-3 --eval-every 500 --save-every 500 --logit-softcap 30.0
```

To resume after an interruption (Ctrl-C saves cleanly):

```powershell
.venv\Scripts\python -u main.py --mode train --scale pico --seq-len 1024 --data-dir data/therapy_mix --batch-size 4 --grad-accum 4 --lr 2.5e-3 --eval-every 500 --save-every 500 --logit-softcap 30.0 --resume checkpoints/pico_therapy/llama_gqa_pico_therapy_latest.pt
```

To branch an early WSD cosine cooldown from any plateau checkpoint (writes to `checkpoints/pico_therapy_cooldown/` by default so plateau checkpoints stay untouched):

```powershell
.venv\Scripts\python -u main.py --mode train --scale pico --data-dir data/therapy_mix --batch-size 4 --grad-accum 4 --lr 2.5e-3 --min-lr-ratio 0.1 --eval-every 250 --save-every 500 --logit-softcap 30.0 --resume checkpoints/pico_therapy/llama_gqa_pico_therapy_latest.pt --cooldown-steps 4000
```

## 3. Evaluate, Benchmark & Generate

Use `--device cpu` to score checkpoints safely while GPU training is running:

```powershell
# Validation loss on all held-out sets
.venv\Scripts\python main.py --mode val-loss --device cpu --data-dir data/therapy_mix --resume checkpoints/pico_therapy/llama_gqa_pico_therapy_step_1000.pt

# Zero-shot Cloze benchmarks (default): BLiMP, SciQ-Psych, MMLU HS & Prof Psychology, SocialIQA
.venv\Scripts\python -u main.py --mode bench --device cpu --batch-size 16 --data-dir data/therapy_mix --resume checkpoints/pico_therapy/llama_gqa_pico_therapy_step_1000.pt

# Or pick specific benchmarks / compare --prompt-style qa vs cloze (add --full-blimp for all 67K BLiMP pairs; hellaswag also supported)
.venv\Scripts\python -u main.py --mode bench --device cpu --prompt-style cloze --benchmarks blimp sciq_psych mmlu_hs_psych mmlu_prof_psych --resume checkpoints/pico_therapy/llama_gqa_pico_therapy_step_1000.pt

# Sample text generation
.venv\Scripts\python main.py --mode generate --device cpu --data-dir data/therapy_mix --resume checkpoints/pico_therapy/llama_gqa_pico_therapy_step_1000.pt --prompt "In cognitive behavioral therapy, "
```

## 4. Supervised Fine-Tuning (SFT) & Multi-Turn CBT/ACT Chat

### A. Single-Turn SFT on PsyCoPref

Fine-tunes a pretrained checkpoint on [`Psychotherapy-LLM/PsyCoPref`](https://huggingface.co/datasets/Psychotherapy-LLM/PsyCoPref), picking the single highest-rated `chosen` response per unique `ID` (by 7-axis clinical rating) where `<|bos|><|system|>...<|user|>...<|assistant|>...<|eos|>` fits within the model's context window, with assistant-only cross-entropy loss masking:

```powershell
# Launch nano SFT (3 epochs, saves _best.pt on held-out PsyCoPref/test):
.\train_nano_sft.ps1

# Or invoke directly (add --strict-top1 to drop IDs whose #1 candidate exceeds context):
.venv\Scripts\python -u sft.py --mode train --base-ckpt checkpoints/nano_therapy_cooldown/llama_gqa_nano_therapy_cooldown.pt

# Stateful multi-turn interactive chat (or single prompt; supports /reset and /history):
.venv\Scripts\python sft.py --mode chat --ckpt checkpoints/nano_sft_psycopref/llama_gqa_nano_sft_best.pt --prompt "I feel overwhelmed at work lately and cannot sleep."
```

### B. Multi-Turn CBT / ACT / Common-Factors / Safety SFT Pipeline (Tier 2: 2048 & Tier 3: 4096)

Generates research-grounded multi-turn psychotherapy trajectories using a two-agent simulator with a hidden clinical stage controller (Hill's Exploration→Insight→Action, MI OARS, Beckian CBT/CTRS-R, Hayes/Harris ACT/ACT-FM, Rupture & Repair, and Crisis Safety/Anti-Sycophancy), exact `KediTokenizer` length gates, and a 6-axis clinical rubric judge against any OpenAI-compatible endpoint (OpenRouter, OpenAI, Gemini OpenAI-compat, vLLM, Ollama, LM Studio):

```powershell
# 1. Preview stratified Tier 2 (2048) + Tier 3 (4096) CBT-focused clinical blueprints (zero API calls):
#    Profiles: cbt_focus (60% CBT / 18% Common Factors / 12% ACT / 10% Safety, default), cbt_pure (72% CBT), balanced_cbt_act
.venv\Scripts\python generate_sft_data.py --mode blueprints --count 100 --tiers 2048 4096 --profile cbt_focus

# 1b. Optional: Head-to-head Teacher-LLM Bake-Off (same blueprints, shared client, independent blind A/B judge):
.venv\Scripts\python -u compare_llms.py --candidates "modelA=provider/model-a" "modelB=provider/model-b" --client-model "provider/client-model" --judge-model "provider/judge-model" --count 16 --tiers 2048 4096 --profile cbt_focus --workers 4

# 2. Generate a pilot batch via an OpenAI-compatible endpoint (resumable):
$env:OPENAI_BASE_URL="https://openrouter.ai/api/v1"
$env:OPENAI_API_KEY="sk-or-..."
$env:OPENAI_MODEL="your-teacher-model"
.venv\Scripts\python -u generate_sft_data.py --mode generate --count 60 --tiers 2048 4096 --workers 4 --out-dir data/sft_multiturn_pilot

# 3. Validate exact KediTokenizer lengths & create stratified train.jsonl / val.jsonl splits:
.venv\Scripts\python generate_sft_data.py --mode validate --input data/sft_multiturn_pilot/accepted.jsonl --max-seq-len 4096 --split-out-dir data/sft_multiturn_pilot

# 4. Train multi-turn SFT (use --dataset mixed to blend concise PsyCoPref anchors; add --include-think for 4K small+):
.venv\Scripts\python -u sft.py --mode train --dataset jsonl --train-jsonl data/sft_multiturn_pilot/train.jsonl --val-jsonl data/sft_multiturn_pilot/val.jsonl --base-ckpt checkpoints/micro_therapy/llama_gqa_micro_therapy.pt --length-bucket --epochs 2 --lr 1.5e-4
```

## 5. Cloud Training on RunPod (`cloud.py`)

Train larger scales (`micro`, `mini`, `small`, …) or run SFT on RunPod GPUs with automatic Hugging Face checkpoint syncing and pod self-termination (ported from `ChonkyKedi`):

1. Copy `.env.example` to `.env` (gitignored) and set `RUNPOD_API_KEY` and a fine-grained `KT_HF_TOKEN` (read access to your private dataset repo, read+write to `edededdy/keditherapist-runs`).
2. Commit and push your repo to GitHub (pods check out the exact `HEAD` commit).
3. Upload your prepared dataset once to a private Hugging Face dataset repo, then launch:

```powershell
# Upload prepared dataset once (private HF dataset repo)
.venv\Scripts\python cloud.py push-data data/therapy_mix --repo edededdy/keditherapist-data-therapy-mix

# Dry-run to inspect the RunPod request payload
.venv\Scripts\python cloud.py launch llama_gqa_micro_therapy --data-repo edededdy/keditherapist-data-therapy-mix --data-name therapy_mix --train-args "--scale micro --batch-size 16 --grad-accum 2 --lr 1.8e-3 --eval-every 500 --save-every 500 --logit-softcap 30.0 --compile" --dry-run

# Launch, monitor logs, pull checkpoints, or terminate
.venv\Scripts\python cloud.py launch llama_gqa_micro_therapy --data-repo edededdy/keditherapist-data-therapy-mix --data-name therapy_mix --train-args "--scale micro --batch-size 16 --grad-accum 2 --lr 1.8e-3 --eval-every 500 --save-every 500 --logit-softcap 30.0 --compile"
.venv\Scripts\python cloud.py list
.venv\Scripts\python cloud.py logs llama_gqa_micro_therapy
.venv\Scripts\python cloud.py pull llama_gqa_micro_therapy
.venv\Scripts\python cloud.py watch llama_gqa_micro_therapy <pod-id>
.venv\Scripts\python cloud.py terminate <pod-id>
```

You can also run custom jobs (such as `sft.py`) on a pod via `--command "..."`.

## 6. Tests

```powershell
.venv\Scripts\python -m pytest -v
```
