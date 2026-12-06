# Supervised Fine-Tuning (SFT) of KediTherapist-nano-base on Psychotherapy-LLM/PsyCoPref.
# Selects the single highest-rated response per unique ID that fits within the 1,024-token context window
# (system prompt + question + response) and trains with assistant-only loss masking.

$ErrorActionPreference = "Stop"

$Python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$BaseCkpt = Join-Path $PSScriptRoot "checkpoints\nano_therapy_cooldown\llama_gqa_nano_therapy_cooldown.pt"
$DataDir = Join-Path $PSScriptRoot "data\therapy_mix"
$OutDir = Join-Path $PSScriptRoot "checkpoints\nano_sft_psycopref"

$ArgsList = @(
    "-u", (Join-Path $PSScriptRoot "sft.py"),
    "--mode", "train",
    "--base-ckpt", $BaseCkpt,
    "--data-dir", $DataDir,
    "--out-dir", $OutDir,
    "--run-name", "llama_gqa_nano_sft",
    "--epochs", "3",
    "--batch-size", "4",
    "--grad-accum", "4",
    "--lr", "3e-4",
    "--min-lr-ratio", "0.05",
    "--warmup-ratio", "0.05",
    "--weight-decay", "0.01",
    "--eval-every", "200",
    "--eval-batches", "64",
    "--log-every", "25"
)

# Pass through any extra CLI arguments (e.g. --strict-top1, --epochs 2, --system-prompt "...")
if ($args.Count -gt 0) {
    $ArgsList += $args
}

Write-Host "Starting KediTherapist-nano SFT on Psychotherapy-LLM/PsyCoPref..."
& $Python @ArgsList
