# Launch or automatically resume full KediTherapist pico training on AMD ROCm GPU.
# Runs for exact 1 pass over data/therapy_mix/train.bin (1 epoch fineWebTherapy + 4 epochs eBookClean).

$ErrorActionPreference = "Stop"

$Python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$DataDir = Join-Path $PSScriptRoot "data\therapy_mix"
$OutDir = Join-Path $PSScriptRoot "checkpoints\pico_therapy"
$LatestCkpt = Join-Path $OutDir "llama_gqa_pico_therapy_latest.pt"

$ArgsList = @(
    "-u", (Join-Path $PSScriptRoot "main.py"),
    "--mode", "train",
    "--scale", "pico",
    "--data-dir", $DataDir,
    "--out-dir", $OutDir,
    "--run-name", "llama_gqa_pico_therapy",
    "--batch-size", "4",
    "--grad-accum", "4",
    "--lr", "2.5e-3",
    "--eval-every", "500",
    "--save-every", "500",
    "--logit-softcap", "30.0"
)

if (Test-Path $LatestCkpt) {
    Write-Host "Resuming from $LatestCkpt ..."
    $ArgsList += @("--resume", $LatestCkpt)
} else {
    Write-Host "Starting fresh KediTherapist pico training..."
}

& $Python @ArgsList
