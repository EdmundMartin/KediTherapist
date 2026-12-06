#!/usr/bin/env bash
# Runs inside a RunPod pod (started by cloud.py launch). Sets up KediTherapist at a fixed commit, fetches
# the dataset from a private Hugging Face dataset repo, resumes from any checkpoint already synced for this
# run, trains (or runs a custom KT_CMD such as SFT), and syncs checkpoints + logs to a private Hugging Face
# model repo every KT_SYNC_MINUTES. Terminates the pod at the end.
#
# Environment (set by cloud.py): KT_REPO KT_REF KT_RUN KT_DATA_REPO KT_DATA_NAME KT_RUNS_REPO KT_TRAIN_ARGS
#   KT_SYNC_MINUTES KT_MAX_HOURS KT_AUTOTERMINATE KT_CMD HF_TOKEN; RunPod provides RUNPOD_POD_ID and a
#   pod-scoped RUNPOD_API_KEY.
set -uo pipefail
mkdir -p /workspace && cd /workspace
exec > >(tee -a /workspace/bootstrap.log) 2>&1
log() { echo "[keditherapist $(date -u +%H:%M:%S)] $*"; }
log "pod ${RUNPOD_POD_ID:-?} starting run ${KT_RUN} at ${KT_REF}"

DONE=/workspace/.keditherapist-done  # container disk survives restarts: marks a run that already finished

terminate() {
  # The pod's own log vanishes with it, so keep a copy in the runs repo (the only record of a failed start-up).
  python - <<'EOF' || log "could not upload bootstrap.log"
import os
from huggingface_hub import HfApi
run = os.environ["KT_RUN"]
HfApi().upload_file(path_or_fileobj="/workspace/bootstrap.log", path_in_repo=f"{run}/bootstrap.log",
                    repo_id=os.environ["KT_RUNS_REPO"], commit_message=f"{run}: bootstrap log ({os.environ.get('RUNPOD_POD_ID', '?')})")
EOF
  [ "${KT_AUTOTERMINATE:-1}" = "1" ] || { log "auto-terminate off; pod left running"; return; }
  log "terminating pod ${RUNPOD_POD_ID:-?} (pod API key $([ -n "${RUNPOD_API_KEY:-}" ] && echo present || echo MISSING))"
  # The pod-scoped key works with the GraphQL API (what runpodctl uses); the REST call is a fallback.
  curl -fsS -X POST "https://api.runpod.io/graphql?api_key=${RUNPOD_API_KEY:-}" -H "Content-Type: application/json" \
      -d "{\"query\": \"mutation { podTerminate(input: {podId: \\\"${RUNPOD_POD_ID:-}\\\"}) }\"}" | tee /dev/stderr \
      | grep -q '"errors"' && log "GraphQL terminate returned errors" || { sleep 60; log "terminate requested"; }
  curl -fsS -X DELETE "https://rest.runpod.io/v1/pods/${RUNPOD_POD_ID:-}" -H "Authorization: Bearer ${RUNPOD_API_KEY:-}" \
    || log "REST terminate failed too: stop it with cloud.py terminate"
}

# The container is restarted whenever this script exits. If the run already finished here, don't redo
# set-up or sync: try to terminate again, then idle rather than loop (cloud.py watch can terminate it).
if [ -f "$DONE" ]; then
  log "run ${KT_RUN} already finished on this pod"
  terminate
  log "still running after terminate attempts; idling (terminate with cloud.py)"
  exec sleep infinity
fi

command -v git >/dev/null && command -v curl >/dev/null || { apt-get update -qq && apt-get install -y -qq git curl >/dev/null; }
[ -d KediTherapist/.git ] || git clone -q "$KT_REPO" KediTherapist
cd KediTherapist && git fetch -q origin && git checkout -q "$KT_REF" || { log "cannot check out $KT_REF"; terminate; exit 1; }
pip install -q --root-user-action=ignore numpy pyarrow "tokenizers>=0.23.2" "huggingface-hub>=1.33" safetensors gguf
nvidia-smi || log "nvidia-smi failed"
python -c "import torch; print('torch', torch.__version__, '| gpu', torch.cuda.get_device_name(0))" || { log "CUDA check failed"; terminate; exit 1; }

export KT_DATA_DIR="data/${KT_DATA_NAME:-}"  # RunPod drops empty env vars, so default it under set -u
if [ -n "${KT_DATA_REPO:-}" ]; then
python - <<'EOF' || { log "data download failed"; terminate; exit 1; }
import os
from huggingface_hub import snapshot_download
snapshot_download(os.environ["KT_DATA_REPO"], repo_type="dataset", local_dir=os.environ["KT_DATA_DIR"])
print("dataset ready:", os.environ["KT_DATA_DIR"], sorted(os.listdir(os.environ["KT_DATA_DIR"])))
EOF
else
  log "no dataset repo: skipping the dataset download"
fi

# Resume from anything already synced for this run (a previous pod that died or hit its time limit). Only the
# resume checkpoint, history and log come back: milestones (<run>_step_N.pt) stay in the runs repo.
mkdir -p checkpoints
RESUME=""
python - <<'EOF'
import os, shutil
from huggingface_hub import snapshot_download
run, repo = os.environ["KT_RUN"], os.environ["KT_RUNS_REPO"]
try:
    d = snapshot_download(repo, allow_patterns=[f"{run}/{run}_latest.pt", f"{run}/{run}_history.json", f"{run}/{run}.out"],
                          ignore_patterns=["*.tmp"], local_dir="/workspace/synced")
    src = os.path.join(d, run)
    if os.path.isdir(src):
        for f in os.listdir(src):
            shutil.copy(os.path.join(src, f), os.path.join("checkpoints", f))
        print("restored", sorted(os.listdir(src)))
except Exception as e:  # first run: nothing synced yet
    print("nothing to restore:", type(e).__name__)
EOF
[ -f "checkpoints/${KT_RUN}_latest.pt" ] && RESUME="--resume checkpoints/${KT_RUN}_latest.pt" && log "resuming from synced checkpoint"

sync() {
  python - <<'EOF' || log "sync failed (will retry)"
import os
from huggingface_hub import HfApi
run = os.environ["KT_RUN"]
HfApi().upload_folder(repo_id=os.environ["KT_RUNS_REPO"], folder_path="checkpoints", path_in_repo=run,
                      allow_patterns=[f"{run}.*", f"{run}_*"], ignore_patterns=["*.tmp"], commit_message=f"{run}: sync")
EOF
}
( while sleep $(( ${KT_SYNC_MINUTES:-30} * 60 )); do sync; done ) &
SYNC_PID=$!

if [ -n "${KT_CMD:-}" ]; then  # a custom job (e.g. sft.py, evals, etc.) instead of pretraining
  log "command: ${KT_CMD}"
  timeout --signal=INT --kill-after=600 "$(( ${KT_MAX_HOURS:-48} * 3600 ))" bash -c "${KT_CMD}" 2>&1 | tee -a "checkpoints/${KT_RUN}.out"
else
  log "main.py --mode train --data-dir ${KT_DATA_DIR} ${KT_TRAIN_ARGS} --out-dir checkpoints --run-name ${KT_RUN} ${RESUME}"
  # SIGINT at the time limit: the trainer finishes its step, saves <run>_latest.pt and exits, then the final sync.
  # shellcheck disable=SC2086
  timeout --signal=INT --kill-after=600 "$(( ${KT_MAX_HOURS:-48} * 3600 ))" \
    python -u -W ignore main.py --mode train --data-dir "${KT_DATA_DIR}" ${KT_TRAIN_ARGS} \
      --out-dir checkpoints --run-name "${KT_RUN}" ${RESUME} \
    2>&1 | tee -a "checkpoints/${KT_RUN}.out"
fi
STATUS=${PIPESTATUS[0]}
[ "$STATUS" = "124" ] && log "hit the ${KT_MAX_HOURS}h limit; resume by launching the same run again"
log "training exited with status ${STATUS}; final sync"
kill "$SYNC_PID" 2>/dev/null
sync
[ "$STATUS" = "0" ] && touch "$DONE"
terminate
[ -f "$DONE" ] && { log "idling after a finished run (terminate with cloud.py)"; exec sleep infinity; }
