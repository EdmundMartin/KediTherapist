"""Train KediTherapist on RunPod from this repo (ported from ChonkyKedi's cloud.py).

How it fits together:
  * code     - each pod clones the public GitHub repo at an exact commit (so commit and push first)
  * data     - a private Hugging Face dataset repo (upload once with `push-data`)
  * outputs  - checkpoints, history and logs sync every N minutes to a private Hugging Face model repo
               (default edededdy/keditherapist-runs, one folder per run), so a run survives its pod and resumes
               when launched again; `pull` copies them into checkpoints/<run>/
  * clean-up - the pod terminates itself when training ends (or after --max-hours)

Credentials, in .env (gitignored; see .env.example) or as environment variables, never on the command line:
  RUNPOD_API_KEY  your RunPod API key (Settings -> API Keys)
  KT_HF_TOKEN     a Hugging Face token the pod uses to read the dataset and write checkpoints (CK_HF_TOKEN also
                  accepted as a fallback). Use a fine-grained token limited to the dataset and runs repos: it is
                  stored in the pod's environment on RunPod.

Examples:
    python cloud.py push-data data/therapy_mix --repo edededdy/keditherapist-data-therapy-mix
    python cloud.py launch llama_gqa_micro_therapy --data-repo edededdy/keditherapist-data-therapy-mix \\
        --data-name therapy_mix --train-args "--scale micro --batch-size 16 --grad-accum 2 --lr 1.8e-3 \\
        --eval-every 500 --save-every 500 --logit-softcap 30.0 --compile"
    python cloud.py list
    python cloud.py logs llama_gqa_micro_therapy            # tail of the synced training log
    python cloud.py pull llama_gqa_micro_therapy            # checkpoints + history + log -> checkpoints/<run>/
    python cloud.py terminate <pod-id>
    python cloud.py watch llama_gqa_micro_therapy <pod-id>  # terminates the pod after the run ends, if it didn't itself
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

API = "https://api.runpod.io/v2"
DEFAULT_REPO_URL = "https://github.com/EdmundMartin/KediTherapist.git"
DEFAULT_IMAGE = "pytorch/pytorch:2.9.1-cuda12.8-cudnn9-devel"
DEFAULT_RUNS_REPO = "edededdy/keditherapist-runs"
CUDA_VERSIONS = ["13.0", "12.9", "12.8", "12.7", "12.6", "12.5", "12.4", "12.3", "12.2", "12.1", "12.0", "11.8"]
LAUNCHES = Path("checkpoints/cloud_launches.jsonl")  # local record of what was launched (checkpoints/ is gitignored)


def load_dotenv(path: Path = Path(__file__).resolve().parent / ".env") -> None:
    """KEY=VALUE lines from .env (gitignored) into the environment; variables already set win."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        value = value.strip().strip('"').strip("'")
        if value and key.strip() not in os.environ:
            os.environ[key.strip()] = value


def runpod(method: str, path: str, body: dict | None = None) -> dict | list:
    key = os.environ.get("RUNPOD_API_KEY")
    if not key:
        raise SystemExit("set RUNPOD_API_KEY (RunPod -> Settings -> API Keys)")
    req = urllib.request.Request(
        f"{API}{path}",
        method=method,
        data=json.dumps(body).encode() if body is not None else None,
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            # Cloudflare in front of the API blocks urllib's default UA (error 1010)
            "User-Agent": "keditherapist-cloud/1.0",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            raw = r.read()
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as e:
        raise SystemExit(f"RunPod API {method} {path} failed: {e.code} {e.read().decode(errors='replace')[:500]}")


def git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()


def resolve_repo_urls(repo_url_override: str | None = None) -> tuple[str, str]:
    """Return `(clone_url, raw_github_base_url)` from override, `KT_REPO_URL`, `git origin`, or default."""
    url = repo_url_override or os.environ.get("KT_REPO_URL")
    if not url:
        try:
            url = git("remote", "get-url", "origin")
        except (subprocess.CalledProcessError, FileNotFoundError):
            url = DEFAULT_REPO_URL

    # Normalize git@github.com:owner/repo(.git) -> https://github.com/owner/repo.git
    ssh_match = re.match(r"^git@github\.com:([^/]+/[^/]+?)(?:\.git)?$", url)
    if ssh_match:
        slug = ssh_match.group(1)
        return f"https://github.com/{slug}.git", f"https://raw.githubusercontent.com/{slug}"

    https_match = re.match(r"^https?://github\.com/([^/]+/[^/]+?)(?:\.git)?/?$", url)
    if https_match:
        slug = https_match.group(1)
        return f"https://github.com/{slug}.git", f"https://raw.githubusercontent.com/{slug}"

    raise SystemExit(f"Unsupported GitHub repo URL '{url}'; expected https://github.com/<owner>/<repo>.git")


def pushed_commit(allow_dirty: bool, dry_run: bool = False) -> str:
    """The commit pods will run: must be committed and on GitHub, or they'd run different code."""
    try:
        dirty = bool(git("status", "--porcelain", "--untracked-files=no"))
        head = git("rev-parse", "HEAD")
    except (subprocess.CalledProcessError, FileNotFoundError):
        if dry_run:
            print("(dry run: not a git repository yet; a real launch requires git init/commit/push to GitHub)")
            return "HEAD"
        raise SystemExit("not a git repository: initialize git, commit, and push to GitHub before launching a pod")

    if dirty and not allow_dirty and not dry_run:
        raise SystemExit("uncommitted changes to tracked files: commit and push them first (or --allow-dirty)")
    try:
        git("fetch", "-q", "origin")
        on_github = bool(git("branch", "-r", "--contains", head))
    except subprocess.CalledProcessError:  # no remote yet
        on_github = False
    if not on_github:
        if not dry_run:
            raise SystemExit(f"commit {head[:8]} isn't on GitHub yet: git push first")
        print(f"(dry run: commit {head[:8]} isn't on GitHub yet; a real launch would refuse)")
    return head


def hf_token() -> str:
    tok = os.environ.get("KT_HF_TOKEN") or os.environ.get("CK_HF_TOKEN")
    if not tok:
        raise SystemExit(
            "set KT_HF_TOKEN (or CK_HF_TOKEN) to a fine-grained Hugging Face token with read access to the "
            "dataset repo and write access to the runs repo (it is stored in the pod's environment on RunPod)"
        )
    return tok


def cmd_push_data(a) -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(a.repo, repo_type="dataset", private=True, exist_ok=True)
    print(f"uploading {a.dir} -> {a.repo} (private dataset); resumable, re-run if interrupted")
    if hasattr(api, "upload_large_folder"):  # huggingface_hub 1.x
        api.upload_large_folder(repo_id=a.repo, repo_type="dataset", folder_path=a.dir)
    else:  # 2.x: upload_folder streams via hf_xet, commits in batches and resumes when re-run
        api.upload_folder(
            repo_id=a.repo,
            repo_type="dataset",
            folder_path=a.dir,
            commit_message=f"Upload {Path(a.dir).name}",
        )
    print("done")


def build_launch_body(a, ref: str, repo_url: str, raw_url: str, gpu_id: str | None = None) -> tuple[dict, dict]:
    """Build `(pod_request_body, redacted_display_body)` for RunPod REST API v2 (`POST /v2/pods`)."""
    if not a.command and not (a.data_repo and a.data_name and a.train_args):
        raise SystemExit("give --data-repo, --data-name and --train-args (a training run), or --command")
    env = {
        "KT_REPO": repo_url,
        "KT_REF": ref,
        "KT_RUN": a.run,
        "KT_DATA_REPO": a.data_repo,
        "KT_DATA_NAME": a.data_name,
        "KT_RUNS_REPO": a.runs_repo,
        "KT_TRAIN_ARGS": a.train_args,
        "KT_SYNC_MINUTES": str(a.sync_minutes),
        "KT_MAX_HOURS": str(a.max_hours),
        "KT_AUTOTERMINATE": "0" if a.keep_pod else "1",
        "KT_CMD": a.command or "",
    }
    start = (
        "(command -v curl >/dev/null || (apt-get update -qq && apt-get install -y -qq curl)) && "
        f"curl -fsSL {raw_url}/{ref}/cloud/bootstrap.sh -o /tmp/bootstrap.sh && bash /tmp/bootstrap.sh"
    )
    selected_gpu = gpu_id or (a.gpu[0] if isinstance(a.gpu, list) else a.gpu)
    gpu_cfg: dict = {"id": selected_gpu, "count": 1}
    if a.min_cuda:
        gpu_cfg["minCudaVersion"] = a.min_cuda

    body: dict = {
        "name": f"keditherapist-{a.run}",
        "image": a.image,
        "cloud": a.cloud,
        "disk": a.disk,
        "gpu": gpu_cfg,
        "entrypoint": ["bash", "-lc"],
        "cmd": [start],
        "env": env,
    }
    if getattr(a, "data_centers", None):
        body["dataCenterIds"] = a.data_centers
    shown = {**body, "env": {**env, "HF_TOKEN": "<KT_HF_TOKEN>"}}
    return body, shown


def _list_pods() -> list[dict]:
    res = runpod("GET", "/pods")
    if isinstance(res, dict):
        return list(res.get("pods") or [])
    return list(res or [])


def cmd_launch(a) -> None:
    ref = pushed_commit(a.allow_dirty, a.dry_run)
    repo_url, raw_url = resolve_repo_urls(a.repo_url)
    gpu_choices = a.gpu if isinstance(a.gpu, list) else [a.gpu]
    body, shown = build_launch_body(a, ref=ref, repo_url=repo_url, raw_url=raw_url, gpu_id=gpu_choices[0])
    if a.dry_run:
        print(json.dumps(shown, indent=2))
        return
    token = hf_token()
    from huggingface_hub import HfApi

    HfApi().create_repo(a.runs_repo, private=True, exist_ok=True)

    pod = None
    last_err = None
    for gpu_id in gpu_choices:
        body, shown = build_launch_body(a, ref=ref, repo_url=repo_url, raw_url=raw_url, gpu_id=gpu_id)
        body["env"]["HF_TOKEN"] = token
        try:
            pod = runpod("POST", "/pods", body)
            break
        except SystemExit as e:
            last_err = e
            if len(gpu_choices) > 1:
                print(f"GPU '{gpu_id}' unavailable ({e}); trying next GPU...", flush=True)
    if pod is None:
        raise last_err or SystemExit("Failed to launch pod")

    gpu_name = (pod.get("gpu") or {}).get("id") or (pod.get("gpu") or {}).get("displayName") or gpu_choices[0]
    cost = pod.get("cost") if pod.get("cost") is not None else pod.get("costPerHr", "?")
    LAUNCHES.parent.mkdir(exist_ok=True)
    with LAUNCHES.open("a", encoding="utf-8") as f:
        f.write(
            json.dumps(
                {
                    "pod": pod.get("id"),
                    "run": a.run,
                    "ref": ref,
                    "gpu": gpu_name,
                    "cost_per_hr": cost,
                    "request": shown,
                }
            )
            + "\n"
        )
    print(f"launched pod {pod.get('id')} for run {a.run} at {ref[:8]}: {gpu_name}, ${cost}/hr")
    print(f"  checkpoints + logs sync to https://huggingface.co/{a.runs_repo}/tree/main/{a.run} every {a.sync_minutes} min")
    print(f"  follow: python cloud.py logs {a.run}   |   stop: python cloud.py terminate {pod.get('id')}")


def cmd_list(_a) -> None:
    pods = _list_pods()
    if not pods:
        print("no pods")
    for p in pods:
        status = p.get("status") or p.get("desiredStatus", "?")
        gpu_name = (p.get("gpu") or {}).get("id") or (p.get("gpu") or {}).get("displayName", "")
        cost = p.get("cost") if p.get("cost") is not None else p.get("costPerHr", "?")
        print(f"{p['id']:16s} {status:12s} {p.get('name', ''):32s} {gpu_name:24s} ${cost}/hr")


def cmd_terminate(a) -> None:
    runpod("DELETE", f"/pods/{a.pod}")
    print(f"terminated {a.pod} (synced checkpoints stay in the runs repo)")


def _run_finished(run: str, runs_repo: str) -> bool:
    """True once the final checkpoint <run>.pt (written only when training completes) has synced."""
    from huggingface_hub import HfApi

    try:
        return HfApi().file_exists(runs_repo, f"{run}/{run}.pt")
    except Exception:  # nothing synced yet
        return False


def cmd_squash_watch(a) -> None:
    """Keep the runs repo's storage to ~one copy of each checkpoint: squash its history right after each new sync.

    Every sync is a new commit and Hugging Face keeps every old version of <run>_latest.pt.
    Squashing only happens just after a *new* sync commit appears: a pod syncs only once it has trained for
    --sync-minutes, so this never lands during a pod's start-up download. Uses your own HF login, and needs this
    PC awake. Squashing permanently deletes the repo's old versions.
    """
    import time
    from huggingface_hub import HfApi

    api = HfApi()
    seen = api.list_repo_commits(a.runs_repo)[0].commit_id
    print(f"watching {a.runs_repo}: squashing {a.delay:.0f}s after each new '{a.run}: sync' commit", flush=True)
    while True:
        try:
            head = api.list_repo_commits(a.runs_repo)[0]
            if head.commit_id != seen and head.title == f"{a.run}: sync":
                time.sleep(a.delay)  # let the sync finish settling; the next one is minutes away
                api.super_squash_history(a.runs_repo, commit_message=f"Squash history after {a.run} sync")
                print(
                    f"{time.strftime('%H:%M')} squashed after sync {head.commit_id[:8]} "
                    f"({head.created_at:%H:%M} UTC)",
                    flush=True,
                )
                head = api.list_repo_commits(a.runs_repo)[0]
            seen = head.commit_id
        except Exception as e:  # network blips etc.: try again next round
            print(f"{time.strftime('%H:%M')} check failed, retrying: {type(e).__name__}: {e}", flush=True)
        time.sleep(a.every * 60)


def cmd_watch(a) -> None:
    """Safety net for self-termination: terminate the pod once its run has finished and synced."""
    import time

    ended = None
    print(f"watching pod {a.pod} (run {a.run}); checking every {a.every} min, grace {a.grace} min after the end")
    while True:
        try:
            if not any(p["id"] == a.pod for p in _list_pods()):
                print(f"pod {a.pod} is gone" + (" (deleted itself)" if ended else ""))
                return
            if ended is None and _run_finished(a.run, a.runs_repo):
                ended = time.time()
                print(f"{time.strftime('%H:%M')} run finished and synced; giving the pod {a.grace} min to delete itself")
            if ended is not None and time.time() - ended >= a.grace * 60:
                print(f"{time.strftime('%H:%M')} pod still up: terminating")
                cmd_terminate(a)
                return
        except Exception as e:  # a network blip (DNS, timeout, 5xx) mustn't end the safety net: try again next round
            print(f"{time.strftime('%H:%M')} check failed, retrying in {a.every} min: {type(e).__name__}: {e}", flush=True)
        time.sleep(a.every * 60)


def _download(run: str, runs_repo: str, patterns: list[str]) -> Path:
    from huggingface_hub import snapshot_download

    return (
        Path(
            snapshot_download(
                runs_repo,
                allow_patterns=[f"{run}/{p}" for p in patterns],
                local_dir="checkpoints/.synced",
            )
        )
        / run
    )


def cmd_logs(a) -> None:
    f = _download(a.run, a.runs_repo, [f"{a.run}.out"]) / f"{a.run}.out"
    if not f.exists():
        raise SystemExit(
            f"no log synced for {a.run} yet (start-up takes a few minutes, then it syncs every "
            f"--sync-minutes); start-up errors are only in the pod's own log in the RunPod console"
        )
    lines = f.read_text(encoding="utf-8", errors="replace").splitlines()
    print("\n".join(lines[-a.lines :]))


def cmd_pull(a) -> None:
    d = _download(a.run, a.runs_repo, ["*"])
    out = Path("checkpoints") / a.run
    out.mkdir(parents=True, exist_ok=True)
    for f in sorted(d.iterdir()):
        target = out / f.name
        if target.exists() and not a.overwrite and f.suffix == ".pt":
            print(f"  skip {f.name} (exists; --overwrite to replace)")
            continue
        target.write_bytes(f.read_bytes())
        print(f"  {f.name:44s} {f.stat().st_size / 1e6:8.1f} MB")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("push-data", help="upload a prepared dataset dir to a private HF dataset repo")
    p.add_argument("dir")
    p.add_argument("--repo", required=True)
    p.set_defaults(fn=cmd_push_data)

    p = sub.add_parser("launch", help="start a pod that trains one run")
    p.add_argument("run", help="run name: checkpoints/<run>_latest.pt etc., and its folder in the runs repo")
    p.add_argument("--data-repo", default="", help="HF dataset repo holding the prepared dataset")
    p.add_argument("--data-name", default="", help="local dataset dir name on the pod (data/<name>)")
    p.add_argument(
        "--train-args",
        default="",
        help="main.py --mode train arguments except --data-dir/--out-dir/--run-name/--resume",
    )
    p.add_argument(
        "--command",
        default=None,
        help=(
            "run this shell command (from the repo root) instead of training (e.g. sft.py). Files in the run's "
            "runs-repo folder are restored to checkpoints/ first; checkpoints/<run>.* and <run>_* are "
            "synced back. Without --data-repo, no dataset is downloaded"
        ),
    )
    p.add_argument("--repo-url", default=None, help="GitHub repo URL to clone on the pod (default: git origin or KT_REPO_URL)")
    p.add_argument("--gpu", nargs="+", default=["NVIDIA GeForce RTX 4090"], help="RunPod GPU type ids, in priority order")
    p.add_argument("--cloud", choices=["COMMUNITY", "SECURE"], default="SECURE")
    p.add_argument("--image", default=DEFAULT_IMAGE)
    p.add_argument(
        "--min-cuda",
        default="12.8",
        choices=CUDA_VERSIONS,
        help="only hosts whose driver supports at least this CUDA (match the image's)",
    )
    p.add_argument("--disk", type=int, default=60, help="container disk in GB (dataset + checkpoints)")
    p.add_argument("--data-centers", nargs="+", default=None, help="optional preferred RunPod data center IDs (e.g. US-TX-3)")
    p.add_argument("--runs-repo", default=DEFAULT_RUNS_REPO)
    p.add_argument("--sync-minutes", type=int, default=30)
    p.add_argument("--max-hours", type=float, default=48, help="safety limit; training saves and stops, the pod ends")
    p.add_argument("--keep-pod", action="store_true", help="don't terminate the pod when training ends")
    p.add_argument("--allow-dirty", action="store_true", help="launch even with uncommitted changes (pods won't see them)")
    p.add_argument("--dry-run", action="store_true", help="print the pod request without launching")
    p.set_defaults(fn=cmd_launch)

    sub.add_parser("list", help="list your pods").set_defaults(fn=cmd_list)
    p = sub.add_parser("terminate", help="terminate a pod")
    p.add_argument("pod")
    p.set_defaults(fn=cmd_terminate)
    p = sub.add_parser("watch", help="terminate a pod once its run has finished and synced (self-delete safety net)")
    p.add_argument("run")
    p.add_argument("pod")
    p.add_argument("--runs-repo", default=DEFAULT_RUNS_REPO)
    p.add_argument("--every", type=float, default=5, help="minutes between checks")
    p.add_argument("--grace", type=float, default=10, help="minutes to let the pod delete itself first")
    p.set_defaults(fn=cmd_watch)
    p = sub.add_parser(
        "squash-watch",
        help="squash the runs repo's history after each new sync (saves storage; permanently deletes old checkpoint versions)",
    )
    p.add_argument("run", help="squash after this run's syncs")
    p.add_argument("--runs-repo", default=DEFAULT_RUNS_REPO)
    p.add_argument("--every", type=float, default=1, help="minutes between checks")
    p.add_argument("--delay", type=float, default=60, help="seconds to wait after a new sync before squashing")
    p.set_defaults(fn=cmd_squash_watch)
    for name, fn, help_ in (
        ("logs", cmd_logs, "tail a run's synced training log"),
        ("pull", cmd_pull, "copy a run's synced checkpoints and logs into checkpoints/<run>/"),
    ):
        p = sub.add_parser(name, help=help_)
        p.add_argument("run")
        p.add_argument("--runs-repo", default=DEFAULT_RUNS_REPO)
        if name == "logs":
            p.add_argument("--lines", type=int, default=20)
        else:
            p.add_argument("--overwrite", action="store_true")
        p.set_defaults(fn=fn)

    load_dotenv()
    a = ap.parse_args()
    if getattr(a, "max_hours", None):
        a.max_hours = max(1, int(round(a.max_hours)))
    a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
