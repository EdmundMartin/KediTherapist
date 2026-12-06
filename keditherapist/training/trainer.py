"""
ROCm / CUDA / CPU Trainer for KediTherapist Dense LLMs.
Supports Warmup-Stable-Decay (WSD) & Cosine schedules, mixed precision (bf16/fp16),
per-source validation loss tracking (`fineweb_therapy` and `ebook_clean`), atomic
checkpointing, pre-decay checkpoint retention, and clean SIGINT resume.
"""

import json
import math
import os
import shutil
import signal
import time
from typing import Any, Dict, List, Optional

import torch
from torch.utils.data import DataLoader

from keditherapist.config import TrainConfig
from keditherapist.data.dataset import PackedTokenDataset
from keditherapist.models.model import KediTherapistModel


def get_compute_device() -> torch.device:
    """Detect ROCm / CUDA GPU or fallback to CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda", 0)
    return torch.device("cpu")


class KediTrainer:
    """Trainer with WSD schedule, ROCm bf16 autocast, and per-source validation tracking."""

    def __init__(
        self,
        model: KediTherapistModel,
        train_dataset: PackedTokenDataset,
        val_dataset: Optional[PackedTokenDataset],
        train_config: TrainConfig,
        val_sources: Optional[Dict[str, PackedTokenDataset]] = None,
        device: Optional[torch.device] = None,
        resume_ckpt: Optional[str] = None,
    ):
        self.model = model
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.val_sources = val_sources or {}
        self.cfg = train_config
        self.device = device or get_compute_device()

        self.model.to(self.device)
        os.makedirs(self.cfg.output_dir, exist_ok=True)
        # Only compile the training forward pass so evals, YaRN, and checkpoints use clean keys
        self.train_forward = (
            torch.compile(self.model, backend=self.cfg.compile_backend) if self.cfg.compile else self.model
        )

        # Configure mixed precision context
        self.use_amp = self.device.type == "cuda" and self.cfg.dtype in ("bfloat16", "float16")
        if self.cfg.dtype == "bfloat16" and self.device.type == "cuda" and torch.cuda.is_bf16_supported():
            self.amp_dtype = torch.bfloat16
            self.scaler = None
        elif self.cfg.dtype in ("float16", "bfloat16") and self.device.type == "cuda":
            self.amp_dtype = torch.float16
            self.scaler = torch.amp.GradScaler("cuda")
        else:
            self.use_amp = False
            self.amp_dtype = torch.float32
            self.scaler = None

        self.optimizer = self._build_optimizer()
        self.history: List[Dict[str, Any]] = []
        self.start_step = 0

        if resume_ckpt and os.path.exists(resume_ckpt):
            print(f"[Trainer] Resuming from checkpoint: {resume_ckpt}")
            ckpt_data = torch.load(resume_ckpt, map_location=self.device, weights_only=False)
            self.model.load_state_dict(ckpt_data["model_state_dict"])
            if "optimizer_state_dict" in ckpt_data:
                self.optimizer.load_state_dict(ckpt_data["optimizer_state_dict"])
            self.start_step = ckpt_data.get("step", 0)
            self.history = ckpt_data.get("history", [])
            print(f"[Trainer] Resumed at step {self.start_step} with {len(self.history)} historical eval points.")

    def _latest_path(self) -> str:
        return os.path.join(self.cfg.output_dir, f"{self.cfg.run_name}_latest.pt")

    def _save_latest(self, step: int) -> None:
        """Write `<run>_latest.pt` and `<run>_history.json` atomically via `.tmp` rename."""
        latest = self._latest_path()
        torch.save(
            {
                "step": step,
                "model_config": self.model.config.to_dict(),
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "history": self.history,
            },
            latest + ".tmp",
        )
        os.replace(latest + ".tmp", latest)
        hist_path = os.path.join(self.cfg.output_dir, f"{self.cfg.run_name}_history.json")
        with open(hist_path, "w", encoding="utf-8") as f:
            json.dump(self.history, f, indent=2)
        print(f"  [Checkpoint] Saved checkpoint at step {step} to {latest}", flush=True)

    def _copy_latest(self, suffix: str) -> None:
        """Keep a copy of `<run>_latest.pt` as `<run>_<suffix>.pt`."""
        path = os.path.join(self.cfg.output_dir, f"{self.cfg.run_name}_{suffix}.pt")
        shutil.copyfile(self._latest_path(), path + ".tmp")
        os.replace(path + ".tmp", path)
        print(f"  [Checkpoint] Kept {path}", flush=True)

    def _build_optimizer(self) -> torch.optim.Optimizer:
        decay_params = []
        no_decay_params = []
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if param.ndim < 2 or "norm" in name or "bias" in name:
                no_decay_params.append(param)
            else:
                decay_params.append(param)

        optim_groups = [
            {"params": decay_params, "weight_decay": self.cfg.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ]
        if self.device.type == "cuda":
            try:
                return torch.optim.AdamW(
                    optim_groups, lr=self.cfg.learning_rate, betas=(0.9, 0.95), eps=1e-8, fused=True
                )
            except (RuntimeError, TypeError):
                pass
        return torch.optim.AdamW(optim_groups, lr=self.cfg.learning_rate, betas=(0.9, 0.95), eps=1e-8)

    def _get_lr(self, step: int) -> float:
        """Compute learning rate for step under Warmup-Stable-Decay (WSD) or Cosine schedule."""
        max_lr = self.cfg.learning_rate
        min_lr = max_lr * self.cfg.min_lr_ratio

        if step < self.cfg.warmup_steps:
            return max_lr * (step + 1) / max(1, self.cfg.warmup_steps)

        if self.cfg.lr_schedule == "wsd":
            stable_end = max(self.cfg.warmup_steps, self.cfg.max_steps - self.cfg.decay_steps)
            if step < stable_end:
                return max_lr
            decay_progress = (step - stable_end) / max(1, self.cfg.max_steps - stable_end)
            decay_progress = min(1.0, max(0.0, decay_progress))
            coeff = 0.5 * (1.0 + math.cos(math.pi * decay_progress))
            return min_lr + coeff * (max_lr - min_lr)

        progress = (step - self.cfg.warmup_steps) / max(1, self.cfg.max_steps - self.cfg.warmup_steps)
        progress = min(1.0, max(0.0, progress))
        coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr + coeff * (max_lr - min_lr)

    @torch.no_grad()
    def _eval_dataset(self, ds: Optional[PackedTokenDataset], max_batches: int) -> float:
        if ds is None or len(ds) == 0:
            return 0.0
        self.model.eval()
        loader = DataLoader(ds, batch_size=self.cfg.batch_size, shuffle=False)
        total_loss = 0.0
        count = 0
        for batch in loader:
            input_ids = batch.to(self.device)
            with torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp):
                out = self.model(input_ids, labels=input_ids)
                total_loss += float(out["loss"].item())
            count += 1
            if count >= max_batches:
                break
        self.model.train()
        return total_loss / max(1, count)

    @torch.no_grad()
    def evaluate_validation(self) -> Dict[str, Any]:
        """Evaluate overall validation loss plus each named validation source (e.g. fineweb_therapy, ebook_clean)."""
        per_source: Dict[str, float] = {}
        for name, ds in sorted(self.val_sources.items()):
            if len(ds) > 0:
                per_source[name] = self._eval_dataset(ds, max_batches=self.cfg.eval_batches)

        if self.val_dataset is not None and len(self.val_dataset) > 0:
            val_loss = self._eval_dataset(self.val_dataset, max_batches=self.cfg.eval_batches)
        elif per_source:
            val_loss = sum(per_source.values()) / len(per_source)
        else:
            val_loss = 0.0

        return {"val_loss": val_loss, "val_per_source": per_source}

    def train(self) -> Dict[str, Any]:
        torch.manual_seed(self.cfg.seed + self.start_step)
        g = torch.Generator()
        g.manual_seed(self.cfg.seed)
        perm = torch.randperm(len(self.train_dataset), generator=g).tolist()
        seqs_per_step = self.cfg.batch_size * self.cfg.grad_accum_steps
        start_seq_idx = (self.start_step * seqs_per_step) % max(1, len(perm))
        # Rotate permutation so resuming at `start_step` continues into unseen sequences
        rotated_indices = perm[start_seq_idx:] + perm[:start_seq_idx]
        active_dataset = torch.utils.data.Subset(self.train_dataset, rotated_indices)

        loader = DataLoader(
            active_dataset,
            batch_size=self.cfg.batch_size,
            shuffle=False,
            drop_last=False,
        )
        data_iter = iter(loader)

        self.model.train()
        start_time = time.time()
        tokens_processed = 0
        base_tokens = self.start_step * seqs_per_step * self.cfg.seq_len

        # Baseline evaluation at step 0 if starting fresh
        if self.start_step == 0 and (self.val_dataset is not None or self.val_sources):
            ev = self.evaluate_validation()
            record = {
                "step": 0,
                "val_loss": ev["val_loss"],
                "val_per_source": ev["val_per_source"],
                "tokens_processed": 0,
            }
            self.history.append(record)
            src_str = " | ".join(f"{k}: {v:.4f}" for k, v in ev["val_per_source"].items())
            print(
                f"[{self.cfg.run_name}] Step 0/{self.cfg.max_steps} | "
                f"Val Loss: {ev['val_loss']:.4f}" + (f" | {src_str}" if src_str else ""),
                flush=True,
            )

        self._stop_requested = False

        def _request_stop(signum, frame):
            if self._stop_requested:
                raise KeyboardInterrupt
            self._stop_requested = True
            print("\n[Trainer] SIGINT: finishing this step, then saving and stopping", flush=True)

        previous_sigint = signal.signal(signal.SIGINT, _request_stop)

        pre_decay_step = max(self.cfg.warmup_steps, self.cfg.max_steps - self.cfg.decay_steps)
        running_loss = 0.0

        try:
            for step in range(self.start_step + 1, self.cfg.max_steps + 1):
                lr = self._get_lr(step - 1)
                for pg in self.optimizer.param_groups:
                    pg["lr"] = lr

                self.optimizer.zero_grad(set_to_none=True)
                step_loss = 0.0

                for _ in range(self.cfg.grad_accum_steps):
                    try:
                        batch = next(data_iter)
                    except StopIteration:
                        data_iter = iter(loader)
                        batch = next(data_iter)

                    input_ids = batch.to(self.device)
                    tokens_processed += input_ids.numel()

                    with torch.amp.autocast(
                        device_type=self.device.type, dtype=self.amp_dtype, enabled=self.use_amp
                    ):
                        out = self.train_forward(input_ids, labels=input_ids)
                        loss = out["loss"] / self.cfg.grad_accum_steps

                    if self.scaler is not None:
                        self.scaler.scale(loss).backward()
                    else:
                        loss.backward()

                    step_loss += float(loss.item())

                if self.scaler is not None:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm)
                    self.optimizer.step()

                running_loss += step_loss

                if step % self.cfg.log_every == 0:
                    avg_train_loss = running_loss / self.cfg.log_every
                    running_loss = 0.0
                    elapsed = max(1e-3, time.time() - start_time)
                    tok_per_sec = tokens_processed / elapsed
                    pct = 100.0 * step / max(1, self.cfg.max_steps)
                    print(
                        f"[{self.cfg.run_name}] Step {step}/{self.cfg.max_steps} ({pct:5.1f}%) | "
                        f"Train Loss: {avg_train_loss:.4f} | LR: {lr:.2e} | "
                        f"Tok/s: {tok_per_sec:,.0f}",
                        flush=True,
                    )

                if step % self.cfg.eval_every == 0 or step == self.cfg.max_steps:
                    ev = self.evaluate_validation()
                    elapsed = max(1e-3, time.time() - start_time)
                    record = {
                        "step": step,
                        "val_loss": ev["val_loss"],
                        "val_per_source": ev["val_per_source"],
                        "tokens_processed": base_tokens + tokens_processed,
                        "elapsed_sec": elapsed,
                        "tok_per_sec": tokens_processed / elapsed,
                    }
                    self.history.append(record)
                    src_str = " | ".join(f"{k}: {v:.4f}" for k, v in ev["val_per_source"].items())
                    print(
                        f"  --> [Eval @ Step {step}] Val Loss: {ev['val_loss']:.4f}"
                        + (f" | {src_str}" if src_str else ""),
                        flush=True,
                    )

                if step % self.cfg.save_every == 0:
                    self._save_latest(step)
                    milestone_every = (
                        self.cfg.save_every * 2 if self.cfg.milestone_every is None else self.cfg.milestone_every
                    )
                    if milestone_every and step % milestone_every == 0:
                        self._copy_latest(f"step_{step}")

                if self.cfg.keep_pre_decay and self.cfg.lr_schedule == "wsd" and step == pre_decay_step:
                    if step % self.cfg.save_every != 0:
                        self._save_latest(step)
                    self._copy_latest("pre_decay")

                if self._stop_requested:
                    if step % self.cfg.save_every != 0:
                        self._save_latest(step)
                    print(f"[Trainer] Interrupted: saved step {step}; resume with --resume {self._latest_path()}")
                    raise SystemExit(130)
        finally:
            signal.signal(signal.SIGINT, previous_sigint)

        # Save final checkpoint and training log
        ckpt_path = os.path.join(self.cfg.output_dir, f"{self.cfg.run_name}.pt")
        torch.save(
            {
                "step": self.cfg.max_steps,
                "model_config": self.model.config.to_dict(),
                "model_state_dict": self.model.state_dict(),
                "history": self.history,
            },
            ckpt_path + ".tmp",
        )
        os.replace(ckpt_path + ".tmp", ckpt_path)
        hist_path = os.path.join(self.cfg.output_dir, f"{self.cfg.run_name}_history.json")
        with open(hist_path, "w", encoding="utf-8") as f:
            json.dump(self.history, f, indent=2)

        return {
            "checkpoint_path": ckpt_path,
            "history_path": hist_path,
            "final_metrics": self.history[-1] if self.history else {},
        }
