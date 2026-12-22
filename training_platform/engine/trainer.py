"""Custom PyTorch Training Engine with mixed precision, gradient accumulation,
cosine LR schedule, deterministic data pipeline, and step-level profiling."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


class SyntheticTokenDataset(Dataset):
    """Deterministic pseudo-random token dataset for reproducible systems benchmarks."""

    def __init__(self, num_samples: int, seq_len: int, vocab_size: int, seed: int = 42) -> None:
        g = torch.Generator().manual_seed(seed)
        self.data = torch.randint(0, vocab_size, (num_samples, seq_len + 1), generator=g, dtype=torch.long)

    def __len__(self) -> int:
        return int(self.data.shape[0])

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        row = self.data[idx]
        return row[:-1], row[1:]


@dataclass
class TrainConfig:
    batch_size: int = 8
    grad_accum_steps: int = 1
    max_steps: int = 10
    lr: float = 3e-4
    min_lr: float = 3e-5
    warmup_steps: int = 2
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    precision: str = "fp32"   # fp32 | fp16 | bf16
    device: str = "auto"      # auto | cuda | mps | cpu
    seed: int = 42


@dataclass
class StepMetrics:
    step: int
    loss: float
    lr: float
    grad_norm: float
    step_time_ms: float
    fwd_time_ms: float
    bwd_time_ms: float
    comm_time_ms: float
    opt_time_ms: float
    tokens_per_sec: float
    peak_mem_mb: float


def resolve_device(dev: str) -> torch.device:
    if dev == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(dev)


def sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def get_peak_memory_mb(device: torch.device) -> float:
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    if device.type == "mps" and hasattr(torch.mps, "current_allocated_memory"):
        return torch.mps.current_allocated_memory() / (1024.0 * 1024.0)
    return 0.0


class TrainingEngine:
    """Instrumented training loop supporting FP32/FP16/BF16, gradient accumulation,
    and pluggable gradient-synchronization hooks (DDP / ZeRO)."""

    def __init__(
        self,
        model: nn.Module,
        config: TrainConfig,
        optimizer: Optional[torch.optim.Optimizer] = None,
        sync_grads_fn: Optional[Callable[[nn.Module], float]] = None,
    ) -> None:
        self.device = resolve_device(config.device)
        self.config = config
        self.model = model.to(self.device)
        self.optimizer = optimizer or torch.optim.AdamW(
            self.model.parameters(), lr=config.lr, weight_decay=config.weight_decay
        )
        self.sync_grads_fn = sync_grads_fn
        self.global_step = 0
        self.history: List[StepMetrics] = []

        self.amp_dtype: Optional[torch.dtype] = None
        if config.precision == "bf16":
            self.amp_dtype = torch.bfloat16
        elif config.precision == "fp16":
            self.amp_dtype = torch.float16

        self.use_scaler = (config.precision == "fp16" and self.device.type == "cuda")
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_scaler) if self.use_scaler else None

    def _compute_lr(self, step: int) -> float:
        if step < self.config.warmup_steps:
            return self.config.lr * float(step + 1) / max(1, self.config.warmup_steps)
        progress = min(
            1.0,
            (step - self.config.warmup_steps)
            / max(1, self.config.max_steps - self.config.warmup_steps),
        )
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.config.min_lr + cosine * (self.config.lr - self.config.min_lr)

    def _autocast_ctx(self):
        if self.amp_dtype is None:
            return torch.amp.autocast(device_type=self.device.type, enabled=False)
        return torch.amp.autocast(device_type=self.device.type, dtype=self.amp_dtype, enabled=True)

    def train_step(self, micro_batches: List[Tuple[torch.Tensor, torch.Tensor]]) -> StepMetrics:
        self.model.train()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        lr = self._compute_lr(self.global_step)
        for pg in self.optimizer.param_groups:
            pg["lr"] = lr

        self.optimizer.zero_grad(set_to_none=True)
        sync_device(self.device)
        t_step_start = time.perf_counter()

        fwd_s = 0.0
        bwd_s = 0.0
        total_loss = 0.0
        total_tokens = 0
        accum = max(1, len(micro_batches))

        for x, y in micro_batches:
            x = x.to(self.device, non_blocking=True)
            y = y.to(self.device, non_blocking=True)
            total_tokens += int(x.numel())

            t_f0 = time.perf_counter()
            with self._autocast_ctx():
                _, loss = self.model(x, y)
                scaled_loss = loss / accum
            sync_device(self.device)
            fwd_s += time.perf_counter() - t_f0

            t_b0 = time.perf_counter()
            if self.scaler is not None:
                self.scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()
            sync_device(self.device)
            bwd_s += time.perf_counter() - t_b0

            total_loss += float(loss.detach().item()) / accum

        comm_s = 0.0
        if self.sync_grads_fn is not None:
            comm_s = self.sync_grads_fn(self.model)

        t_o0 = time.perf_counter()
        if self.scaler is not None:
            self.scaler.unscale_(self.optimizer)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm))
        if self.scaler is not None:
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            self.optimizer.step()
        sync_device(self.device)
        opt_s = time.perf_counter() - t_o0

        step_s = time.perf_counter() - t_step_start
        self.global_step += 1

        metrics = StepMetrics(
            step=self.global_step,
            loss=round(total_loss, 5),
            lr=lr,
            grad_norm=round(grad_norm, 4),
            step_time_ms=round(step_s * 1000.0, 3),
            fwd_time_ms=round(fwd_s * 1000.0, 3),
            bwd_time_ms=round(bwd_s * 1000.0, 3),
            comm_time_ms=round(comm_s * 1000.0, 3),
            opt_time_ms=round(opt_s * 1000.0, 3),
            tokens_per_sec=round(total_tokens / max(1e-6, step_s), 1),
            peak_mem_mb=round(get_peak_memory_mb(self.device), 2),
        )
        self.history.append(metrics)
        return metrics

    def fit(self, dataloader: DataLoader, max_steps: Optional[int] = None) -> List[StepMetrics]:
        target_steps = max_steps if max_steps is not None else self.config.max_steps
        it = iter(dataloader)
        accum = self.config.grad_accum_steps

        while self.global_step < target_steps:
            micro_batches: List[Tuple[torch.Tensor, torch.Tensor]] = []
            for _ in range(accum):
                try:
                    batch = next(it)
                except StopIteration:
                    it = iter(dataloader)
                    batch = next(it)
                micro_batches.append(batch)
            self.train_step(micro_batches)
        return self.history
