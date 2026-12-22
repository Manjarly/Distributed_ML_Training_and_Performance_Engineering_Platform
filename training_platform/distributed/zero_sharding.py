"""ZeRO Stage-1 Sharded Optimizer (FSDP/ZeRO building block) & Memory Partitioning Analyzer.

Partitions AdamW optimizer states (1st & 2nd moments) evenly across ranks so each rank
only holds `1 / world_size` of the optimizer memory footprint, then broadcasts updated
parameter shards across ranks after each optimizer step.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List

import torch
import torch.distributed as dist
import torch.nn as nn


class ZeRO1ShardedAdamW(torch.optim.Optimizer):
    """Real ZeRO-1 Optimizer partitioning AdamW states across `world_size` ranks."""

    def __init__(
        self,
        params: Iterable[nn.Parameter],
        lr: float = 3e-4,
        betas=(0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.01,
    ) -> None:
        # Deduplicate tied parameters while preserving deterministic order
        seen: set[int] = set()
        all_params: List[nn.Parameter] = []
        for p in params:
            if p.requires_grad and id(p) not in seen:
                seen.add(id(p))
                all_params.append(p)

        self.all_params = all_params
        self.world_size = dist.get_world_size() if dist.is_initialized() else 1
        self.rank = dist.get_rank() if dist.is_initialized() else 0

        # Partition parameters round-robin by size (largest first) for balanced shard memory
        indexed = sorted(enumerate(all_params), key=lambda kv: kv[1].numel(), reverse=True)
        self.param_owner: Dict[int, int] = {}
        rank_loads = [0] * self.world_size
        self.owned_params: List[nn.Parameter] = []

        for idx, p in indexed:
            owner = min(range(self.world_size), key=lambda r: rank_loads[r])
            rank_loads[owner] += p.numel()
            self.param_owner[idx] = owner
            if owner == self.rank:
                self.owned_params.append(p)

        # Inner AdamW only manages this rank's owned shard
        self.local_optimizer = torch.optim.AdamW(
            self.owned_params if self.owned_params else [torch.zeros(1)],
            lr=lr,
            betas=betas,
            eps=eps,
            weight_decay=weight_decay,
        )
        # Expose param_groups compatible with LR schedulers
        self.param_groups = self.local_optimizer.param_groups

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self.all_params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.zero_()

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if self.owned_params:
            loss = self.local_optimizer.step(closure)

        # Broadcast updated parameters from each owning rank to all ranks
        if dist.is_initialized() and self.world_size > 1:
            for idx, p in enumerate(self.all_params):
                owner = self.param_owner[idx]
                dist.broadcast(p.data, src=owner)
        return loss

    def optimizer_state_bytes(self) -> int:
        """Return exact byte size of optimizer state tensors stored on this rank."""
        total = 0
        for st in self.local_optimizer.state.values():
            for v in st.values():
                if isinstance(v, torch.Tensor):
                    total += v.numel() * v.element_size()
        return total

    def state_dict(self) -> Dict[str, Any]:
        return self.local_optimizer.state_dict()

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        self.local_optimizer.load_state_dict(state_dict)


def zero_memory_breakdown(param_count: int, world_size: int) -> Dict[str, Dict[str, float]]:
    """Analytical per-rank memory (MB) for mixed-precision FP16/BF16 training with FP32 AdamW.

    Standard per-parameter bytes:
      - FP16 weights:      2 B
      - FP16 gradients:    2 B
      - FP32 master + m/v: 12 B (4 B master + 4 B m + 4 B v)
    """
    w = float(max(1, world_size))
    mb = 1024.0 * 1024.0
    weights_mb = (param_count * 2.0) / mb
    grads_mb = (param_count * 2.0) / mb
    opt_mb = (param_count * 12.0) / mb

    return {
        "ddp": {
            "weights_mb": round(weights_mb, 2),
            "grads_mb": round(grads_mb, 2),
            "optimizer_mb": round(opt_mb, 2),
            "total_mb": round(weights_mb + grads_mb + opt_mb, 2),
        },
        "zero_1": {
            "weights_mb": round(weights_mb, 2),
            "grads_mb": round(grads_mb, 2),
            "optimizer_mb": round(opt_mb / w, 2),
            "total_mb": round(weights_mb + grads_mb + opt_mb / w, 2),
        },
        "zero_2": {
            "weights_mb": round(weights_mb, 2),
            "grads_mb": round(grads_mb / w, 2),
            "optimizer_mb": round(opt_mb / w, 2),
            "total_mb": round(weights_mb + grads_mb / w + opt_mb / w, 2),
        },
        "zero_3_fsdp": {
            "weights_mb": round(weights_mb / w, 2),
            "grads_mb": round(grads_mb / w, 2),
            "optimizer_mb": round(opt_mb / w, 2),
            "total_mb": round((weights_mb + grads_mb + opt_mb) / w, 2),
        },
    }
