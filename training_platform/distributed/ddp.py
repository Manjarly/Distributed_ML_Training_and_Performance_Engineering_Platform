"""From-scratch Distributed Data Parallel (DDP) implementations:
  1. NaiveDDP: post-backward synchronous per-tensor AllReduce.
  2. BucketedOverlapDDP: contiguous gradient buckets + backward-hook async AllReduce
     overlapping communication with backward computation.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import torch
import torch.distributed as dist
import torch.nn as nn


def broadcast_initial_parameters(model: nn.Module, src: int = 0) -> None:
    """Ensure every rank starts from identical rank-0 weights."""
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return
    with torch.no_grad():
        for p in model.parameters():
            dist.broadcast(p.data, src=src)


class NaiveDDP(nn.Module):
    """Baseline DDP: synchronizes every parameter gradient sequentially after backward()."""

    def __init__(self, module: nn.Module) -> None:
        super().__init__()
        self.module = module
        broadcast_initial_parameters(self.module, src=0)

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)

    def sync_gradients(self) -> float:
        """AllReduce all gradients synchronously; returns wall-clock comm seconds."""
        if not dist.is_initialized() or dist.get_world_size() == 1:
            return 0.0
        world_size = dist.get_world_size()
        t0 = time.perf_counter()
        for p in self.module.parameters():
            if p.grad is not None:
                dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                p.grad.div_(world_size)
        return time.perf_counter() - t0


@dataclass
class _GradBucket:
    params: List[nn.Parameter]
    offsets: List[Tuple[int, int]]
    total_numel: int
    buffer: Optional[torch.Tensor] = None
    ready_count: int = 0
    work: Optional[dist.Work] = None


class BucketedOverlapDDP(nn.Module):
    """Production-style DDP with reverse-order gradient bucketing and async AllReduce hooks.

    During backward(), parameters finish in roughly reverse registration order.
    As soon as every parameter in a bucket accumulates its gradient, we flatten the bucket
    into a contiguous buffer and fire `dist.all_reduce(..., async_op=True)` so gradient
    communication overlaps with earlier layers' backward matmuls.
    """

    def __init__(self, module: nn.Module, bucket_cap_mb: float = 2.0) -> None:
        super().__init__()
        self.module = module
        self.bucket_cap_bytes = max(1024, int(bucket_cap_mb * 1024 * 1024))
        broadcast_initial_parameters(self.module, src=0)

        self._buckets: List[_GradBucket] = []
        self._param_to_bucket: dict[int, int] = {}
        self._hooks: list = []
        self._build_buckets()

    def _build_buckets(self) -> None:
        # Deduplicate tied weights (e.g. tok_emb and lm_head) and reverse for backward order
        seen: set[int] = set()
        unique_params: List[nn.Parameter] = []
        for p in self.module.parameters():
            if p.requires_grad and id(p) not in seen:
                seen.add(id(p))
                unique_params.append(p)
        unique_params.reverse()

        cur_params: List[nn.Parameter] = []
        cur_offsets: List[Tuple[int, int]] = []
        cur_numel = 0
        cur_bytes = 0

        def flush() -> None:
            nonlocal cur_params, cur_offsets, cur_numel, cur_bytes
            if not cur_params:
                return
            b_idx = len(self._buckets)
            self._buckets.append(
                _GradBucket(params=cur_params, offsets=cur_offsets, total_numel=cur_numel)
            )
            for p in cur_params:
                self._param_to_bucket[id(p)] = b_idx
            cur_params, cur_offsets, cur_numel, cur_bytes = [], [], 0, 0

        for p in unique_params:
            n = p.numel()
            b = n * p.element_size()
            if cur_params and (cur_bytes + b > self.bucket_cap_bytes):
                flush()
            cur_offsets.append((cur_numel, cur_numel + n))
            cur_params.append(p)
            cur_numel += n
            cur_bytes += b
        flush()

        # Register post-accumulate grad hooks for async overlap
        for p in unique_params:
            handle = p.register_post_accumulate_grad_hook(self._on_grad_ready)
            self._hooks.append(handle)

    def _on_grad_ready(self, param: nn.Parameter) -> None:
        if not dist.is_initialized() or dist.get_world_size() == 1:
            return
        b_idx = self._param_to_bucket[id(param)]
        bucket = self._buckets[b_idx]
        bucket.ready_count += 1
        if bucket.ready_count == len(bucket.params):
            self._launch_bucket_allreduce(bucket)

    def _launch_bucket_allreduce(self, bucket: _GradBucket) -> None:
        first = bucket.params[0]
        buf = torch.empty(bucket.total_numel, dtype=first.dtype, device=first.device)
        for p, (start, end) in zip(bucket.params, bucket.offsets):
            if p.grad is not None:
                buf[start:end].copy_(p.grad.view(-1))
            else:
                buf[start:end].zero_()
        bucket.buffer = buf
        bucket.work = dist.all_reduce(buf, op=dist.ReduceOp.SUM, async_op=True)

    def forward(self, *args, **kwargs):
        return self.module(*args, **kwargs)

    def sync_gradients(self) -> float:
        """Wait for any in-flight async AllReduce buckets and scatter averaged grads back."""
        if not dist.is_initialized() or dist.get_world_size() == 1:
            return 0.0
        world_size = dist.get_world_size()
        t0 = time.perf_counter()
        for bucket in self._buckets:
            # Handle any partial bucket if some param was unused
            if bucket.work is None and bucket.ready_count > 0:
                self._launch_bucket_allreduce(bucket)
            if bucket.work is not None:
                bucket.work.wait()
                assert bucket.buffer is not None
                bucket.buffer.div_(world_size)
                for p, (start, end) in zip(bucket.params, bucket.offsets):
                    if p.grad is not None:
                        p.grad.copy_(bucket.buffer[start:end].view_as(p.grad))
            bucket.ready_count = 0
            bucket.work = None
            bucket.buffer = None
        return time.perf_counter() - t0
