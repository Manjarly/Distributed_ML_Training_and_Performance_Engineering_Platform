"""Memory breakdown, effective kernel memory bandwidth, and FLOP/MFU profiling utilities."""
from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn


def profile_training_memory_mb(
    model: nn.Module, optimizer: torch.optim.Optimizer
) -> Dict[str, float]:
    """Measure exact live tensor bytes for model weights, gradients, and optimizer states."""
    mb = 1024.0 * 1024.0
    weight_bytes = 0
    grad_bytes = 0
    seen: set[int] = set()
    for p in model.parameters():
        if id(p) in seen:
            continue
        seen.add(id(p))
        weight_bytes += p.numel() * p.element_size()
        if p.grad is not None:
            grad_bytes += p.grad.numel() * p.grad.element_size()

    opt_bytes = 0
    if hasattr(optimizer, "optimizer_state_bytes"):
        opt_bytes = optimizer.optimizer_state_bytes()
    else:
        for st in optimizer.state.values():
            for v in st.values():
                if isinstance(v, torch.Tensor):
                    opt_bytes += v.numel() * v.element_size()

    return {
        "weights_mb": round(weight_bytes / mb, 3),
        "grads_mb": round(grad_bytes / mb, 3),
        "optimizer_mb": round(opt_bytes / mb, 3),
        "total_state_mb": round((weight_bytes + grad_bytes + opt_bytes) / mb, 3),
    }


def estimate_transformer_flops_per_token(param_count: int) -> float:
    """Standard 6 * N FLOPs per token approximation for dense transformer fwd + bwd."""
    return 6.0 * float(param_count)


def estimate_effective_bandwidth_gbps(total_bytes_moved: int, latency_s: float) -> float:
    """Compute achieved memory bandwidth in GB/s for a memory-bound kernel."""
    if latency_s <= 0.0:
        return 0.0
    return round((total_bytes_moved / 1e9) / latency_s, 3)
