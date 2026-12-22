"""Triton GPU Fused Kernels for RMSNorm and SwiGLU.

On NVIDIA CUDA systems with `triton` installed, these kernels execute directly on GPU,
fusing multiple memory-bound elementwise/reduction ops into a single HBM read/write pass.
On non-CUDA hosts (e.g., Apple Silicon / CPU), `TRITON_AVAILABLE` is False and callers
fall back cleanly to the compiled C++17 or PyTorch backend.
"""
from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = torch.cuda.is_available()
except ImportError:
    triton = None
    tl = None
    TRITON_AVAILABLE = False


if triton is not None:

    @triton.jit
    def _rmsnorm_fwd_kernel(
        X_ptr,
        W_ptr,
        Y_ptr,
        stride_x,
        N,
        eps,
        BLOCK_SIZE: tl.constexpr,
    ):
        row = tl.program_id(0)
        cols = tl.arange(0, BLOCK_SIZE)
        mask = cols < N

        x = tl.load(X_ptr + row * stride_x + cols, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W_ptr + cols, mask=mask, other=0.0).to(tl.float32)

        mean_sq = tl.sum(x * x, axis=0) / N
        rstd = tl.rsqrt(mean_sq + eps)
        y = x * rstd * w
        tl.store(Y_ptr + row * stride_x + cols, y, mask=mask)

    @triton.jit
    def _swiglu_fwd_kernel(
        Gate_ptr,
        Up_ptr,
        Out_ptr,
        n_elements,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offs < n_elements

        g = tl.load(Gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(Up_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        silu = g * tl.sigmoid(g)
        tl.store(Out_ptr + offs, silu * u, mask=mask)


def triton_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if not TRITON_AVAILABLE:
        raise RuntimeError("Triton CUDA kernel requested on a non-CUDA/non-Triton host.")
    orig_shape = x.shape
    x_2d = x.contiguous().view(-1, orig_shape[-1])
    rows, dim = x_2d.shape
    out = torch.empty_like(x_2d)
    block = triton.next_power_of_2(dim)
    _rmsnorm_fwd_kernel[(rows,)](x_2d, weight.contiguous(), out, x_2d.stride(0), dim, eps, BLOCK_SIZE=block)
    return out.view(orig_shape)


def triton_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    if not TRITON_AVAILABLE:
        raise RuntimeError("Triton CUDA kernel requested on a non-CUDA/non-Triton host.")
    g = gate.contiguous()
    u = up.contiguous()
    out = torch.empty_like(g)
    n = g.numel()
    block = 1024
    grid = ((n + block - 1) // block,)
    _swiglu_fwd_kernel[grid](g, u, out, n, BLOCK_SIZE=block)
    return out
