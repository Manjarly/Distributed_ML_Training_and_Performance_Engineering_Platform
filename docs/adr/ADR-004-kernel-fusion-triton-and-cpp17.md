# ADR-004: Kernel Fusion Strategy (Triton CUDA + Compiled C++17 Fallback)

**Status:** Accepted

## Context
Elementwise and reduction layers such as RMSNorm (`x.pow(2).mean() -> rsqrt -> mul -> mul`) and SwiGLU (`silu(gate) * up`) are strictly **memory-bandwidth bound**: unfused PyTorch eager execution launches 3–5 separate kernels, writing and re-reading intermediate tensors to/from DRAM on every op.

## Decision
Provide a unified kernel dispatcher (`training_platform/kernels/fused_ops.py`):
1. **NVIDIA CUDA + Triton:** Real `@triton.jit` fused RMSNorm and SwiGLU kernels (`training_platform/kernels/triton_kernels.py`) that hold intermediates in on-chip SRAM/registers for a single HBM read + write.
2. **CPU / macOS:** Compiled `-O3 -std=c++17` single-pass fused kernels (`cpp/fused_ops.cpp`) loaded via `ctypes` so fusion speedups and effective memory bandwidth can be rigorously benchmarked on local machines without CUDA.

## Trade-offs
- **Portability vs. autograd:** Forward-only custom C++/Triton kernels require either a custom `torch.autograd.Function` backward kernel or falling back to eager during autograd training. Our `FusedRMSNorm` cleanly guards training autograd while benchmarking exact forward kernel fusion.
