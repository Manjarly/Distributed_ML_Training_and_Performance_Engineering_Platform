"""Unified fused kernel dispatcher: Triton (CUDA) -> Compiled C++17 (CPU) -> PyTorch eager."""
from __future__ import annotations

import ctypes
import os
import platform
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from training_platform.kernels.triton_kernels import (
    TRITON_AVAILABLE,
    triton_rmsnorm,
    triton_swiglu,
)


def _load_cpp_lib() -> Optional[ctypes.CDLL]:
    ext = "dylib" if platform.system() == "Darwin" else "so"
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    path = os.path.join(repo_root, "cpp", f"libfused_ops.{ext}")
    if not os.path.exists(path):
        return None
    lib = ctypes.CDLL(path)
    c_float_p = ctypes.POINTER(ctypes.c_float)
    lib.fused_rmsnorm_f32.argtypes = [
        c_float_p, c_float_p, c_float_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_float
    ]
    lib.fused_rmsnorm_f32.restype = None

    lib.fused_swiglu_f32.argtypes = [c_float_p, c_float_p, c_float_p, ctypes.c_int64]
    lib.fused_swiglu_f32.restype = None
    return lib


_CPP_LIB = _load_cpp_lib()


def cpp_fused_available() -> bool:
    global _CPP_LIB
    if _CPP_LIB is None:
        _CPP_LIB = _load_cpp_lib()
    return _CPP_LIB is not None


def eager_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    norm = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    return x * norm * weight


def eager_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return F.silu(gate) * up


def fused_rmsnorm(
    x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6, backend: str = "auto"
) -> torch.Tensor:
    if backend == "triton" or (backend == "auto" and TRITON_AVAILABLE and x.is_cuda):
        return triton_rmsnorm(x, weight, eps)

    if backend == "cpp" or (
        backend == "auto" and cpp_fused_available() and x.device.type == "cpu" and x.dtype == torch.float32
    ):
        assert _CPP_LIB is not None
        x_c = x.contiguous()
        w_c = weight.contiguous()
        out = torch.empty_like(x_c)
        dim = x_c.shape[-1]
        rows = x_c.numel() // dim
        _CPP_LIB.fused_rmsnorm_f32(
            ctypes.cast(x_c.data_ptr(), ctypes.POINTER(ctypes.c_float)),
            ctypes.cast(w_c.data_ptr(), ctypes.POINTER(ctypes.c_float)),
            ctypes.cast(out.data_ptr(), ctypes.POINTER(ctypes.c_float)),
            rows,
            dim,
            eps,
        )
        return out

    return eager_rmsnorm(x, weight, eps)


def fused_swiglu(gate: torch.Tensor, up: torch.Tensor, backend: str = "auto") -> torch.Tensor:
    if backend == "triton" or (backend == "auto" and TRITON_AVAILABLE and gate.is_cuda):
        return triton_swiglu(gate, up)

    if backend == "cpp" or (
        backend == "auto"
        and cpp_fused_available()
        and gate.device.type == "cpu"
        and gate.dtype == torch.float32
    ):
        assert _CPP_LIB is not None
        g_c = gate.contiguous()
        u_c = up.contiguous()
        out = torch.empty_like(g_c)
        _CPP_LIB.fused_swiglu_f32(
            ctypes.cast(g_c.data_ptr(), ctypes.POINTER(ctypes.c_float)),
            ctypes.cast(u_c.data_ptr(), ctypes.POINTER(ctypes.c_float)),
            ctypes.cast(out.data_ptr(), ctypes.POINTER(ctypes.c_float)),
            g_c.numel(),
        )
        return out

    return eager_swiglu(gate, up)


class FusedRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6, backend: str = "auto") -> None:
        super().__init__()
        self.eps = eps
        self.backend = backend
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training and x.requires_grad:
            return eager_rmsnorm(x, self.weight, self.eps)
        return fused_rmsnorm(x, self.weight, self.eps, backend=self.backend)
