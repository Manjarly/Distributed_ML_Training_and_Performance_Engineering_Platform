"""Numerical equivalence tests for compiled C++17 fused RMSNorm and SwiGLU vs PyTorch eager."""
import torch

from training_platform.kernels.fused_ops import (
    cpp_fused_available,
    eager_rmsnorm,
    eager_swiglu,
    fused_rmsnorm,
    fused_swiglu,
)


def test_cpp17_fused_library_loaded():
    assert cpp_fused_available() is True


def test_fused_rmsnorm_matches_eager():
    torch.manual_seed(0)
    x = torch.randn(16, 64, 256, dtype=torch.float32)
    w = torch.randn(256, dtype=torch.float32)

    y_eager = eager_rmsnorm(x, w, eps=1e-6)
    y_cpp = fused_rmsnorm(x, w, eps=1e-6, backend="cpp")

    assert torch.allclose(y_eager, y_cpp, atol=1e-5, rtol=1e-5)


def test_fused_swiglu_matches_eager():
    torch.manual_seed(1)
    gate = torch.randn(16, 64, 512, dtype=torch.float32)
    up = torch.randn(16, 64, 512, dtype=torch.float32)

    y_eager = eager_swiglu(gate, up)
    y_cpp = fused_swiglu(gate, up, backend="cpp")

    assert torch.allclose(y_eager, y_cpp, atol=1e-5, rtol=1e-5)
