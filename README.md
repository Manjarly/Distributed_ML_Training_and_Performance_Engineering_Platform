# Distributed ML Training & Performance Engineering Platform

[![Tests](https://img.shields.io/badge/pytest-11%20passed-success)](tests/)
[![Distributed](https://img.shields.io/badge/Distributed-DDP%20%7C%20ZeRO--1%20%7C%20AllReduce%20Overlap-blue)](training_platform/distributed/)
[![Kernels](https://img.shields.io/badge/Kernels-Triton%20CUDA%20%2B%20C%2B%2B17%20Fused-orange)](training_platform/kernels/)
[![ADRs](https://img.shields.io/badge/Docs-5%20ADRs-purple)](docs/adr/)

A PyTorch & C++17 ML systems engineering platform built from first principles to study and optimize distributed training: **reverse-order bucketed DDP with backward-hook async AllReduce overlap**, **ZeRO-1 optimizer state sharding**, **fused RMSNorm & SwiGLU kernels (Triton CUDA + multi-threaded C++17)**, **activation checkpointing & mixed precision**, and **atomic SHA-256 distributed checkpointing with bit-exact crash recovery**.

---

## System Architecture

```
                     ┌────────────────────────────────────────────────────────┐
                     │           Training Engine & Data Pipeline              │
                     │  • MiniLlamaLM (RoPE, RMSNorm, SwiGLU, SDPA)          │
                     │  • Gradient accumulation + FP32 / FP16 / BF16 AMP      │
                     │  • Activation checkpointing + cosine LR + grad clip    │
                     └───────────────────────────┬────────────────────────────┘
                                                 │
        ┌────────────────────────────────────────┼────────────────────────────────────────┐
        ▼                                        ▼                                        ▼
┌──────────────────────────────┐  ┌────────────────────────────────┐  ┌────────────────────────────────┐
│  Distributed Training Layer  │  │   Fused Kernels & Profiling    │  │   Fault-Tolerant Checkpointing │
│  • NaiveDDP vs               │  │  • Triton @triton.jit GPU      │  │  • Atomic write-then-rename    │
│    BucketedOverlapDDP        │  │    RMSNorm & SwiGLU (CUDA)     │  │    with SHA-256 manifest       │
│  • ZeRO1ShardedAdamW         │  │  • Multi-threaded C++17 fused  │  │  • Distributed barrier sync    │
│    (1/N optimizer memory)    │  │    ops (libfused_ops.dylib)    │  │  • Bit-exact crash resume      │
│  • torch.distributed         │  │  • Memory & effective GB/s     │  │    (model + opt + RNG + step)  │
│    (gloo local / nccl CUDA)  │  │    bandwidth profiler          │  │                                │
└──────────────────────────────┘  └────────────────────────────────┘  └────────────────────────────────┘
```

### Core Components

| Module | Path | Engineering Focus |
|---|---|---|
| **Transformer Model** | [`transformer.py`](training_platform/model/transformer.py) | Configurable Llama-style causal LM (RoPE, RMSNorm, SwiGLU, SDPA, weight tying, per-block activation checkpointing) |
| **Training Engine** | [`trainer.py`](training_platform/engine/trainer.py) | Custom training loop with gradient accumulation, FP32/FP16/BF16 AMP, cosine LR warmup, and per-phase timers (`fwd`, `bwd`, `comm`, `opt`) |
| **Bucketed Overlap DDP** | [`ddp.py`](training_platform/distributed/ddp.py) | Reverse-order contiguous gradient buckets + `register_post_accumulate_grad_hook` firing async `dist.all_reduce` during backward |
| **ZeRO-1 Sharding** | [`zero_sharding.py`](training_platform/distributed/zero_sharding.py) | Real cross-rank AdamW state partitioning (`1 / N` optimizer memory) + analytical DDP/ZeRO-1/2/3 (FSDP) memory model |
| **Fused Kernels** | [`cpp/fused_ops.cpp`](cpp/fused_ops.cpp), [`triton_kernels.py`](training_platform/kernels/triton_kernels.py), [`fused_ops.py`](training_platform/kernels/fused_ops.py) | Real `@triton.jit` CUDA kernels + multi-threaded `-O3 -std=c++17` fused RMSNorm & SwiGLU kernels |
| **Atomic Checkpointing** | [`manager.py`](training_platform/checkpointing/manager.py) | Temp-dir atomic `os.replace`, SHA-256 integrity manifest, `dist.barrier()`, and full RNG/step restoration |

---

## Reproducible Benchmarks (Apple Silicon · PyTorch 2.8.0)

> **Hardware Transparency:** Experiments 1–2 run on single-accelerator **Apple M3 (`mps`)**. Experiments 3–4 run real multi-process **`torch.distributed` (`gloo`)** across 1–4 OS processes on a single host's CPU cores (not a multi-node NCCL GPU cluster). Experiment 5 runs on Apple M3 CPU cores.

Raw outputs: [`benchmarks/results.json`](benchmarks/results.json) · [`benchmarks/BENCHMARK_REPORT.md`](benchmarks/BENCHMARK_REPORT.md)

**Reproduce all 6 experiments:**
```bash
make build-cpp && python3 benchmarks/run_benchmarks.py
```

### 1. Naive AllReduce vs. Bucketed Overlap vs. ZeRO-1 Sharding (4 Ranks, CPU `gloo`)

| Strategy | Avg Step Time | Post-Bwd Comm Wait | Global Throughput | Rank-0 Optimizer State |
| :--- | :---: | :---: | :---: | :---: |
| **Naive DDP** | 46.23 ms | 17.24 ms (37.3%) | 22,151.5 tok/s | 16.51 MB |
| **Bucketed Overlap DDP** | **39.84 ms** | **5.93 ms (14.9%)** | **25,703.3 tok/s** | 16.51 MB |
| **ZeRO-1 Sharded AdamW** | 42.57 ms | 3.44 ms (8.1%) | 24,054.4 tok/s | **4.04 MB** *(4.09× smaller)* |

- **Bucketed async AllReduce overlap** cuts post-backward communication wait **2.9×** (`17.24 ms → 5.93 ms`) and lifts 4-rank throughput by **+16%**.
- **ZeRO-1 sharding** cuts Rank-0 AdamW optimizer state memory **75.5%** (`16.51 MB → 4.04 MB`) while maintaining numerical parity with unsharded DDP (verified in `tests/test_distributed_ddp_zero.py`).

### 2. Multi-Process Distributed DDP Scaling (Single-Host CPU `gloo`, 1 → 4 Ranks)

| Ranks | Avg Step Time | Sync Wait (ms / %) | Global Throughput | Speedup | Scaling Efficiency |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 17.54 ms | 0.00 ms (0.0%) | 14,596.9 tok/s | 1.00× | 100.0% |
| 2 | 23.64 ms | 1.43 ms (6.0%) | 21,660.2 tok/s | 1.48× | 74.0% |
| 4 | 39.55 ms | 2.83 ms (7.2%) | 25,890.6 tok/s | 1.77× | 44.2% |

![DDP Scaling](benchmarks/ddp_scaling.png)

### 3. Kernel Fusion: Multi-Threaded C++17 Fused vs. Unfused PyTorch Eager (`[4096, 1024]`, FP32 CPU)

| Kernel | PyTorch Eager | C++17 Fused | Speedup | Eager Effective BW | Fused Effective BW |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **RMSNorm** | 1.835 ms | **0.959 ms** | **1.91×** | 18.28 GB/s | **35.01 GB/s** |
| **SwiGLU** | 1.897 ms | **1.586 ms** | **1.20×** | 26.53 GB/s | **31.74 GB/s** |

![Kernel Fusion](benchmarks/kernel_fusion.png)

### 4. Mixed Precision (`MPS`), Activation Checkpointing & Atomic Checkpointing Summary
- **Activation Checkpointing (`MPS`, BF16, B=8):** Reduces allocated memory **22.5%** (`118.9 MB → 92.2 MB`) at a ~20% step-time recomputation trade-off (`51.5 ms → 62.1 ms`).
- **Precision (`MPS`, B=8, T=128):** BF16 lowers peak memory vs FP32 (`122.6 MB` vs `128.4 MB`) with identical loss convergence; on this compact 4.2M-param model, small-kernel launch overhead dominates MPS step time (~45–49 ms).
- **Atomic Checkpointing (`4.21M` params, `48.25 MB`):** Atomic save + SHA-256 manifest in **98.8 ms**; SHA-256 verified restore in **32.9 ms** with bit-exact post-crash loss parity.

---

## Architecture Decision Records (ADRs)

- **[ADR-001](docs/adr/ADR-001-ddp-vs-zero-fsdp.md):** Choosing Between DDP, ZeRO-1/2, and FSDP (ZeRO-3)
- **[ADR-002](docs/adr/ADR-002-bucketed-allreduce-overlap.md):** Reverse-Order Gradient Bucketing & Backward-Hook AllReduce Overlap
- **[ADR-003](docs/adr/ADR-003-mixed-precision-and-activation-checkpointing.md):** Mixed Precision (FP16 vs. BF16) & Activation Checkpointing Trade-Offs
- **[ADR-004](docs/adr/ADR-004-kernel-fusion-triton-and-cpp17.md):** Kernel Fusion Strategy (Triton CUDA + Multi-Threaded C++17)
- **[ADR-005](docs/adr/ADR-005-atomic-distributed-checkpointing.md):** Atomic Distributed Checkpointing with SHA-256 Integrity Manifests

---

## Quickstart

```bash
# 1. Build multi-threaded C++17 fused kernels
make build-cpp

# 2. Run all 11 unit, multi-process distributed, kernel parity & crash-recovery tests
pytest tests/ -v

# 3. Run all 6 reproducible benchmarks
python3 benchmarks/run_benchmarks.py
```
