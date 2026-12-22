# Distributed ML Training & Performance Engineering — Benchmark Report

**Host Environment:** Darwin arm64 / PyTorch 2.8.0
**Hardware Transparency:** Experiments 1–2 run on single-accelerator `mps`. Experiments 3–4 run real multi-process `torch.distributed` (`gloo`) on a single host's CPU cores (not a multi-node NCCL GPU cluster).

---

## 1. Mixed Precision Comparison (`MPS`, `MiniLlamaLM` B=8, T=128)

| Precision | Avg Step Time | Throughput | Peak Memory | Final Loss |
| :--- | :---: | :---: | :---: | :---: |
| **FP32** | 45.90 ms | 22313.8 tok/s | 128.4 MB | 247.5882 |
| **FP16** | 49.15 ms | 20836.2 tok/s | 130.3 MB | 247.5802 |
| **BF16** | 49.09 ms | 20863.0 tok/s | 122.6 MB | 247.5703 |

![Precision Throughput](precision_throughput.png)

---

## 2. Batch Size & Activation Checkpointing (`MPS`, BF16)

| Batch Size | Act. Checkpointing | Avg Step Time | Throughput | Peak Memory |
| :---: | :---: | :---: | :---: | :---: |
| 2 | Off | 27.66 ms | 9264.9 tok/s | 95.9 MB |
| 4 | Off | 34.29 ms | 14940.1 tok/s | 107.5 MB |
| 8 | Off | 51.46 ms | 19952.5 tok/s | 118.9 MB |
| 16 | Off | 80.16 ms | 25568.3 tok/s | 105.0 MB |
| 2 | On | 35.41 ms | 7232.0 tok/s | 78.5 MB |
| 4 | On | 44.22 ms | 11582.6 tok/s | 80.7 MB |
| 8 | On | 62.12 ms | 16487.0 tok/s | 92.2 MB |
| 16 | On | 99.02 ms | 20684.7 tok/s | 92.4 MB |

---

## 3. Multi-Process Distributed DDP Scaling (Single-Host CPU `gloo`, 1 → 4 Ranks)

| Ranks | Avg Step Time | Sync Wait (ms / %) | Global Throughput | Speedup | Scaling Efficiency |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 17.54 ms | 0.00 ms (0.0%) | 14596.9 tok/s | 1.00× | 100.0% |
| 2 | 23.64 ms | 1.43 ms (6.0%) | 21660.2 tok/s | 1.48× | 74.0% |
| 4 | 39.55 ms | 2.83 ms (7.2%) | 25890.6 tok/s | 1.77× | 44.2% |

![DDP Scaling](ddp_scaling.png)

---

## 4. Naive AllReduce vs. Bucketed Overlap vs. ZeRO-1 Sharding (4 Ranks, CPU `gloo`)

| Strategy | Avg Step Time | Post-Bwd Comm Wait | Global Throughput | Rank-0 Optimizer State |
| :--- | :---: | :---: | :---: | :---: |
| **naive** | 46.23 ms | 17.24 ms (37.3%) | 22151.5 tok/s | 16.51 MB |
| **bucketed** | 39.84 ms | 5.93 ms (14.9%) | 25703.3 tok/s | 16.51 MB |
| **zero1** | 42.57 ms | 3.44 ms (8.1%) | 24054.4 tok/s | 4.04 MB |

---

## 5. Kernel Fusion: Compiled C++17 Fused vs. Unfused PyTorch Eager ([4096, 1024] fp32 (CPU))

| Kernel | PyTorch Eager | C++17 Fused | Speedup | Eager BW | Fused BW |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **RMSNorm** | 1.835 ms | **0.959 ms** | **1.91×** | 18.28 GB/s | **35.01 GB/s** |
| **SwiGLU** | 1.897 ms | **1.586 ms** | **1.20×** | 26.53 GB/s | **31.74 GB/s** |

![Kernel Fusion](kernel_fusion.png)

---

## 6. Atomic Distributed Checkpointing Overhead & Recovery

- **Model Parameters:** 4,212,992
- **Checkpoint Size (weights + AdamW states + RNG):** 48.25 MB
- **Atomic Save + SHA-256 Manifest:** 98.83 ms
- **Load + SHA-256 Verify + Restore:** 32.92 ms
