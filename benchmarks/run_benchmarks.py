"""Reproducible 6-experiment benchmark suite for the Distributed ML Training Platform.

Hardware Transparency:
  - Experiments 1, 2, 6 run on the primary single accelerator (Apple M3 MPS / CUDA / CPU).
  - Experiments 3 & 4 execute real multi-process `torch.distributed` (`gloo`) across 1, 2, 4
    OS processes on a single host (explicitly labeled as single-host CPU `gloo`, NOT multi-node NCCL).
  - Experiment 5 benchmarks compiled C++17 fused RMSNorm & SwiGLU vs unfused PyTorch eager on CPU.
"""
from __future__ import annotations

import json
import os
import platform
import sys
import tempfile
import time
from typing import Any, Dict, List

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

from training_platform.checkpointing.manager import CheckpointManager
from training_platform.distributed.ddp import BucketedOverlapDDP, NaiveDDP
from training_platform.distributed.launcher import run_distributed
from training_platform.distributed.zero_sharding import ZeRO1ShardedAdamW, zero_memory_breakdown
from training_platform.engine.trainer import (
    SyntheticTokenDataset,
    TrainConfig,
    TrainingEngine,
    resolve_device,
)
from training_platform.kernels.fused_ops import eager_rmsnorm, eager_swiglu, fused_rmsnorm, fused_swiglu
from training_platform.model.transformer import MiniLlamaLM, TransformerConfig
from training_platform.profiling.profiler import estimate_effective_bandwidth_gbps


MODEL_CFG = TransformerConfig(
    vocab_size=4096, d_model=256, n_heads=4, n_layers=4, d_ff=688, max_seq_len=128
)


# ---------------------------------------------------------------------------
# Experiment 1: Precision Comparison (FP32 vs FP16 vs BF16 on MPS/CUDA/CPU)
# ---------------------------------------------------------------------------
def bench_precision() -> Dict[str, Any]:
    dev = resolve_device("auto")
    ds = SyntheticTokenDataset(num_samples=64, seq_len=128, vocab_size=MODEL_CFG.vocab_size, seed=42)
    results: Dict[str, Any] = {"device": str(dev), "modes": {}}

    for prec in ("fp32", "fp16", "bf16"):
        torch.manual_seed(42)
        model = MiniLlamaLM(MODEL_CFG)
        dl = DataLoader(ds, batch_size=8, shuffle=False)
        eng = TrainingEngine(
            model, TrainConfig(batch_size=8, max_steps=6, precision=prec, device=str(dev))
        )
        # 2 warmup + 4 measured steps
        hist = eng.fit(dl, max_steps=6)
        measured = hist[2:]
        avg_step_ms = sum(m.step_time_ms for m in measured) / len(measured)
        avg_tps = sum(m.tokens_per_sec for m in measured) / len(measured)
        peak_mem = max(m.peak_mem_mb for m in measured)
        results["modes"][prec] = {
            "avg_step_ms": round(avg_step_ms, 2),
            "tokens_per_sec": round(avg_tps, 1),
            "peak_mem_mb": round(peak_mem, 2),
            "final_loss": measured[-1].loss,
        }
    return results


# ---------------------------------------------------------------------------
# Experiment 2: Batch Size & Activation Checkpointing Trade-Off
# ---------------------------------------------------------------------------
def bench_batch_and_checkpointing() -> List[Dict[str, Any]]:
    dev = resolve_device("auto")
    ds = SyntheticTokenDataset(num_samples=64, seq_len=128, vocab_size=MODEL_CFG.vocab_size, seed=42)
    rows: List[Dict[str, Any]] = []

    for act_ckpt in (False, True):
        cfg = TransformerConfig(
            vocab_size=MODEL_CFG.vocab_size,
            d_model=MODEL_CFG.d_model,
            n_heads=MODEL_CFG.n_heads,
            n_layers=MODEL_CFG.n_layers,
            d_ff=MODEL_CFG.d_ff,
            max_seq_len=128,
            activation_checkpointing=act_ckpt,
        )
        for bs in (2, 4, 8, 16):
            torch.manual_seed(42)
            model = MiniLlamaLM(cfg)
            dl = DataLoader(ds, batch_size=bs, shuffle=False)
            eng = TrainingEngine(
                model, TrainConfig(batch_size=bs, max_steps=5, precision="bf16", device=str(dev))
            )
            hist = eng.fit(dl, max_steps=5)
            measured = hist[1:]
            rows.append(
                {
                    "batch_size": bs,
                    "activation_checkpointing": act_ckpt,
                    "avg_step_ms": round(sum(m.step_time_ms for m in measured) / len(measured), 2),
                    "tokens_per_sec": round(sum(m.tokens_per_sec for m in measured) / len(measured), 1),
                    "peak_mem_mb": round(max(m.peak_mem_mb for m in measured), 2),
                }
            )
    return rows


# ---------------------------------------------------------------------------
# Experiments 3 & 4: Real Multi-Process DDP Scaling & Naive vs Bucketed Overlap
# ---------------------------------------------------------------------------
def _ddp_bench_worker(
    rank: int, world_size: int, mode: str, steps: int, out_dir: str
) -> None:
    torch.set_num_threads(max(1, (os.cpu_count() or 4) // max(1, world_size)))
    cfg = TransformerConfig(vocab_size=2048, d_model=192, n_heads=4, n_layers=4, d_ff=512, max_seq_len=64)
    torch.manual_seed(42)
    base_model = MiniLlamaLM(cfg)

    if mode == "naive":
        wrapped = NaiveDDP(base_model)
        opt = torch.optim.AdamW(wrapped.module.parameters(), lr=3e-4)
    elif mode == "bucketed":
        wrapped = BucketedOverlapDDP(base_model, bucket_cap_mb=0.5)
        opt = torch.optim.AdamW(wrapped.module.parameters(), lr=3e-4)
    else:  # zero1
        wrapped = BucketedOverlapDDP(base_model, bucket_cap_mb=0.5)
        opt = ZeRO1ShardedAdamW(wrapped.module.parameters(), lr=3e-4)

    g = torch.Generator().manual_seed(100 + rank)
    x = torch.randint(0, cfg.vocab_size, (4, 64), generator=g)
    y = torch.randint(0, cfg.vocab_size, (4, 64), generator=g)

    step_times_ms: List[float] = []
    comm_times_ms: List[float] = []

    for s in range(steps + 1):  # 1 warmup + `steps` measured
        opt.zero_grad(set_to_none=True)
        t0 = time.perf_counter()
        _, loss = wrapped(x, y)
        loss.backward()
        comm_s = wrapped.sync_gradients()
        opt.step()
        step_s = time.perf_counter() - t0
        if s >= 1:
            step_times_ms.append(step_s * 1000.0)
            comm_times_ms.append(comm_s * 1000.0)

    if rank == 0:
        avg_step = sum(step_times_ms) / len(step_times_ms)
        avg_comm = sum(comm_times_ms) / len(comm_times_ms)
        global_tokens_per_step = 4 * 64 * world_size
        global_tps = global_tokens_per_step / (avg_step / 1000.0)
        opt_mb = (
            opt.optimizer_state_bytes() / (1024.0 * 1024.0)
            if hasattr(opt, "optimizer_state_bytes")
            else sum(
                v.numel() * v.element_size()
                for st in opt.state.values()
                for v in st.values()
                if isinstance(v, torch.Tensor)
            )
            / (1024.0 * 1024.0)
        )
        torch.save(
            {
                "world_size": world_size,
                "mode": mode,
                "avg_step_ms": round(avg_step, 2),
                "avg_comm_wait_ms": round(avg_comm, 2),
                "comm_pct": round((avg_comm / max(1e-6, avg_step)) * 100.0, 1),
                "global_tokens_per_sec": round(global_tps, 1),
                "rank0_opt_state_mb": round(opt_mb, 3),
            },
            os.path.join(out_dir, f"{mode}_w{world_size}.pt"),
        )


def bench_distributed_ddp_and_overlap() -> Dict[str, Any]:
    scaling_rows: List[Dict[str, Any]] = []
    overlap_rows: List[Dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as tmp:
        for ws in (1, 2, 4):
            run_distributed(_ddp_bench_worker, world_size=ws, backend="gloo", args=("bucketed", 5, tmp))
            row = torch.load(os.path.join(tmp, f"bucketed_w{ws}.pt"), weights_only=False)
            scaling_rows.append(row)

        base_tps = scaling_rows[0]["global_tokens_per_sec"]
        for r in scaling_rows:
            r["speedup"] = round(r["global_tokens_per_sec"] / max(1e-6, base_tps), 2)
            r["scaling_efficiency_pct"] = round((r["speedup"] / r["world_size"]) * 100.0, 1)

        # Compare Naive vs Bucketed Overlap vs ZeRO-1 at world_size=4
        for mode in ("naive", "bucketed", "zero1"):
            run_distributed(_ddp_bench_worker, world_size=4, backend="gloo", args=(mode, 5, tmp))
            overlap_rows.append(torch.load(os.path.join(tmp, f"{mode}_w4.pt"), weights_only=False))

    return {"scaling": scaling_rows, "overlap_and_zero_4ranks": overlap_rows}


# ---------------------------------------------------------------------------
# Experiment 5: Fused C++17 Kernels vs Unfused PyTorch Eager (RMSNorm & SwiGLU)
# ---------------------------------------------------------------------------
def bench_fused_kernels() -> Dict[str, Any]:
    torch.manual_seed(0)
    rows, dim = 4096, 1024
    x = torch.randn(rows, dim, dtype=torch.float32)
    w = torch.randn(dim, dtype=torch.float32)
    gate = torch.randn(rows, dim, dtype=torch.float32)
    up = torch.randn(rows, dim, dtype=torch.float32)

    iters = 20

    def _time_fn(fn):
        for _ in range(3):
            fn()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        return (time.perf_counter() - t0) / iters

    rms_eager_s = _time_fn(lambda: eager_rmsnorm(x, w))
    rms_cpp_s = _time_fn(lambda: fused_rmsnorm(x, w, backend="cpp"))
    rms_bytes = (x.numel() + w.numel() + x.numel()) * 4  # read x, read w, write y

    swi_eager_s = _time_fn(lambda: eager_swiglu(gate, up))
    swi_cpp_s = _time_fn(lambda: fused_swiglu(gate, up, backend="cpp"))
    swi_bytes = (gate.numel() + up.numel() + gate.numel()) * 4  # read gate, read up, write out

    return {
        "shape": f"[{rows}, {dim}] fp32 (CPU)",
        "rmsnorm": {
            "eager_ms": round(rms_eager_s * 1000.0, 3),
            "fused_cpp_ms": round(rms_cpp_s * 1000.0, 3),
            "speedup": round(rms_eager_s / max(1e-9, rms_cpp_s), 2),
            "eager_bw_gbps": estimate_effective_bandwidth_gbps(rms_bytes, rms_eager_s),
            "fused_bw_gbps": estimate_effective_bandwidth_gbps(rms_bytes, rms_cpp_s),
        },
        "swiglu": {
            "eager_ms": round(swi_eager_s * 1000.0, 3),
            "fused_cpp_ms": round(swi_cpp_s * 1000.0, 3),
            "speedup": round(swi_eager_s / max(1e-9, swi_cpp_s), 2),
            "eager_bw_gbps": estimate_effective_bandwidth_gbps(swi_bytes, swi_eager_s),
            "fused_bw_gbps": estimate_effective_bandwidth_gbps(swi_bytes, swi_cpp_s),
        },
    }


# ---------------------------------------------------------------------------
# Experiment 6: Checkpointing Overhead & Crash-Recovery Time
# ---------------------------------------------------------------------------
def bench_checkpointing() -> Dict[str, Any]:
    torch.manual_seed(0)
    model = MiniLlamaLM(MODEL_CFG)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
    x = torch.randint(0, MODEL_CFG.vocab_size, (4, 64))
    y = torch.randint(0, MODEL_CFG.vocab_size, (4, 64))
    _, loss = model(x, y)
    loss.backward()
    opt.step()

    with tempfile.TemporaryDirectory() as tmp:
        mgr = CheckpointManager(tmp)
        save_info = mgr.save(model, opt, step=10)
        m2 = MiniLlamaLM(MODEL_CFG)
        opt2 = torch.optim.AdamW(m2.parameters(), lr=3e-4)
        load_info = mgr.load(m2, opt2)

    return {
        "model_params": model.param_count(),
        "checkpoint_size_mb": save_info["size_mb"],
        "save_ms": save_info["save_ms"],
        "load_and_verify_ms": load_info["load_ms"],
    }


def generate_plots(results: Dict[str, Any], out_dir: str) -> None:
    # 1. Precision comparison
    modes = results["precision"]["modes"]
    labels = list(modes.keys())
    tps = [modes[k]["tokens_per_sec"] for k in labels]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.bar(labels, tps, color=["#64748b", "#2563eb", "#16a34a"])
    ax.set_title(f"Training Throughput by Precision ({results['precision']['device'].upper()})")
    ax.set_ylabel("Tokens / sec")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "precision_throughput.png"), dpi=150)
    plt.close(fig)

    # 2. Multi-process DDP scaling curve
    scaling = results["distributed"]["scaling"]
    ws = [r["world_size"] for r in scaling]
    gtps = [r["global_tokens_per_sec"] for r in scaling]
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(ws, gtps, marker="o", linewidth=2, color="#2563eb")
    ax.set_title("Single-Host Multi-Process DDP Scaling (CPU gloo, 1-4 Ranks)")
    ax.set_xlabel("Distributed Ranks")
    ax.set_ylabel("Global Throughput (tok/s)")
    ax.set_xticks(ws)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "ddp_scaling.png"), dpi=150)
    plt.close(fig)

    # 3. Fused C++17 vs Eager PyTorch kernels
    k = results["fused_kernels"]
    ops = ["RMSNorm", "SwiGLU"]
    eager = [k["rmsnorm"]["eager_ms"], k["swiglu"]["eager_ms"]]
    fused = [k["rmsnorm"]["fused_cpp_ms"], k["swiglu"]["fused_cpp_ms"]]
    x = [0, 1]
    w = 0.35
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.bar([i - w / 2 for i in x], eager, width=w, label="PyTorch Eager (ms)", color="#dc2626")
    ax.bar([i + w / 2 for i in x], fused, width=w, label="C++17 Fused (ms)", color="#16a34a")
    ax.set_xticks(x)
    ax.set_xticklabels(ops)
    ax.set_ylabel("Latency (ms, lower is better)")
    ax.set_title(f"Fused C++17 vs. Unfused PyTorch Eager ({k['shape']})")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "kernel_fusion.png"), dpi=150)
    plt.close(fig)


def write_markdown_report(results: Dict[str, Any], out_path: str) -> None:
    prec = results["precision"]
    prec_rows = "\n".join(
        f"| **{k.upper()}** | {v['avg_step_ms']:.2f} ms | {v['tokens_per_sec']:.1f} tok/s | {v['peak_mem_mb']:.1f} MB | {v['final_loss']:.4f} |"
        for k, v in prec["modes"].items()
    )
    bs_rows = "\n".join(
        f"| {r['batch_size']} | {'On' if r['activation_checkpointing'] else 'Off'} | {r['avg_step_ms']:.2f} ms | {r['tokens_per_sec']:.1f} tok/s | {r['peak_mem_mb']:.1f} MB |"
        for r in results["batch_and_checkpointing"]
    )
    ddp_rows = "\n".join(
        f"| {r['world_size']} | {r['avg_step_ms']:.2f} ms | {r['avg_comm_wait_ms']:.2f} ms ({r['comm_pct']:.1f}%) | {r['global_tokens_per_sec']:.1f} tok/s | {r['speedup']:.2f}× | {r['scaling_efficiency_pct']:.1f}% |"
        for r in results["distributed"]["scaling"]
    )
    ov_rows = "\n".join(
        f"| **{r['mode']}** | {r['avg_step_ms']:.2f} ms | {r['avg_comm_wait_ms']:.2f} ms ({r['comm_pct']:.1f}%) | {r['global_tokens_per_sec']:.1f} tok/s | {r['rank0_opt_state_mb']:.2f} MB |"
        for r in results["distributed"]["overlap_and_zero_4ranks"]
    )
    k = results["fused_kernels"]
    ck = results["checkpointing"]

    md = f"""# Distributed ML Training & Performance Engineering — Benchmark Report

**Host Environment:** {platform.system()} {platform.machine()} / PyTorch {torch.__version__}
**Hardware Transparency:** Experiments 1–2 run on single-accelerator `{prec['device']}`. Experiments 3–4 run real multi-process `torch.distributed` (`gloo`) on a single host's CPU cores (not a multi-node NCCL GPU cluster).

---

## 1. Mixed Precision Comparison (`{prec['device'].upper()}`, `MiniLlamaLM` B=8, T=128)

| Precision | Avg Step Time | Throughput | Peak Memory | Final Loss |
| :--- | :---: | :---: | :---: | :---: |
{prec_rows}

![Precision Throughput](precision_throughput.png)

---

## 2. Batch Size & Activation Checkpointing (`{prec['device'].upper()}`, BF16)

| Batch Size | Act. Checkpointing | Avg Step Time | Throughput | Peak Memory |
| :---: | :---: | :---: | :---: | :---: |
{bs_rows}

---

## 3. Multi-Process Distributed DDP Scaling (Single-Host CPU `gloo`, 1 → 4 Ranks)

| Ranks | Avg Step Time | Sync Wait (ms / %) | Global Throughput | Speedup | Scaling Efficiency |
| :---: | :---: | :---: | :---: | :---: | :---: |
{ddp_rows}

![DDP Scaling](ddp_scaling.png)

---

## 4. Naive AllReduce vs. Bucketed Overlap vs. ZeRO-1 Sharding (4 Ranks, CPU `gloo`)

| Strategy | Avg Step Time | Post-Bwd Comm Wait | Global Throughput | Rank-0 Optimizer State |
| :--- | :---: | :---: | :---: | :---: |
{ov_rows}

---

## 5. Kernel Fusion: Compiled C++17 Fused vs. Unfused PyTorch Eager ({k['shape']})

| Kernel | PyTorch Eager | C++17 Fused | Speedup | Eager BW | Fused BW |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **RMSNorm** | {k['rmsnorm']['eager_ms']:.3f} ms | **{k['rmsnorm']['fused_cpp_ms']:.3f} ms** | **{k['rmsnorm']['speedup']:.2f}×** | {k['rmsnorm']['eager_bw_gbps']:.2f} GB/s | **{k['rmsnorm']['fused_bw_gbps']:.2f} GB/s** |
| **SwiGLU** | {k['swiglu']['eager_ms']:.3f} ms | **{k['swiglu']['fused_cpp_ms']:.3f} ms** | **{k['swiglu']['speedup']:.2f}×** | {k['swiglu']['eager_bw_gbps']:.2f} GB/s | **{k['swiglu']['fused_bw_gbps']:.2f} GB/s** |

![Kernel Fusion](kernel_fusion.png)

---

## 6. Atomic Distributed Checkpointing Overhead & Recovery

- **Model Parameters:** {ck['model_params']:,}
- **Checkpoint Size (weights + AdamW states + RNG):** {ck['checkpoint_size_mb']:.2f} MB
- **Atomic Save + SHA-256 Manifest:** {ck['save_ms']:.2f} ms
- **Load + SHA-256 Verify + Restore:** {ck['load_and_verify_ms']:.2f} ms
"""
    with open(out_path, "w") as f:
        f.write(md)


def main() -> None:
    out_dir = os.path.dirname(__file__)
    print("[1/6] Benchmarking FP32 vs FP16 vs BF16...")
    prec = bench_precision()
    print("[2/6] Benchmarking batch sizes & activation checkpointing...")
    bs_ckpt = bench_batch_and_checkpointing()
    print("[3-4/6] Benchmarking multi-process DDP scaling, overlap, and ZeRO-1...")
    dist_res = bench_distributed_ddp_and_overlap()
    print("[5/6] Benchmarking fused C++17 kernels vs PyTorch eager...")
    kernels = bench_fused_kernels()
    print("[6/6] Benchmarking atomic checkpoint save/load overhead...")
    ckpt = bench_checkpointing()

    results = {
        "precision": prec,
        "batch_and_checkpointing": bs_ckpt,
        "distributed": dist_res,
        "fused_kernels": kernels,
        "checkpointing": ckpt,
        "zero_analytical_100M_8gpus": zero_memory_breakdown(100_000_000, world_size=8),
    }

    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    generate_plots(results, out_dir)
    write_markdown_report(results, os.path.join(out_dir, "BENCHMARK_REPORT.md"))
    print("All 6 benchmarks complete! Wrote results.json, plots, and BENCHMARK_REPORT.md.")


if __name__ == "__main__":
    main()
