# ADR-001: Choosing Between DDP, ZeRO-1/2, and FSDP (ZeRO-3)

**Status:** Accepted

## Context
Standard Distributed Data Parallel (DDP) replicates model parameters, gradients, and FP32 AdamW optimizer states (16 bytes/parameter total in mixed precision) on every GPU. As model size grows, optimizer states alone (12 bytes/param: FP32 master weights + 1st & 2nd moments) exhaust VRAM long before compute saturates.

## Decision
Implement both **DDP** (`BucketedOverlapDDP`) and **ZeRO Stage-1** (`ZeRO1ShardedAdamW`), accompanied by an exact per-rank memory analyzer (`zero_memory_breakdown`) covering DDP, ZeRO-1, ZeRO-2, and ZeRO-3 (FSDP).

## Trade-offs
- **DDP:** Lowest communication volume (`2 × Ψ` per step via AllReduce). Best when weights + gradients + optimizer states comfortably fit on a single GPU.
- **ZeRO-1 (`ZeRO1ShardedAdamW`):** Cuts optimizer memory by `1 / N` with identical communication volume to DDP (ReduceScatter gradients + AllGather/Broadcast updated parameter shards). Ideal default once optimizer states become the memory bottleneck.
- **ZeRO-3 / FSDP:** Shards parameters, gradients, and optimizer states (`1 / N` memory across all three), but adds `1.5×` communication volume (AllGather weights before forward and again before backward) and requires high-bandwidth NVLink/InfiniBand interconnects to avoid communication-bound stalls.
