# ADR-003: Mixed Precision (FP16 vs. BF16) & Activation Checkpointing

**Status:** Accepted

## Context
FP32 training doubles memory bandwidth pressure compared to 16-bit formats and underutilizes Tensor Cores / Apple Silicon FP16/BF16 pipelines. Meanwhile, storing all intermediate transformer activations scales memory linearly with `batch_size × seq_len × n_layers`.

## Decision
Support `fp32`, `fp16` (with `GradScaler` on CUDA), and `bf16` autocast in `TrainingEngine`, plus optional per-block activation checkpointing (`torch.utils.checkpoint(..., use_reentrant=False)`) in `MiniLlamaLM`.

## Trade-offs
- **BF16 vs. FP16:** BF16 shares FP32's 8-bit exponent range (eliminating gradient underflow and `GradScaler` complexity), while FP16 has 3 extra mantissa bits but narrower dynamic range.
- **Activation Checkpointing:** Reduces activation memory from `O(L)` to `O(1)` per block at the cost of ~33% extra compute (recomputing each block's forward pass during backward). Worthwhile whenever memory limits batch size below the GPU's compute-saturation knee.
