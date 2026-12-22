# ADR-005: Atomic Distributed Checkpointing with SHA-256 Manifests

**Status:** Accepted

## Context
Long-running distributed training jobs experience node preemptions and hardware faults. Writing directly over `latest/state.pt` risks half-written, corrupted checkpoints if a crash occurs mid-flush, and omitting RNG states causes post-resume loss divergence.

## Decision
Implement `CheckpointManager` (`training_platform/checkpointing/manager.py`) using:
1. **Atomic write-then-rename:** Write `state.pt` + `manifest.json` (containing SHA-256 digest and byte size) to `step_XXXXXX.tmp.<pid>`, then atomically publish via `os.replace()` and update `latest.json` atomically.
2. **Full state capture:** Save unwrapped model weights, optimizer state, `global_step`, and PyTorch/CUDA/Python RNG states.
3. **Integrity verification on restore:** Recompute SHA-256 before `torch.load` and raise `CheckpointCorruptedError` on any mismatch, preventing silent weight corruption.
4. **Distributed coordination:** Synchronize ranks with `dist.barrier()` before and after rank-0 checkpoint writes.
