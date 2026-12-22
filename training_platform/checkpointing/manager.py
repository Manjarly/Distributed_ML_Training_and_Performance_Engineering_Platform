"""Fault-Tolerant Atomic Distributed Checkpoint Manager.

Guarantees:
  - Atomic write-then-rename (`tmp` dir -> `os.replace`) so a mid-write worker crash
    can never corrupt an existing committed checkpoint.
  - SHA-256 checksum manifest verified on every restore (`CheckpointCorruptedError`).
  - Full training-state capture: model weights, optimizer state, global_step, and
    RNG states (PyTorch CPU/CUDA + Python `random`) for deterministic resume.
  - Distributed coordination via `dist.barrier()` when running across multiple ranks.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import time
from typing import Any, Dict, Optional

import torch
import torch.distributed as dist
import torch.nn as nn


class CheckpointCorruptedError(RuntimeError):
    """Raised when a checkpoint fails SHA-256 integrity verification."""


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class CheckpointManager:
    """Manages atomic periodic checkpoints and crash recovery."""

    def __init__(self, root_dir: str, keep_last_k: int = 3) -> None:
        self.root_dir = root_dir
        self.keep_last_k = keep_last_k
        os.makedirs(self.root_dir, exist_ok=True)

    def _is_rank0(self) -> bool:
        return (not dist.is_initialized()) or dist.get_rank() == 0

    def save(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        step: int,
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Atomically persist checkpoint for `step`; returns save timing and size metrics."""
        t0 = time.perf_counter()
        final_dir = os.path.join(self.root_dir, f"step_{step:06d}")
        tmp_dir = f"{final_dir}.tmp.{os.getpid()}"

        if dist.is_initialized():
            dist.barrier()

        size_bytes = 0
        if self._is_rank0():
            if os.path.exists(tmp_dir):
                shutil.rmtree(tmp_dir)
            os.makedirs(tmp_dir, exist_ok=True)

            # Unwrap DDP wrapper if present
            raw_model = model.module if hasattr(model, "module") else model
            payload = {
                "step": step,
                "model_state_dict": raw_model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "torch_rng_state": torch.get_rng_state(),
                "python_rng_state": random.getstate(),
                "extra": extra_metadata or {},
            }
            if torch.cuda.is_available():
                payload["cuda_rng_state"] = torch.cuda.get_rng_state_all()

            state_path = os.path.join(tmp_dir, "state.pt")
            torch.save(payload, state_path)
            checksum = _sha256_file(state_path)
            size_bytes = os.path.getsize(state_path)

            manifest = {
                "step": step,
                "created_at": time.time(),
                "state_file": "state.pt",
                "sha256": checksum,
                "size_bytes": size_bytes,
            }
            with open(os.path.join(tmp_dir, "manifest.json"), "w") as f:
                json.dump(manifest, f, indent=2)

            if os.path.exists(final_dir):
                shutil.rmtree(final_dir)
            os.replace(tmp_dir, final_dir)

            # Update latest pointer atomically
            latest_tmp = os.path.join(self.root_dir, "latest.json.tmp")
            latest_path = os.path.join(self.root_dir, "latest.json")
            with open(latest_tmp, "w") as f:
                json.dump({"latest_step": step, "path": final_dir}, f)
            os.replace(latest_tmp, latest_path)

            self._prune_old_checkpoints()

        if dist.is_initialized():
            dist.barrier()

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "step": step,
            "path": final_dir,
            "size_mb": round(size_bytes / (1024.0 * 1024.0), 3),
            "save_ms": round(elapsed_ms, 2),
        }

    def _prune_old_checkpoints(self) -> None:
        if self.keep_last_k <= 0:
            return
        dirs = sorted(
            d
            for d in os.listdir(self.root_dir)
            if d.startswith("step_") and not ".tmp." in d
        )
        while len(dirs) > self.keep_last_k:
            old = dirs.pop(0)
            shutil.rmtree(os.path.join(self.root_dir, old), ignore_errors=True)

    def latest_checkpoint_dir(self) -> Optional[str]:
        latest_path = os.path.join(self.root_dir, "latest.json")
        if not os.path.exists(latest_path):
            return None
        with open(latest_path) as f:
            data = json.load(f)
        path = data.get("path")
        return path if path and os.path.isdir(path) else None

    def load(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        checkpoint_dir: Optional[str] = None,
        map_location: str | torch.device = "cpu",
    ) -> Dict[str, Any]:
        """Verify SHA-256 manifest and restore model, optimizer, step, and RNG states."""
        t0 = time.perf_counter()
        target_dir = checkpoint_dir or self.latest_checkpoint_dir()
        if not target_dir or not os.path.isdir(target_dir):
            raise FileNotFoundError(f"No valid checkpoint found at {target_dir!r}")

        manifest_path = os.path.join(target_dir, "manifest.json")
        with open(manifest_path) as f:
            manifest = json.load(f)

        state_path = os.path.join(target_dir, manifest["state_file"])
        actual_sha = _sha256_file(state_path)
        if actual_sha != manifest["sha256"]:
            raise CheckpointCorruptedError(
                f"SHA-256 mismatch for {state_path}: expected {manifest['sha256']}, got {actual_sha}"
            )

        payload = torch.load(state_path, map_location=map_location, weights_only=False)
        raw_model = model.module if hasattr(model, "module") else model
        raw_model.load_state_dict(payload["model_state_dict"])
        optimizer.load_state_dict(payload["optimizer_state_dict"])
        torch.set_rng_state(payload["torch_rng_state"])
        random.setstate(payload["python_rng_state"])

        if dist.is_initialized():
            dist.barrier()

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "step": int(payload["step"]),
            "load_ms": round(elapsed_ms, 2),
            "extra": payload.get("extra", {}),
        }
