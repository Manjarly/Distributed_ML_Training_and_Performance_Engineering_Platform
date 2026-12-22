"""Multi-process torch.distributed launcher (gloo on CPU/macOS, nccl on multi-GPU CUDA)."""
from __future__ import annotations

import os
import socket
from typing import Any, Callable, Tuple

import torch.distributed as dist
import torch.multiprocessing as mp


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _worker_entry(
    rank: int,
    world_size: int,
    port: int,
    backend: str,
    fn: Callable[..., Any],
    args: Tuple[Any, ...],
) -> None:
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend=backend, rank=rank, world_size=world_size)
    try:
        fn(rank, world_size, *args)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def run_distributed(
    fn: Callable[..., Any],
    world_size: int = 2,
    backend: str = "gloo",
    args: Tuple[Any, ...] = (),
) -> None:
    """Spawn `world_size` local OS processes joined into a torch.distributed process group."""
    port = find_free_port()
    mp.spawn(
        _worker_entry,
        args=(world_size, port, backend, fn, args),
        nprocs=world_size,
        join=True,
    )
