"""Multi-process torch.distributed (gloo) tests for BucketedOverlapDDP and ZeRO1ShardedAdamW."""
import os
import tempfile
import torch
import torch.distributed as dist

from training_platform.distributed.ddp import BucketedOverlapDDP, NaiveDDP
from training_platform.distributed.launcher import run_distributed
from training_platform.distributed.zero_sharding import ZeRO1ShardedAdamW, zero_memory_breakdown
from training_platform.model.transformer import MiniLlamaLM, TransformerConfig


def _ddp_parity_worker(rank: int, world_size: int, out_dir: str) -> None:
    cfg = TransformerConfig(vocab_size=128, d_model=64, n_heads=4, n_layers=2, d_ff=128, max_seq_len=32)

    torch.manual_seed(42)
    m_naive = NaiveDDP(MiniLlamaLM(cfg))
    torch.manual_seed(42)
    m_bucket = BucketedOverlapDDP(MiniLlamaLM(cfg), bucket_cap_mb=0.01)

    # Distinct data per rank
    g = torch.Generator().manual_seed(100 + rank)
    x = torch.randint(0, 128, (2, 16), generator=g)
    y = torch.randint(0, 128, (2, 16), generator=g)

    _, loss_n = m_naive(x, y)
    loss_n.backward()
    m_naive.sync_gradients()

    _, loss_b = m_bucket(x, y)
    loss_b.backward()
    m_bucket.sync_gradients()

    max_diff = 0.0
    for p1, p2 in zip(m_naive.module.parameters(), m_bucket.module.parameters()):
        diff = (p1.grad - p2.grad).abs().max().item()
        max_diff = max(max_diff, diff)

    torch.save({"max_diff": max_diff}, os.path.join(out_dir, f"ddp_rank{rank}.pt"))


def _zero1_worker(rank: int, world_size: int, out_dir: str) -> None:
    cfg = TransformerConfig(vocab_size=128, d_model=64, n_heads=4, n_layers=2, d_ff=128, max_seq_len=32)

    # Unsharded DDP baseline
    torch.manual_seed(7)
    m_ddp = BucketedOverlapDDP(MiniLlamaLM(cfg), bucket_cap_mb=0.05)
    opt_ddp = torch.optim.AdamW(m_ddp.module.parameters(), lr=1e-3, weight_decay=0.01)

    # ZeRO-1 sharded optimizer
    torch.manual_seed(7)
    m_zero = BucketedOverlapDDP(MiniLlamaLM(cfg), bucket_cap_mb=0.05)
    opt_zero = ZeRO1ShardedAdamW(m_zero.module.parameters(), lr=1e-3, weight_decay=0.01)

    g = torch.Generator().manual_seed(200 + rank)
    x = torch.randint(0, 128, (2, 16), generator=g)
    y = torch.randint(0, 128, (2, 16), generator=g)

    for _ in range(2):
        opt_ddp.zero_grad(set_to_none=True)
        _, l1 = m_ddp(x, y)
        l1.backward()
        m_ddp.sync_gradients()
        opt_ddp.step()

        opt_zero.zero_grad(set_to_none=True)
        _, l2 = m_zero(x, y)
        l2.backward()
        m_zero.sync_gradients()
        opt_zero.step()

    max_param_diff = max(
        (p1.data - p2.data).abs().max().item()
        for p1, p2 in zip(m_ddp.module.parameters(), m_zero.module.parameters())
    )
    ddp_opt_bytes = sum(
        v.numel() * v.element_size()
        for st in opt_ddp.state.values()
        for v in st.values()
        if isinstance(v, torch.Tensor)
    )
    zero_opt_bytes = opt_zero.optimizer_state_bytes()
    torch.save(
        {
            "max_param_diff": max_param_diff,
            "ddp_opt_bytes": ddp_opt_bytes,
            "zero_opt_bytes": zero_opt_bytes,
        },
        os.path.join(out_dir, f"zero_rank{rank}.pt"),
    )


def test_bucketed_overlap_ddp_matches_naive_ddp():
    with tempfile.TemporaryDirectory() as tmp:
        run_distributed(_ddp_parity_worker, world_size=2, backend="gloo", args=(tmp,))
        for r in range(2):
            res = torch.load(os.path.join(tmp, f"ddp_rank{r}.pt"), weights_only=False)
            assert res["max_diff"] < 1e-5


def test_zero1_sharded_optimizer_parity_and_memory_savings():
    with tempfile.TemporaryDirectory() as tmp:
        run_distributed(_zero1_worker, world_size=2, backend="gloo", args=(tmp,))
        for r in range(2):
            res = torch.load(os.path.join(tmp, f"zero_rank{r}.pt"), weights_only=False)
            assert res["max_param_diff"] < 1e-5
            # Each rank in ZeRO-1 holds strictly less optimizer state than unsharded DDP
            assert res["zero_opt_bytes"] < res["ddp_opt_bytes"] * 0.65


def test_zero_memory_breakdown_monotonic():
    b = zero_memory_breakdown(param_count=100_000_000, world_size=8)
    assert b["zero_3_fsdp"]["total_mb"] < b["zero_2"]["total_mb"] < b["zero_1"]["total_mb"] < b["ddp"]["total_mb"]
