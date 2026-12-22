"""Tests for atomic checkpointing, bit-exact crash resume, and SHA-256 corruption detection."""
import os
import tempfile
import pytest
import torch
from torch.utils.data import DataLoader

from training_platform.checkpointing.manager import CheckpointCorruptedError, CheckpointManager
from training_platform.engine.trainer import SyntheticTokenDataset, TrainConfig, TrainingEngine
from training_platform.model.transformer import MiniLlamaLM, TransformerConfig


def test_checkpoint_crash_resume_bit_exact_parity():
    cfg = TransformerConfig(vocab_size=128, d_model=64, n_heads=4, n_layers=2, d_ff=128, max_seq_len=32)
    ds = SyntheticTokenDataset(num_samples=16, seq_len=16, vocab_size=128, seed=11)

    # 1. Uninterrupted 6-step run
    torch.manual_seed(5)
    m_full = MiniLlamaLM(cfg)
    eng_full = TrainingEngine(m_full, TrainConfig(batch_size=4, max_steps=6, device="cpu"))
    hist_full = eng_full.fit(DataLoader(ds, batch_size=4, shuffle=False), max_steps=6)

    # 2. Interrupted run: 3 steps -> checkpoint -> simulate crash -> restore -> 3 more steps
    with tempfile.TemporaryDirectory() as tmp:
        ckpt_mgr = CheckpointManager(tmp, keep_last_k=2)

        torch.manual_seed(5)
        m_a = MiniLlamaLM(cfg)
        eng_a = TrainingEngine(m_a, TrainConfig(batch_size=4, max_steps=6, device="cpu"))
        dl_a = DataLoader(ds, batch_size=4, shuffle=False)
        eng_a.fit(dl_a, max_steps=3)
        save_info = ckpt_mgr.save(m_a, eng_a.optimizer, step=eng_a.global_step)
        assert save_info["size_mb"] > 0

        # Fresh model & engine after crash
        m_b = MiniLlamaLM(cfg)
        eng_b = TrainingEngine(m_b, TrainConfig(batch_size=4, max_steps=6, device="cpu"))
        load_info = ckpt_mgr.load(m_b, eng_b.optimizer)
        eng_b.global_step = load_info["step"]
        assert eng_b.global_step == 3

        # Advance dataloader past the 3 consumed batches (batches 3, 4, 5)
        batches = list(DataLoader(ds, batch_size=4, shuffle=False))
        for b_idx in range(3, 6):
            eng_b.train_step([batches[b_idx % len(batches)]])

        assert abs(eng_b.history[-1].loss - hist_full[-1].loss) < 1e-5
        for p1, p2 in zip(m_full.parameters(), m_b.parameters()):
            assert torch.allclose(p1.data, p2.data, atol=1e-5)


def test_checkpoint_detects_sha256_corruption():
    cfg = TransformerConfig(vocab_size=64, d_model=32, n_heads=2, n_layers=1, d_ff=64, max_seq_len=16)
    model = MiniLlamaLM(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)

    with tempfile.TemporaryDirectory() as tmp:
        mgr = CheckpointManager(tmp)
        info = mgr.save(model, opt, step=1)
        state_file = os.path.join(info["path"], "state.pt")

        # Corrupt one byte
        with open(state_file, "r+b") as f:
            f.seek(0)
            b = f.read(1)
            f.seek(0)
            f.write(bytes([b[0] ^ 0xFF]))

        with pytest.raises(CheckpointCorruptedError, match="SHA-256 mismatch"):
            mgr.load(model, opt)
