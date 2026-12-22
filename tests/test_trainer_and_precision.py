"""Unit tests for MiniLlamaLM, TrainingEngine, gradient accumulation parity, and activation checkpointing."""
import torch
from torch.utils.data import DataLoader

from training_platform.engine.trainer import SyntheticTokenDataset, TrainConfig, TrainingEngine
from training_platform.model.transformer import MiniLlamaLM, TransformerConfig


def test_gradient_accumulation_matches_full_batch():
    """Verify 2 micro-batches of B=2 produce identical parameter updates to 1 batch of B=4."""
    cfg = TransformerConfig(vocab_size=256, d_model=64, n_heads=4, n_layers=2, d_ff=128, max_seq_len=32)
    ds = SyntheticTokenDataset(num_samples=8, seq_len=16, vocab_size=256, seed=7)
    x_full = torch.stack([ds[i][0] for i in range(4)])
    y_full = torch.stack([ds[i][1] for i in range(4)])

    torch.manual_seed(123)
    m_full = MiniLlamaLM(cfg)
    eng_full = TrainingEngine(m_full, TrainConfig(batch_size=4, grad_accum_steps=1, device="cpu", max_steps=5))
    res_full = eng_full.train_step([(x_full, y_full)])

    torch.manual_seed(123)
    m_acc = MiniLlamaLM(cfg)
    eng_acc = TrainingEngine(m_acc, TrainConfig(batch_size=2, grad_accum_steps=2, device="cpu", max_steps=5))
    res_acc = eng_acc.train_step([(x_full[:2], y_full[:2]), (x_full[2:], y_full[2:])])

    assert abs(res_full.loss - res_acc.loss) < 1e-5
    for p1, p2 in zip(m_full.parameters(), m_acc.parameters()):
        assert torch.allclose(p1.data, p2.data, atol=1e-5)


def test_activation_checkpointing_produces_identical_gradients():
    cfg_no = TransformerConfig(vocab_size=256, d_model=64, n_heads=4, n_layers=2, d_ff=128, max_seq_len=32, activation_checkpointing=False)
    cfg_ck = TransformerConfig(vocab_size=256, d_model=64, n_heads=4, n_layers=2, d_ff=128, max_seq_len=32, activation_checkpointing=True)

    torch.manual_seed(99)
    m_no = MiniLlamaLM(cfg_no)
    torch.manual_seed(99)
    m_ck = MiniLlamaLM(cfg_ck)

    x = torch.randint(0, 256, (2, 16))
    y = torch.randint(0, 256, (2, 16))

    _, l1 = m_no(x, y)
    l1.backward()
    _, l2 = m_ck(x, y)
    l2.backward()

    assert torch.allclose(l1, l2, atol=1e-6)
    for p1, p2 in zip(m_no.parameters(), m_ck.parameters()):
        assert torch.allclose(p1.grad, p2.grad, atol=1e-5)


def test_training_engine_reduces_loss():
    torch.manual_seed(0)
    cfg = TransformerConfig(vocab_size=128, d_model=64, n_heads=4, n_layers=2, d_ff=128, max_seq_len=32)
    model = MiniLlamaLM(cfg)
    ds = SyntheticTokenDataset(num_samples=8, seq_len=16, vocab_size=128, seed=0)
    dl = DataLoader(ds, batch_size=4, shuffle=False)
    eng = TrainingEngine(model, TrainConfig(batch_size=4, max_steps=6, lr=1e-2, warmup_steps=1, device="cpu"))
    hist = eng.fit(dl, max_steps=6)
    assert len(hist) == 6
    assert hist[-1].loss < hist[0].loss
