"""Unit tests for CPU LSTMForecaster, training convergence, checkpoints, and alignment."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from spacecraft_ai.models.lstm_forecaster import (
    LSTMForecaster,
    LSTMForecasterConfig,
    load_lstm_checkpoint,
    save_lstm_checkpoint,
)
from spacecraft_ai.training.forecasting import forecast_and_score
from spacecraft_ai.training.trainer import TrainingConfig, train_channel_forecaster


def test_lstm_shapes_forward_backward_cpu() -> None:
    cfg = LSTMForecasterConfig(input_dim=5, hidden_dim=16, num_layers=2, dropout=0.1, horizon=1)
    model = LSTMForecaster(cfg)
    x = torch.randn(4, 20, 5, dtype=torch.float32)
    out = model(x)

    assert out.device.type == "cpu"
    assert out.dtype == torch.float32
    assert out.shape == (4, 1)

    loss = out.pow(2).mean()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None for g in grads)


def test_lstm_convergence_early_stopping_checkpoint_and_alignment(tmp_path: Path) -> None:
    t = np.linspace(0, 12 * np.pi, 180, dtype=np.float32)
    signal = np.sin(t)
    train_raw = np.column_stack([signal, np.zeros((len(t), 2), dtype=np.float32)])

    cfg = TrainingConfig(
        window_size=16,
        hidden_dim=16,
        num_layers=1,
        batch_size=32,
        epochs=25,
        lr=1e-2,
        patience=5,
        seed=42,
    )
    res_a = train_channel_forecaster(
        train_raw, chan_id="SYN-1", config=cfg, artifact_dir=tmp_path
    )
    res_b = train_channel_forecaster(train_raw, chan_id="SYN-1", config=cfg)

    # Reproducibility check
    assert res_a.train_losses[0] == res_b.train_losses[0]
    # Training loss should decrease cleanly on a smooth sine wave
    assert res_a.train_losses[-1] < res_a.train_losses[0] * 0.5
    assert res_a.checkpoint_dir is not None

    # Checkpoint round-trip
    loaded_model, meta = load_lstm_checkpoint(res_a.checkpoint_dir)
    assert meta["chan_id"] == "SYN-1"

    # Inference alignment & error calculation on test with spike
    test_raw = train_raw[:60].copy()
    test_raw[40, 0] = 8.0
    fc = forecast_and_score(
        loaded_model,
        res_a.preprocessor,
        test_raw,
        chan_id="SYN-1",
        split_name="test",
        window_size=16,
        horizon=1,
    )
    # First 16 indices [0..15] are unpredicted warm-up
    assert not fc.valid_mask[:16].any()
    assert fc.valid_mask[16:].all()
    assert fc.abs_errors.dtype == np.float32
    assert np.allclose(fc.sq_errors, fc.abs_errors**2, atol=1e-5)
    # Spike at t=40 must yield the largest prediction error
    assert int(np.argmax(fc.abs_errors)) == 40
    # Unused save helper smoke check
    save_lstm_checkpoint(tmp_path / "extra", loaded_model)
