"""Unit tests for CPU LSTMAutoencoder, overlapping reconstruction, and calibration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from spacecraft_ai.evaluation.metrics import evaluate_channel
from spacecraft_ai.models.lstm_autoencoder import (
    LSTMAutoencoder,
    LSTMAutoencoderConfig,
    load_autoencoder_checkpoint,
)
from spacecraft_ai.training.autoencoder_trainer import (
    AutoencoderTrainingConfig,
    calibrate_reconstruction_threshold,
    reconstruct_and_score,
    train_channel_autoencoder,
)


def test_autoencoder_shapes_forward_and_backprop_cpu() -> None:
    cfg = LSTMAutoencoderConfig(
        input_dim=6, hidden_dim=16, latent_dim=8, num_layers=2, dropout=0.1, sequence_length=12
    )
    model = LSTMAutoencoder(cfg)
    x = torch.randn(4, 12, 6, dtype=torch.float32)
    z = model.encode(x)
    recon = model(x)

    assert z.shape == (4, 8)
    assert recon.shape == (4, 12, 6)
    assert recon.device.type == "cpu"
    assert recon.dtype == torch.float32

    loss = torch.nn.functional.mse_loss(recon, x)
    loss.backward()
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)


def test_autoencoder_training_checkpoint_and_overlapping_scoring(tmp_path: Path) -> None:
    t = np.linspace(0, 10 * np.pi, 140, dtype=np.float32)
    train_raw = np.column_stack([np.sin(t), np.zeros((len(t), 2), dtype=np.float32)])

    cfg = AutoencoderTrainingConfig(
        sequence_length=10,
        hidden_dim=16,
        latent_dim=8,
        batch_size=32,
        epochs=20,
        lr=1e-2,
        patience=5,
        seed=42,
    )
    res_a = train_channel_autoencoder(
        train_raw, chan_id="SYN-AE", config=cfg, artifact_dir=tmp_path
    )
    res_b = train_channel_autoencoder(train_raw, chan_id="SYN-AE", config=cfg)

    assert res_a.train_losses[0] == res_b.train_losses[0]
    assert res_a.train_losses[-1] < res_a.train_losses[0] * 0.7
    assert res_a.checkpoint_dir is not None

    loaded, meta = load_autoencoder_checkpoint(res_a.checkpoint_dir)
    assert meta["chan_id"] == "SYN-AE"

    # Test overlapping reconstruction counts & spike alignment
    test_raw = train_raw[:40].copy()
    test_raw[20, 0] = 10.0
    rec = reconstruct_and_score(
        loaded, res_a.preprocessor, test_raw, chan_id="SYN-AE", stride=1, score_mode="target_col"
    )
    assert rec.errors.dtype == np.float32
    assert rec.valid_mask.all()
    assert rec.overlap_counts[0] == 1
    assert rec.overlap_counts[20] == 10
    assert rec.overlap_counts[-1] == 1
    assert int(np.argmax(rec.errors)) == 20


def test_calibration_constant_short_and_evaluation_integration() -> None:
    # Short sequence (<5 valid)
    short_thresh = calibrate_reconstruction_threshold(
        np.array([0.01, 0.02], dtype=np.float32), np.array([True, True])
    )
    assert short_thresh > 0

    # Constant validation errors
    const_thresh = calibrate_reconstruction_threshold(
        np.full(30, 0.05, dtype=np.float32), np.ones(30, dtype=bool), method="robust_mad", mad_k=4.0
    )
    assert const_thresh > 0.05

    # Val quantile method
    q_thresh = calibrate_reconstruction_threshold(
        np.linspace(0.0, 1.0, 101, dtype=np.float32),
        np.ones(101, dtype=bool),
        method="val_quantile",
        quantile=0.95,
    )
    assert q_thresh == pytest.approx(0.95)

    # Integration with evaluation engine
    ev = evaluate_channel(
        chan_id="SYN",
        spacecraft="SMAP",
        n_timesteps=20,
        gt_intervals=[(10, 12)],
        y_pred=np.array([i in (10, 11, 12) for i in range(20)], dtype=bool),
    )
    assert ev.event.event_f1 == pytest.approx(1.0)
