"""Integration test for Phase 04 CPU LSTM Forecaster on a real NASA channel."""

from __future__ import annotations

from pathlib import Path

import pytest

from spacecraft_ai.data.ingestion import build_channel_manifests, load_channel_array
from spacecraft_ai.detection.dynamic_threshold import DynamicThresholder
from spacecraft_ai.evaluation.intervals import deduplicate_manifests
from spacecraft_ai.evaluation.metrics import evaluate_channel
from spacecraft_ai.preprocessing.scaling import split_train_validation
from spacecraft_ai.training.forecasting import forecast_and_score
from spacecraft_ai.training.trainer import TrainingConfig, train_channel_forecaster

RAW_DIR = Path("data/raw")
LABELS_PATH = RAW_DIR / "labeled_anomalies.csv"


@pytest.mark.integration
def test_phase04_lstm_end_to_end_on_real_channel(tmp_path: Path) -> None:
    if not LABELS_PATH.is_file():
        pytest.skip("NASA SMAP/MSL dataset not downloaded in data/raw")

    manifests = deduplicate_manifests(build_channel_manifests(RAW_DIR, LABELS_PATH))
    manifest = next(m for m in manifests if m.chan_id == "M-1")
    train_raw = load_channel_array(manifest.train_path)
    test_raw = load_channel_array(manifest.test_path)

    cfg = TrainingConfig(window_size=50, hidden_dim=32, num_layers=1, epochs=3, seed=42)
    res = train_channel_forecaster(
        train_raw, chan_id="M-1", config=cfg, artifact_dir=tmp_path
    )
    _, val_split = split_train_validation(train_raw, val_fraction=cfg.val_fraction)

    val_fc = forecast_and_score(
        res.model, res.preprocessor, val_split, chan_id="M-1", split_name="val", window_size=50
    )
    test_fc = forecast_and_score(
        res.model, res.preprocessor, test_raw, chan_id="M-1", split_name="test", window_size=50
    )
    dyn = DynamicThresholder().apply(
        test_fc.abs_errors,
        test_fc.valid_mask,
        val_errors=val_fc.abs_errors,
        val_valid_mask=val_fc.valid_mask,
    )
    ev = evaluate_channel(
        chan_id="M-1",
        spacecraft="MSL",
        n_timesteps=len(test_raw),
        gt_intervals=manifest.anomaly_sequences,
        y_pred=dyn.predictions,
        valid_mask=dyn.valid_mask,
    )
    assert ev.pointwise.evaluated_timesteps == len(test_raw) - 50
