"""Integration test for Phase 05 LSTM Autoencoder + ModelRegistry on a real channel."""

from __future__ import annotations

from pathlib import Path

import pytest

from spacecraft_ai.data.ingestion import build_channel_manifests, load_channel_array
from spacecraft_ai.evaluation.intervals import deduplicate_manifests
from spacecraft_ai.evaluation.metrics import evaluate_channel
from spacecraft_ai.preprocessing.scaling import split_train_validation
from spacecraft_ai.registry.model_registry import ModelRecord, ModelRegistry
from spacecraft_ai.training.autoencoder_trainer import (
    AutoencoderTrainingConfig,
    calibrate_reconstruction_threshold,
    reconstruct_and_score,
    train_channel_autoencoder,
)

RAW_DIR = Path("data/raw")
LABELS_PATH = RAW_DIR / "labeled_anomalies.csv"


@pytest.mark.integration
def test_phase05_autoencoder_and_registry_end_to_end(tmp_path: Path) -> None:
    if not LABELS_PATH.is_file():
        pytest.skip("NASA SMAP/MSL dataset not downloaded in data/raw")

    manifests = deduplicate_manifests(build_channel_manifests(RAW_DIR, LABELS_PATH))
    manifest = next(m for m in manifests if m.chan_id == "M-1")
    train_raw = load_channel_array(manifest.train_path)
    test_raw = load_channel_array(manifest.test_path)

    cfg = AutoencoderTrainingConfig(
        sequence_length=30, hidden_dim=16, latent_dim=8, epochs=3, seed=42
    )
    res = train_channel_autoencoder(
        train_raw, chan_id="M-1", config=cfg, artifact_dir=tmp_path / "artifacts"
    )
    _, val_split = split_train_validation(train_raw, val_fraction=cfg.val_fraction)
    val_rec = reconstruct_and_score(res.model, res.preprocessor, val_split, chan_id="M-1")
    thresh = calibrate_reconstruction_threshold(val_rec.errors, val_rec.valid_mask)
    test_rec = reconstruct_and_score(res.model, res.preprocessor, test_raw, chan_id="M-1")
    preds = (test_rec.errors > thresh) & test_rec.valid_mask

    ev = evaluate_channel(
        chan_id="M-1",
        spacecraft="MSL",
        n_timesteps=len(test_raw),
        gt_intervals=manifest.anomaly_sequences,
        y_pred=preds,
        valid_mask=test_rec.valid_mask,
    )
    assert ev.pointwise.evaluated_timesteps == len(test_raw)

    reg = ModelRegistry(tmp_path / "registry.json")
    assert res.checkpoint_dir is not None
    reg.register(
        ModelRecord(
            model_id="ae_m1_test",
            model_family="lstm_autoencoder",
            algorithm_name="lstm_autoencoder",
            chan_id="M-1",
            evaluation_metrics={"ev_f1": ev.event.event_f1},
            evaluation_protocol="chronological_85_15_p2_union_v1",
            artifact_paths={
                "checkpoint_dir": str(res.checkpoint_dir),
                "weights": str(res.checkpoint_dir / "weights.pt"),
                "preprocessor": str(res.checkpoint_dir / "preprocessor.json"),
            },
        )
    )
    loaded_model, loaded_prep, _ = reg.load_artifact("ae_m1_test")
    assert loaded_prep is not None
    assert loaded_model.config.sequence_length == 30
