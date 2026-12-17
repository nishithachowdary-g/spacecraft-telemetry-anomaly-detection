"""Integration test for Phase 03 baselines & evaluation on SMAP/MSL subset."""

from __future__ import annotations

from pathlib import Path

import pytest

from spacecraft_ai.baselines.isolation_forest import IsolationForestConfig, IsolationForestDetector
from spacecraft_ai.baselines.statistical import ZScoreConfig, ZScoreDetector
from spacecraft_ai.data.ingestion import build_channel_manifests, load_channel_array
from spacecraft_ai.evaluation.intervals import deduplicate_manifests
from spacecraft_ai.evaluation.metrics import aggregate_results, evaluate_channel
from spacecraft_ai.preprocessing.scaling import split_train_validation

RAW_DIR = Path("data/raw")
LABELS_PATH = RAW_DIR / "labeled_anomalies.csv"


@pytest.mark.integration
def test_phase03_baselines_on_smap_msl_subset() -> None:
    if not LABELS_PATH.is_file():
        pytest.skip("NASA SMAP/MSL dataset not downloaded in data/raw")

    manifests = deduplicate_manifests(build_channel_manifests(RAW_DIR, LABELS_PATH))
    by_id = {m.chan_id: m for m in manifests}

    # Verify P-2 union was preserved
    assert by_id["P-2"].anomaly_sequences == [(5300, 6575)]

    results = []
    for cid in ("P-1", "P-2", "M-6"):
        m = by_id[cid]
        train_raw = load_channel_array(m.train_path)
        test_raw = load_channel_array(m.test_path)
        tr_split, val_split = split_train_validation(train_raw, val_fraction=0.15)

        z_det = ZScoreDetector(cid, ZScoreConfig(variant="robust")).fit(tr_split)
        z_det.calibrate_threshold(val_split)
        z_out = z_det.score(test_raw)
        results.append(
            evaluate_channel(
                chan_id=cid,
                spacecraft=m.spacecraft,
                n_timesteps=len(test_raw),
                gt_intervals=m.anomaly_sequences,
                y_pred=z_out.predictions,
                valid_mask=z_out.valid_mask,
            )
        )

        if_det = IsolationForestDetector(
            cid, IsolationForestConfig(n_estimators=50, max_samples=128, random_state=42)
        ).fit(tr_split)
        if_det.calibrate_threshold(val_split)
        if_out = if_det.score(test_raw)
        assert if_out.valid_mask.sum() > 0

    agg = aggregate_results(results)
    assert agg.num_channels == 3
