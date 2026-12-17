"""Integration tests for Phase 02 EDA & preprocessing on a subset of NASA SMAP/MSL."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from spacecraft_ai.data.ingestion import build_channel_manifests, load_channel_array
from spacecraft_ai.eda.statistics import compute_channel_eda_stats
from spacecraft_ai.preprocessing.features import FeatureConfig, extract_causal_features
from spacecraft_ai.preprocessing.scaling import (
    ChannelPreprocessor,
    PreprocessingConfig,
    split_train_validation,
)
from spacecraft_ai.preprocessing.windowing import SlidingWindowSequence, WindowConfig

RAW_DIR = Path("data/raw")
LABELS_PATH = RAW_DIR / "labeled_anomalies.csv"


@pytest.mark.integration
def test_phase02_pipeline_on_smap_and_msl_subset() -> None:
    if not LABELS_PATH.is_file():
        pytest.skip("NASA SMAP/MSL dataset not downloaded in data/raw")

    manifests = build_channel_manifests(RAW_DIR, LABELS_PATH)
    by_id = {m.chan_id: m for m in manifests}

    for cid in ("P-1", "M-6"):
        manifest = by_id[cid]
        stats = compute_channel_eda_stats(manifest)
        assert stats.non_finite_train == 0
        assert stats.non_finite_test == 0

        train_raw = load_channel_array(manifest.train_path)
        test_raw = load_channel_array(manifest.test_path)

        tr_split, val_split = split_train_validation(train_raw, val_fraction=0.15)
        prep = ChannelPreprocessor(cid, PreprocessingConfig(scaler_method="robust")).fit(tr_split)

        tr_scaled = prep.transform(tr_split)
        val_scaled = prep.transform(val_split)
        te_scaled = prep.transform(test_raw)

        assert val_scaled.dtype == np.float32
        assert tr_scaled.dtype == np.float32
        assert np.isfinite(te_scaled).all()

        win_seq = SlidingWindowSequence(
            te_scaled,
            chan_id=cid,
            split_name="test",
            config=WindowConfig(window_size=250, stride=1, horizon=1),
        )
        assert len(win_seq) == len(te_scaled) - 251 + 1
        x_0, y_0 = win_seq[0]
        assert x_0.shape == (250, te_scaled.shape[1])
        assert x_0.dtype == np.float32

        fm = extract_causal_features(
            te_scaled,
            chan_id=cid,
            split_name="test",
            config=FeatureConfig(windows=(5, 20), lags=(1, 5), drop_warmup=True),
        )
        assert fm.features.dtype == np.float32
        assert len(fm.features) == len(te_scaled) - fm.warmup_steps
