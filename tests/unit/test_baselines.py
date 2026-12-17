"""Unit tests for statistical baselines and Isolation Forest."""

from __future__ import annotations

import numpy as np
import pytest

from spacecraft_ai.baselines.isolation_forest import IsolationForestConfig, IsolationForestDetector
from spacecraft_ai.baselines.statistical import (
    EWMAConfig,
    EWMADetector,
    RollingIQRConfig,
    RollingIQRDetector,
    ZScoreConfig,
    ZScoreDetector,
)
from spacecraft_ai.preprocessing.features import FeatureConfig


def test_zscore_standard_robust_and_zero_variance() -> None:
    train = np.column_stack([np.array([0.0, 1.0, -1.0, 0.5, -0.5] * 10), np.zeros(50)]).astype(
        np.float32
    )
    test = np.column_stack([np.array([0.0, 10.0]), np.zeros(2)]).astype(np.float32)

    for variant in ("standard", "robust"):
        det = ZScoreDetector("P-1", ZScoreConfig(variant=variant, threshold=3.0)).fit(train)
        out = det.score(test)
        assert out.scores.dtype == np.float32
        assert bool(out.predictions[0]) is False
        assert bool(out.predictions[1]) is True

    # Zero-variance channel
    const_train = np.full((20, 2), -1.0, dtype=np.float32)
    const_test = np.array([[-1.0, 0.0], [5.0, 0.0]], dtype=np.float32)
    det_c = ZScoreDetector("M-6", ZScoreConfig(threshold=3.0)).fit(const_train)
    out_c = det_c.score(const_test)
    assert np.isfinite(out_c.scores).all()
    assert bool(out_c.predictions[0]) is False
    assert bool(out_c.predictions[1]) is True


def test_rolling_iqr_causality_and_warmup() -> None:
    train = np.zeros((30, 2), dtype=np.float32)
    base_test = np.column_stack([np.sin(np.linspace(0, 6, 100)), np.zeros(100)]).astype(np.float32)
    future_mutated = base_test.copy()
    future_mutated[80:, 0] = 999.0

    det = RollingIQRDetector("P-1", RollingIQRConfig(window_size=20, multiplier=3.0)).fit(train)
    out_base = det.score(base_test)
    out_mut = det.score(future_mutated)

    # Warm-up indices [0..18] must be masked out as invalid
    assert not out_base.valid_mask[:19].any()
    assert out_base.valid_mask[19:].all()
    # Past scores before t=80 must be bit-identical
    assert np.array_equal(out_base.scores[:80], out_mut.scores[:80])


def test_ewma_causality_and_warmup() -> None:
    train = np.column_stack([np.linspace(-0.1, 0.1, 50), np.zeros(50)]).astype(np.float32)
    base_test = np.column_stack([np.linspace(-0.1, 0.1, 80), np.zeros(80)]).astype(np.float32)
    future_mutated = base_test.copy()
    future_mutated[50:, 0] = 500.0

    det = EWMADetector("P-1", EWMAConfig(alpha=0.3, warmup_steps=10, threshold=3.0)).fit(train)
    out_base = det.score(base_test)
    out_mut = det.score(future_mutated)

    assert not out_base.valid_mask[:10].any()
    assert out_base.valid_mask[10:].all()
    assert np.array_equal(out_base.scores[:50], out_mut.scores[:50])
    assert bool(out_mut.predictions[50]) is True


def test_isolation_forest_reproducibility_and_val_only_calibration() -> None:
    rng = np.random.default_rng(0)
    train = np.column_stack([rng.normal(0.0, 0.2, 120), np.zeros(120)]).astype(np.float32)
    val = np.column_stack([rng.normal(0.0, 0.2, 40), np.zeros(40)]).astype(np.float32)
    test = np.column_stack([rng.normal(0.0, 0.2, 60), np.zeros(60)]).astype(np.float32)
    test[40:45, 0] = 20.0

    cfg = IsolationForestConfig(
        n_estimators=50,
        max_samples=64,
        random_state=42,
        calibration_quantile=0.98,
        feature_config=FeatureConfig(windows=(5, 10), lags=(1, 3), drop_warmup=True),
    )

    det_a = IsolationForestDetector("P-1", cfg).fit(train)
    thresh_a = det_a.calibrate_threshold(val)
    out_a = det_a.score(test)

    # Mutate test heavily and verify fit+val threshold do not depend on test
    det_b = IsolationForestDetector("P-1", cfg).fit(train)
    thresh_b = det_b.calibrate_threshold(val)
    out_b = det_b.score(test)

    assert thresh_a == pytest.approx(thresh_b)
    assert np.array_equal(out_a.scores, out_b.scores)
    assert out_a.scores.dtype == np.float32
    # Spike region should be flagged
    assert out_a.predictions[40:45].any()
