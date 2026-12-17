"""Unit tests for Telemanom-inspired nonparametric dynamic thresholding."""

from __future__ import annotations

import numpy as np

from spacecraft_ai.detection.dynamic_threshold import DynamicThresholdConfig, DynamicThresholder


def test_dynamic_threshold_detects_clear_spike_and_masks_warmup() -> None:
    n = 200
    valid_mask = np.ones(n, dtype=bool)
    valid_mask[:20] = False

    errors = np.full(n, 0.05, dtype=np.float32)
    rng = np.random.default_rng(7)
    errors += rng.normal(0.0, 0.01, size=n).astype(np.float32)
    errors = np.abs(errors)
    errors[120:132] = 2.5

    thresholder = DynamicThresholder(DynamicThresholdConfig())
    res = thresholder.apply(errors, valid_mask)

    assert not res.predictions[:20].any()
    assert res.predictions[120:132].any()
    assert any(s <= 132 and e >= 120 for s, e in res.intervals)


def test_dynamic_threshold_handles_degenerate_and_short_sequences() -> None:
    thresholder = DynamicThresholder()

    # Short sequence (<5 valid points)
    short_err = np.array([0.1, 0.2, 0.3], dtype=np.float32)
    short_res = thresholder.apply(short_err, np.ones(3, dtype=bool))
    assert short_res.intervals == []
    assert not short_res.predictions.any()

    # Constant zero-variance error sequence
    const_err = np.full(50, 0.1, dtype=np.float32)
    const_res = thresholder.apply(const_err, np.ones(50, dtype=bool))
    assert const_res.intervals == []
    assert not const_res.predictions.any()


def test_causal_smoothing_no_future_leakage() -> None:
    thresholder = DynamicThresholder()
    vm = np.ones(60, dtype=bool)
    err_a = np.full(60, 0.1, dtype=np.float32)
    err_b = err_a.copy()
    err_b[45:] = 10.0

    sm_a = thresholder.smooth_errors(err_a, vm)
    sm_b = thresholder.smooth_errors(err_b, vm)
    assert np.array_equal(sm_a[:45], sm_b[:45])
