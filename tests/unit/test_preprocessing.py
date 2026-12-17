"""Unit tests for leakage-safe scaling, lazy windowing, and causal feature engineering."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from spacecraft_ai.preprocessing.features import FeatureConfig, extract_causal_features
from spacecraft_ai.preprocessing.scaling import (
    ChannelPreprocessor,
    PreprocessingConfig,
    impute_missing_values,
    split_train_validation,
)
from spacecraft_ai.preprocessing.windowing import (
    SlidingWindowSequence,
    WindowConfig,
    materialize_windows,
)


def test_impute_missing_values_causal_and_float32() -> None:
    arr = np.array([[np.nan, 0.0], [2.0, 1.0], [np.inf, 0.0], [4.0, 1.0]], dtype=np.float64)
    cleaned = impute_missing_values(arr)
    assert cleaned.dtype == np.float32
    assert np.isfinite(cleaned).all()
    assert cleaned[0, 0] == pytest.approx(2.0)  # backward-filled leading NaN
    assert cleaned[2, 0] == pytest.approx(2.0)  # forward-filled middle Inf


def test_scaler_fits_on_train_only_and_is_reproducible(tmp_path: Path) -> None:
    train_arr = np.array([[1.0, 0.0], [2.0, 1.0], [3.0, 0.0], [4.0, 1.0]], dtype=np.float32)
    # Extreme anomaly in test must NEVER affect train-fitted center/scale
    test_arr = np.array([[2.0, 0.0], [10000.0, 1.0]], dtype=np.float32)

    cfg = PreprocessingConfig(scaler_method="robust", scale_command_features=False)
    prep_a = ChannelPreprocessor("P-1", cfg).fit(train_arr)
    out_test_a = prep_a.transform(test_arr)

    # Fitting again with identical train_arr (ignoring test_arr) gives identical result
    prep_b = ChannelPreprocessor("P-1", cfg).fit(train_arr)
    assert np.allclose(prep_a.center_, prep_b.center_)
    assert np.allclose(prep_a.scale_, prep_b.scale_)
    assert out_test_a.dtype == np.float32
    # Command column (col 1) must remain untouched {0.0, 1.0}
    assert np.array_equal(out_test_a[:, 1], np.array([0.0, 1.0], dtype=np.float32))

    # Save & reload JSON round-trip
    saved = prep_a.save(tmp_path / "P-1_scaler.json")
    loaded = ChannelPreprocessor.load(saved)
    assert np.allclose(loaded.transform(test_arr), out_test_a)


def test_constant_channel_scaling_no_div_zero() -> None:
    const_train = np.column_stack([np.full(20, -1.0), np.zeros((20, 2))]).astype(np.float32)
    test_spike = np.column_stack([np.array([-1.0, 50.0]), np.zeros((2, 2))]).astype(np.float32)
    prep = ChannelPreprocessor(
        "M-6", PreprocessingConfig(scaler_method="standard")
    ).fit(const_train)
    transformed = prep.transform(test_spike)
    assert np.isfinite(transformed).all()
    assert transformed[0, 0] == pytest.approx(0.0)
    assert transformed[1, 0] == pytest.approx(51.0)


def test_chronological_train_val_split_preserves_order() -> None:
    arr = np.arange(20, dtype=np.float32).reshape(10, 2)
    tr, val = split_train_validation(arr, val_fraction=0.2)
    assert len(tr) == 8
    assert len(val) == 2
    assert tr[-1, 0] < val[0, 0]


def test_sliding_window_alignment_stride_and_boundaries() -> None:
    # 10 timesteps, value = 0..9
    arr = np.column_stack([np.arange(10, dtype=np.float32), np.ones(10, dtype=np.float32)])
    cfg = WindowConfig(window_size=4, stride=2, horizon=1, target_col=0)
    x_all, y_all, t_idx = materialize_windows(arr, config=cfg)

    # Valid starts: 0 (target=4), 2 (target=6), 4 (target=8) -> 3 windows
    assert x_all.shape == (3, 4, 2)
    assert x_all.dtype == np.float32
    assert y_all.dtype == np.float32
    assert np.array_equal(y_all, np.array([4.0, 6.0, 8.0], dtype=np.float32))
    assert np.array_equal(t_idx, np.array([4, 6, 8], dtype=np.int64))
    assert np.array_equal(x_all[0, :, 0], np.array([0.0, 1.0, 2.0, 3.0], dtype=np.float32))

    # Empty / short sequence returns 0 windows cleanly
    short = SlidingWindowSequence(arr[:3], chan_id="P-1", split_name="train", config=cfg)
    assert len(short) == 0


def test_causal_features_no_future_leakage() -> None:
    arr_base = np.column_stack([np.arange(30, dtype=np.float32), np.zeros((30, 2))])
    arr_future_spike = arr_base.copy()
    arr_future_spike[25:, 0] = 9999.0  # mutate future only

    cfg = FeatureConfig(windows=(5, 10), lags=(1, 3), drop_warmup=True)
    fm_base = extract_causal_features(arr_base, chan_id="P-1", split_name="train", config=cfg)
    fm_spike = extract_causal_features(
        arr_future_spike, chan_id="P-1", split_name="train", config=cfg
    )

    assert fm_base.features.dtype == np.float32
    assert fm_base.warmup_steps == 9
    assert fm_base.timestamps[0] == 9
    # Rows before t=25 must be bit-for-bit identical despite future spike at t>=25
    mask_before = fm_base.timestamps < 25
    assert np.array_equal(fm_base.features[mask_before], fm_spike.features[mask_before])
