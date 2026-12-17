"""Unit tests for telemetry array validation, metadata validation, and inventory."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from spacecraft_ai.data.inventory import build_dataset_inventory, write_inventory_report
from spacecraft_ai.data.validation import DataValidationError, validate_dataset


def _write_synthetic_dataset(
    root: Path,
    *,
    train_arr: np.ndarray | None = None,
    test_arr: np.ndarray | None = None,
    labels_rows: list[dict] | None = None,
    skip_test_file: bool = False,
) -> tuple[Path, Path]:
    train_dir = root / "train"
    test_dir = root / "test"
    train_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)

    if train_arr is None:
        train_arr = np.ones((20, 5), dtype=np.float32)
    if test_arr is None:
        test_arr = np.ones((30, 5), dtype=np.float32)

    np.save(train_dir / "P-1.npy", train_arr)
    if not skip_test_file:
        np.save(test_dir / "P-1.npy", test_arr)

    if labels_rows is None:
        labels_rows = [
            {
                "chan_id": "P-1",
                "spacecraft": "SMAP",
                "anomaly_sequences": "[[5, 10]]",
                "class": "['point']",
                "num_values": len(test_arr) if test_arr.ndim >= 1 else 30,
            }
        ]

    labels_path = root / "labeled_anomalies.csv"
    pd.DataFrame(labels_rows).to_csv(labels_path, index=False)
    return root, labels_path


def test_valid_synthetic_dataset_and_inventory(tmp_path: Path) -> None:
    data_dir, labels_path = _write_synthetic_dataset(tmp_path)
    summary = validate_dataset(data_dir, labels_path, raise_on_error=True)

    assert summary.is_valid is True
    assert summary.total_channels == 1
    assert summary.smap_channels == 1
    assert summary.msl_channels == 0
    assert summary.total_anomalies == 1

    inventory = build_dataset_inventory(data_dir, labels_path, validation_summary=summary)
    assert inventory["summary"]["is_valid"] is True
    assert inventory["summary"]["feature_dimensions"]["SMAP"] == [5]

    out_json = tmp_path / "inventory.json"
    write_inventory_report(inventory, out_json)
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["channels"][0]["chan_id"] == "P-1"


def test_missing_test_channel_fails(tmp_path: Path) -> None:
    data_dir, labels_path = _write_synthetic_dataset(tmp_path, skip_test_file=True)
    summary = validate_dataset(data_dir, labels_path)
    assert summary.is_valid is False
    assert "P-1" in summary.missing_test_files


def test_unreadable_npy_fails(tmp_path: Path) -> None:
    data_dir, labels_path = _write_synthetic_dataset(tmp_path)
    (data_dir / "test" / "P-1.npy").write_bytes(b"corrupted-npy-bytes")
    summary = validate_dataset(data_dir, labels_path)
    assert summary.is_valid is False
    assert any("Unreadable test .npy" in err for err in summary.errors)


def test_incorrect_array_shape_1d_fails(tmp_path: Path) -> None:
    data_dir, labels_path = _write_synthetic_dataset(
        tmp_path, train_arr=np.ones((20,), dtype=np.float32)
    )
    summary = validate_dataset(data_dir, labels_path)
    assert summary.is_valid is False
    assert any("Expected 2D train array" in err for err in summary.errors)


def test_mismatched_feature_dimensions_fails(tmp_path: Path) -> None:
    data_dir, labels_path = _write_synthetic_dataset(
        tmp_path,
        train_arr=np.ones((20, 5), dtype=np.float32),
        test_arr=np.ones((30, 6), dtype=np.float32),
    )
    summary = validate_dataset(data_dir, labels_path)
    assert summary.is_valid is False
    assert any("Feature dimension mismatch" in err for err in summary.errors)


def test_non_finite_values_fail(tmp_path: Path) -> None:
    bad_test = np.ones((30, 5), dtype=np.float32)
    bad_test[4, 0] = np.nan
    bad_test[8, 1] = np.inf
    data_dir, labels_path = _write_synthetic_dataset(tmp_path, test_arr=bad_test)

    with pytest.raises(DataValidationError):
        validate_dataset(data_dir, labels_path, raise_on_error=True)


def test_invalid_anomaly_interval_fails(tmp_path: Path) -> None:
    data_dir, labels_path = _write_synthetic_dataset(
        tmp_path,
        labels_rows=[
            {
                "chan_id": "P-1",
                "spacecraft": "SMAP",
                "anomaly_sequences": "[[25, 40]]",
                "class": "['point']",
                "num_values": 30,
            }
        ],
    )
    summary = validate_dataset(data_dir, labels_path)
    assert summary.is_valid is False
    assert any("out of bounds" in err for err in summary.errors)


def test_duplicate_channel_labels_fail(tmp_path: Path) -> None:
    row = {
        "chan_id": "P-1",
        "spacecraft": "SMAP",
        "anomaly_sequences": "[[5, 10]]",
        "class": "['point']",
        "num_values": 30,
    }
    data_dir, labels_path = _write_synthetic_dataset(tmp_path, labels_rows=[row, row])
    summary = validate_dataset(data_dir, labels_path)
    assert summary.is_valid is False
    assert any("Duplicate chan_id" in err for err in summary.errors)
