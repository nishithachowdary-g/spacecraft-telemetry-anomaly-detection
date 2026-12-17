"""Integration tests verifying the downloaded NASA SMAP/MSL dataset in data/raw."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from spacecraft_ai.data.validation import validate_dataset

RAW_DIR = Path("data/raw")
LABELS_PATH = RAW_DIR / "labeled_anomalies.csv"
INVENTORY_PATH = RAW_DIR / "dataset_inventory.json"


@pytest.mark.integration
def test_downloaded_nasa_smap_msl_dataset_is_valid() -> None:
    if not LABELS_PATH.is_file():
        pytest.skip("NASA SMAP/MSL dataset not downloaded in data/raw")

    summary = validate_dataset(
        RAW_DIR, LABELS_PATH, raise_on_error=True, allow_duplicate_chan_ids=True
    )
    assert summary.is_valid is True
    assert summary.total_channels == 82
    assert summary.smap_channels == 55
    assert summary.msl_channels == 27
    assert summary.total_anomalies == 105
    assert summary.duplicate_chan_ids == ["P-2"]
    assert summary.missing_train_files == []
    assert summary.missing_test_files == []

    if INVENTORY_PATH.is_file():
        inventory = json.loads(INVENTORY_PATH.read_text(encoding="utf-8"))
        assert inventory["summary"]["is_valid"] is True
        assert inventory["summary"]["total_channels"] == 82
