"""Unit tests for modular EDA statistics and plot generation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from spacecraft_ai.data.ingestion import build_channel_manifests
from spacecraft_ai.eda.plots import generate_eda_plots
from spacecraft_ai.eda.statistics import (
    build_anomaly_mask,
    compute_dataset_eda_summary,
    write_eda_summary,
)


def test_build_anomaly_mask_inclusive_endpoints() -> None:
    mask = build_anomaly_mask(10, [(2, 4), (9, 9)])
    expected = np.array([False, False, True, True, True, False, False, False, False, True])
    assert np.array_equal(mask, expected)


def test_eda_statistics_and_plots_on_synthetic_data(tmp_path: Path) -> None:
    tr_dir = tmp_path / "train"
    te_dir = tmp_path / "test"
    tr_dir.mkdir()
    te_dir.mkdir()

    # Normal oscillating channel P-1 + constant channel M-6
    p1_tr = np.column_stack([np.sin(np.linspace(0, 10, 40)), np.zeros((40, 2))]).astype(np.float32)
    p1_te = np.column_stack([np.sin(np.linspace(0, 12, 50)), np.zeros((50, 2))]).astype(np.float32)
    p1_te[20:26, 0] = 5.0

    m6_tr = np.full((30, 3), -1.0, dtype=np.float32)
    m6_tr[:, 1:] = 0.0
    m6_te = np.full((35, 3), -1.0, dtype=np.float32)
    m6_te[:, 1:] = 0.0
    m6_te[10:13, 0] = 50.0

    np.save(tr_dir / "P-1.npy", p1_tr)
    np.save(te_dir / "P-1.npy", p1_te)
    np.save(tr_dir / "M-6.npy", m6_tr)
    np.save(te_dir / "M-6.npy", m6_te)

    labels_path = tmp_path / "labeled_anomalies.csv"
    pd.DataFrame(
        [
            {
                "chan_id": "P-1",
                "spacecraft": "SMAP",
                "anomaly_sequences": "[[20, 25]]",
                "class": "[contextual]",
                "num_values": 50,
            },
            {
                "chan_id": "M-6",
                "spacecraft": "MSL",
                "anomaly_sequences": "[[10, 12]]",
                "class": "[point]",
                "num_values": 35,
            },
        ]
    ).to_csv(labels_path, index=False)

    summary = compute_dataset_eda_summary(tmp_path, labels_path)
    assert summary.total_entries == 2
    assert summary.smap_entries == 1
    assert summary.msl_entries == 1
    assert summary.constant_train_channels == ["M-6"]
    assert summary.total_anomalies == 2

    out_dir = tmp_path / "reports"
    summary_json = write_eda_summary(summary, out_dir / "eda_summary.json")
    assert summary_json.is_file()

    manifests = build_channel_manifests(tmp_path, labels_path)
    plots = generate_eda_plots(summary, manifests, out_dir)
    assert len(plots) == 6
    assert all(p.is_file() and p.stat().st_size > 0 for p in plots)
