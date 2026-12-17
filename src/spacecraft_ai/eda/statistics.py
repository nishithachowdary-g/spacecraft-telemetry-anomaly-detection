"""Memory-conscious EDA statistics for NASA SMAP/MSL telemetry channels."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from spacecraft_ai.data.ingestion import (
    ChannelManifest,
    build_channel_manifests,
    load_channel_array,
)


@dataclass(frozen=True)
class ChannelEDAStats:
    """Measured EDA statistics for a single telemetry channel entry."""

    chan_id: str
    spacecraft: str
    n_train: int
    n_test: int
    n_features: int
    train_min: float
    train_max: float
    train_mean: float
    train_std: float
    train_median: float
    train_iqr: float
    test_min: float
    test_max: float
    test_mean: float
    test_std: float
    test_median: float
    test_iqr: float
    non_finite_train: int
    non_finite_test: int
    is_train_constant: bool
    is_train_near_constant: bool
    test_outlier_fraction_iqr: float
    anomaly_count: int
    anomaly_classes: list[str]
    anomaly_timesteps: int
    anomaly_fraction: float
    normal_mean: float
    normal_std: float
    anomaly_mean: float | None
    anomaly_std: float | None
    command_density_train: float
    command_density_test: float


@dataclass(frozen=True)
class DatasetEDASummary:
    """Aggregated dataset-level and SMAP-vs-MSL EDA summary."""

    total_entries: int
    unique_channels: int
    smap_entries: int
    msl_entries: int
    constant_train_channels: list[str]
    near_constant_train_channels: list[str]
    total_anomalies: int
    anomaly_class_counts: dict[str, int]
    smap_summary: dict[str, Any]
    msl_summary: dict[str, Any]
    channels: list[ChannelEDAStats]


def build_anomaly_mask(n_timesteps: int, sequences: list[tuple[int, int]]) -> np.ndarray:
    """Create a boolean mask for 0-based inclusive [start, end] anomaly intervals."""
    mask = np.zeros(n_timesteps, dtype=bool)
    for start, end in sequences:
        lo = max(0, start)
        hi = min(n_timesteps - 1, end)
        if lo <= hi:
            mask[lo : hi + 1] = True
    return mask


def compute_channel_eda_stats(manifest: ChannelManifest) -> ChannelEDAStats:
    """Compute EDA statistics for one channel without retaining arrays in memory."""
    train_arr = load_channel_array(manifest.train_path)
    test_arr = load_channel_array(manifest.test_path)

    tr_val = train_arr[:, 0]
    te_val = test_arr[:, 0]

    tr_q25, tr_med, tr_q75 = np.percentile(tr_val, [25.0, 50.0, 75.0])
    te_q25, te_med, te_q75 = np.percentile(te_val, [25.0, 50.0, 75.0])
    tr_iqr = float(tr_q75 - tr_q25)
    te_iqr = float(te_q75 - te_q25)
    tr_std = float(np.std(tr_val))

    # Tukey 1.5*IQR fence using training quantiles only (fallback to 3*std if IQR==0)
    if tr_iqr > 1e-8:
        lower_fence = float(tr_q25 - 1.5 * tr_iqr)
        upper_fence = float(tr_q75 + 1.5 * tr_iqr)
        outlier_frac = float(np.mean((te_val < lower_fence) | (te_val > upper_fence)))
    elif tr_std > 1e-8:
        tr_mean = float(np.mean(tr_val))
        outlier_frac = float(np.mean(np.abs(te_val - tr_mean) > 3.0 * tr_std))
    else:
        outlier_frac = float(np.mean(np.abs(te_val - float(tr_med)) > 1e-6))

    anom_mask = build_anomaly_mask(len(te_val), manifest.anomaly_sequences)
    anom_steps = int(anom_mask.sum())
    normal_vals = te_val[~anom_mask]
    anom_vals = te_val[anom_mask]

    cmd_tr = float(np.mean(train_arr[:, 1:])) if train_arr.shape[1] > 1 else 0.0
    cmd_te = float(np.mean(test_arr[:, 1:])) if test_arr.shape[1] > 1 else 0.0

    return ChannelEDAStats(
        chan_id=manifest.chan_id,
        spacecraft=manifest.spacecraft,
        n_train=int(train_arr.shape[0]),
        n_test=int(test_arr.shape[0]),
        n_features=int(train_arr.shape[1]),
        train_min=float(np.min(tr_val)),
        train_max=float(np.max(tr_val)),
        train_mean=float(np.mean(tr_val)),
        train_std=tr_std,
        train_median=float(tr_med),
        train_iqr=tr_iqr,
        test_min=float(np.min(te_val)),
        test_max=float(np.max(te_val)),
        test_mean=float(np.mean(te_val)),
        test_std=float(np.std(te_val)),
        test_median=float(te_med),
        test_iqr=te_iqr,
        non_finite_train=int((~np.isfinite(train_arr)).sum()),
        non_finite_test=int((~np.isfinite(test_arr)).sum()),
        is_train_constant=bool(tr_std < 1e-8),
        is_train_near_constant=bool(tr_std < 1e-4),
        test_outlier_fraction_iqr=outlier_frac,
        anomaly_count=len(manifest.anomaly_sequences),
        anomaly_classes=list(manifest.anomaly_classes),
        anomaly_timesteps=anom_steps,
        anomaly_fraction=float(anom_steps / len(te_val)) if len(te_val) > 0 else 0.0,
        normal_mean=float(np.mean(normal_vals)) if len(normal_vals) > 0 else 0.0,
        normal_std=float(np.std(normal_vals)) if len(normal_vals) > 0 else 0.0,
        anomaly_mean=float(np.mean(anom_vals)) if len(anom_vals) > 0 else None,
        anomaly_std=float(np.std(anom_vals)) if len(anom_vals) > 0 else None,
        command_density_train=cmd_tr,
        command_density_test=cmd_te,
    )


def _summarize_spacecraft(entries: list[ChannelEDAStats]) -> dict[str, Any]:
    if not entries:
        return {"entries": 0}
    cls_counts: Counter[str] = Counter()
    for ch in entries:
        cls_counts.update(ch.anomaly_classes)
    return {
        "entries": len(entries),
        "unique_channels": len({ch.chan_id for ch in entries}),
        "total_train_timesteps": sum(ch.n_train for ch in entries),
        "total_test_timesteps": sum(ch.n_test for ch in entries),
        "mean_train_length": float(np.mean([ch.n_train for ch in entries])),
        "mean_test_length": float(np.mean([ch.n_test for ch in entries])),
        "total_anomalies": sum(ch.anomaly_count for ch in entries),
        "anomaly_class_counts": dict(cls_counts),
        "mean_anomaly_fraction": float(np.mean([ch.anomaly_fraction for ch in entries])),
        "constant_train_channels": [ch.chan_id for ch in entries if ch.is_train_constant],
        "near_constant_train_channels": [
            ch.chan_id for ch in entries if ch.is_train_near_constant
        ],
    }


def compute_dataset_eda_summary(data_dir: Path, labels_path: Path) -> DatasetEDASummary:
    """Run memory-safe EDA across all channels in labeled_anomalies.csv."""
    manifests = build_channel_manifests(data_dir, labels_path)
    channel_stats = [compute_channel_eda_stats(m) for m in manifests]

    smap_entries = [ch for ch in channel_stats if ch.spacecraft == "SMAP"]
    msl_entries = [ch for ch in channel_stats if ch.spacecraft == "MSL"]

    cls_counts: Counter[str] = Counter()
    for ch in channel_stats:
        cls_counts.update(ch.anomaly_classes)

    return DatasetEDASummary(
        total_entries=len(channel_stats),
        unique_channels=len({ch.chan_id for ch in channel_stats}),
        smap_entries=len(smap_entries),
        msl_entries=len(msl_entries),
        constant_train_channels=[ch.chan_id for ch in channel_stats if ch.is_train_constant],
        near_constant_train_channels=[
            ch.chan_id for ch in channel_stats if ch.is_train_near_constant
        ],
        total_anomalies=sum(ch.anomaly_count for ch in channel_stats),
        anomaly_class_counts=dict(cls_counts),
        smap_summary=_summarize_spacecraft(smap_entries),
        msl_summary=_summarize_spacecraft(msl_entries),
        channels=channel_stats,
    )


def write_eda_summary(summary: DatasetEDASummary, output_path: Path) -> Path:
    """Persist DatasetEDASummary to formatted JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = asdict(summary)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_path
