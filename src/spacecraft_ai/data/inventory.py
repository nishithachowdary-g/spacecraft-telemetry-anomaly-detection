"""Machine-readable dataset inventory and report generation."""

from __future__ import annotations

import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from spacecraft_ai.data.validation import ValidationSummary, validate_dataset


def build_dataset_inventory(
    data_dir: Path,
    labels_path: Path,
    *,
    acquisition_meta: dict[str, Any] | None = None,
    validation_summary: ValidationSummary | None = None,
) -> dict[str, Any]:
    """Build a JSON-serializable inventory of channels, shapes, types, and validation status."""
    summary = validation_summary or validate_dataset(data_dir, labels_path, raise_on_error=False)

    class_counts: Counter[str] = Counter()
    feature_dims_by_spacecraft: dict[str, set[int]] = {"SMAP": set(), "MSL": set()}
    dtypes_seen: set[str] = set()
    total_train_timesteps = 0
    total_test_timesteps = 0

    channels_payload: list[dict[str, Any]] = []
    for ch in summary.channel_results:
        for cls_name in ch.anomaly_classes:
            class_counts[cls_name] += 1
        if ch.spacecraft in feature_dims_by_spacecraft and ch.test_shape[1] > 0:
            feature_dims_by_spacecraft[ch.spacecraft].add(ch.test_shape[1])
        dtypes_seen.update([ch.train_dtype, ch.test_dtype])
        total_train_timesteps += ch.train_shape[0]
        total_test_timesteps += ch.test_shape[0]

        channels_payload.append(
            {
                "chan_id": ch.chan_id,
                "spacecraft": ch.spacecraft,
                "train_shape": list(ch.train_shape),
                "test_shape": list(ch.test_shape),
                "train_dtype": ch.train_dtype,
                "test_dtype": ch.test_dtype,
                "num_anomalies": ch.num_anomalies,
                "anomaly_classes": ch.anomaly_classes,
                "is_valid": ch.is_valid,
                "errors": ch.errors,
            }
        )

    return {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "acquisition": acquisition_meta or {},
        "summary": {
            "is_valid": summary.is_valid,
            "total_channels": summary.total_channels,
            "unique_channels": len({ch.chan_id for ch in summary.channel_results}),
            "duplicate_chan_ids": summary.duplicate_chan_ids,
            "train_channels_present": summary.total_channels - len(summary.missing_train_files),
            "test_channels_present": summary.total_channels - len(summary.missing_test_files),
            "smap_channels": summary.smap_channels,
            "msl_channels": summary.msl_channels,
            "total_anomalies": summary.total_anomalies,
            "anomaly_class_counts": dict(class_counts),
            "total_train_timesteps": total_train_timesteps,
            "total_test_timesteps": total_test_timesteps,
            "feature_dimensions": {
                sc: sorted(dims) for sc, dims in feature_dims_by_spacecraft.items()
            },
            "dtypes_seen": sorted(dtypes_seen),
            "missing_train_files": summary.missing_train_files,
            "missing_test_files": summary.missing_test_files,
            "unlabeled_files": summary.unlabeled_files,
            "error_count": len(summary.errors),
            "errors": summary.errors,
        },
        "channels": channels_payload,
    }


def write_inventory_report(inventory: dict[str, Any], output_path: Path) -> Path:
    """Persist the dataset inventory dictionary as formatted JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(inventory, indent=2), encoding="utf-8")
    return output_path
