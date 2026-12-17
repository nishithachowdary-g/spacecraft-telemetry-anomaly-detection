"""Modular validation for NASA SMAP/MSL telemetry arrays and anomaly label metadata."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from spacecraft_ai.data.ingestion import (
    ChannelManifest,
    build_channel_manifests,
    load_channel_array,
    load_labels_dataframe,
    parse_anomaly_classes,
    parse_anomaly_sequences,
    resolve_split_dirs,
)

REQUIRED_LABEL_COLUMNS = frozenset(
    {"chan_id", "spacecraft", "anomaly_sequences", "class", "num_values"}
)
VALID_SPACECRAFT = frozenset({"SMAP", "MSL"})


class DataValidationError(Exception):
    """Raised when telemetry files or metadata fail integrity validation."""


@dataclass
class ChannelValidationResult:
    """Measured validation statistics for a single telemetry channel."""

    chan_id: str
    spacecraft: str
    train_shape: tuple[int, int]
    test_shape: tuple[int, int]
    train_dtype: str
    test_dtype: str
    num_anomalies: int
    anomaly_classes: list[str]
    is_valid: bool
    errors: list[str] = field(default_factory=list)


@dataclass
class ValidationSummary:
    """Aggregated validation results across the entire dataset."""

    is_valid: bool
    total_channels: int
    smap_channels: int
    msl_channels: int
    total_anomalies: int
    missing_train_files: list[str] = field(default_factory=list)
    missing_test_files: list[str] = field(default_factory=list)
    unlabeled_files: list[str] = field(default_factory=list)
    duplicate_chan_ids: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    channel_results: list[ChannelValidationResult] = field(default_factory=list)


def validate_labels_dataframe(
    df: pd.DataFrame, *, allow_duplicate_chan_ids: bool = False
) -> tuple[list[str], list[str]]:
    """Validate label metadata columns, uniqueness, spacecraft names, and interval syntax."""
    errors: list[str] = []
    duplicate_ids: list[str] = []
    missing_cols = REQUIRED_LABEL_COLUMNS - set(df.columns)
    if missing_cols:
        errors.append(f"Missing required columns in labels CSV: {sorted(missing_cols)}")
        return errors, duplicate_ids, duplicate_ids

    if df.empty:
        errors.append("Labels CSV is empty.")
        return errors, duplicate_ids, duplicate_ids

    if df["chan_id"].isna().any():
        errors.append("Labels CSV contains null chan_id values.")

    duplicates = df["chan_id"][df["chan_id"].duplicated()].astype(str).tolist()
    if duplicates:
        duplicate_ids.extend(duplicates)
        if not allow_duplicate_chan_ids:
            errors.append(f"Duplicate chan_id entries found: {duplicates}")

    invalid_sc = set(df["spacecraft"].dropna().astype(str)) - VALID_SPACECRAFT
    if invalid_sc:
        errors.append(f"Unexpected spacecraft identifiers: {sorted(invalid_sc)}")

    for idx, row in df.iterrows():
        chan_id = str(row["chan_id"])
        try:
            sequences = parse_anomaly_sequences(row["anomaly_sequences"])
            classes = parse_anomaly_classes(row["class"])
        except Exception as exc:
            errors.append(f"[{chan_id}] Row {idx}: failed parsing labels ({exc})")
            continue

        if len(sequences) != len(classes):
            errors.append(
                f"[{chan_id}] Mismatch between anomaly_sequences ({len(sequences)}) "
                f"and class ({len(classes)})"
            )

        num_values = int(row["num_values"])
        if num_values <= 0:
            errors.append(f"[{chan_id}] num_values must be positive, got {num_values}")

        for start, end in sequences:
            if start < 0 or end < start or end >= num_values:
                errors.append(
                    f"[{chan_id}] Anomaly interval [{start}, {end}] out of bounds "
                    f"for num_values={num_values}"
                )

    return errors, duplicate_ids


def _validate_single_array(
    npy_path: Path, split_name: str, chan_id: str
) -> tuple[np.ndarray | None, str, list[str]]:
    """Load and validate a single .npy array without retaining extra copies."""
    errors: list[str] = []
    if not npy_path.is_file():
        return None, "missing", [f"[{chan_id}] Missing {split_name} file: {npy_path}"]

    try:
        raw_arr = np.load(npy_path, allow_pickle=False)
    except Exception as exc:
        return None, "unreadable", [f"[{chan_id}] Unreadable {split_name} .npy ({exc})"]

    orig_dtype = str(raw_arr.dtype)
    if not np.issubdtype(raw_arr.dtype, np.number):
        errors.append(f"[{chan_id}] Non-numeric {split_name} dtype: {orig_dtype}")
        return None, orig_dtype, errors

    if raw_arr.ndim != 2:
        errors.append(
            f"[{chan_id}] Expected 2D {split_name} array, got {raw_arr.ndim}D {raw_arr.shape}"
        )
        return None, orig_dtype, errors

    if raw_arr.shape[0] == 0 or raw_arr.shape[1] == 0:
        errors.append(f"[{chan_id}] Empty {split_name} array shape: {raw_arr.shape}")
        return None, orig_dtype, errors

    arr = load_channel_array(npy_path)
    if not np.isfinite(arr).all():
        nan_count = int(np.isnan(arr).sum())
        inf_count = int(np.isinf(arr).sum())
        errors.append(
            f"[{chan_id}] Non-finite values in {split_name} (NaN={nan_count}, Inf={inf_count})"
        )

    return arr, orig_dtype, errors


def validate_channel_pair(manifest: ChannelManifest) -> ChannelValidationResult:
    """Validate train and test arrays for one channel against its metadata manifest."""
    errors: list[str] = []
    train_arr, train_dtype, train_errs = _validate_single_array(
        manifest.train_path, "train", manifest.chan_id
    )
    test_arr, test_dtype, test_errs = _validate_single_array(
        manifest.test_path, "test", manifest.chan_id
    )
    errors.extend(train_errs)
    errors.extend(test_errs)

    train_shape = (
        (int(train_arr.shape[0]), int(train_arr.shape[1])) if train_arr is not None else (0, 0)
    )
    test_shape = (
        (int(test_arr.shape[0]), int(test_arr.shape[1])) if test_arr is not None else (0, 0)
    )

    if train_arr is not None and test_arr is not None:
        if train_arr.shape[1] != test_arr.shape[1]:
            errors.append(
                f"[{manifest.chan_id}] Feature dimension mismatch: "
                f"train={train_arr.shape[1]} vs test={test_arr.shape[1]}"
            )
        if test_arr.shape[0] != manifest.num_values:
            errors.append(
                f"[{manifest.chan_id}] Test length {test_arr.shape[0]} != "
                f"metadata num_values {manifest.num_values}"
            )
        for start, end in manifest.anomaly_sequences:
            if start < 0 or end < start or end >= test_arr.shape[0]:
                errors.append(
                    f"[{manifest.chan_id}] Anomaly interval [{start}, {end}] out of bounds "
                    f"for test length {test_arr.shape[0]}"
                )

    return ChannelValidationResult(
        chan_id=manifest.chan_id,
        spacecraft=manifest.spacecraft,
        train_shape=train_shape,
        test_shape=test_shape,
        train_dtype=train_dtype,
        test_dtype=test_dtype,
        num_anomalies=len(manifest.anomaly_sequences),
        anomaly_classes=manifest.anomaly_classes,
        is_valid=len(errors) == 0,
        errors=errors,
    )


def validate_dataset(
    data_dir: Path,
    labels_path: Path,
    *,
    raise_on_error: bool = False,
    allow_duplicate_chan_ids: bool = False,
) -> ValidationSummary:
    """Validate the entire NASA SMAP/MSL dataset one channel at a time."""
    df = load_labels_dataframe(labels_path)
    label_errors, duplicate_chan_ids = validate_labels_dataframe(
        df, allow_duplicate_chan_ids=allow_duplicate_chan_ids
    )

    train_dir, test_dir = resolve_split_dirs(data_dir)
    manifests = build_channel_manifests(data_dir, labels_path) if not label_errors else []

    expected_ids = {m.chan_id for m in manifests}
    unlabeled_files: list[str] = []
    if train_dir.is_dir():
        for p in sorted(train_dir.glob("*.npy")):
            if p.stem not in expected_ids:
                unlabeled_files.append(f"train/{p.name}")
    if test_dir.is_dir():
        for p in sorted(test_dir.glob("*.npy")):
            if p.stem not in expected_ids:
                unlabeled_files.append(f"test/{p.name}")

    all_errors = list(label_errors)
    missing_train: list[str] = []
    missing_test: list[str] = []
    channel_results: list[ChannelValidationResult] = []

    for manifest in manifests:
        if not manifest.train_path.is_file():
            missing_train.append(manifest.chan_id)
        if not manifest.test_path.is_file():
            missing_test.append(manifest.chan_id)
        result = validate_channel_pair(manifest)
        channel_results.append(result)
        all_errors.extend(result.errors)

    smap_count = sum(1 for m in manifests if m.spacecraft == "SMAP")
    msl_count = sum(1 for m in manifests if m.spacecraft == "MSL")
    total_anomalies = sum(len(m.anomaly_sequences) for m in manifests)

    summary = ValidationSummary(
        is_valid=len(all_errors) == 0,
        total_channels=len(manifests),
        smap_channels=smap_count,
        msl_channels=msl_count,
        total_anomalies=total_anomalies,
        missing_train_files=missing_train,
        missing_test_files=missing_test,
        unlabeled_files=unlabeled_files,
        duplicate_chan_ids=duplicate_chan_ids,
        errors=all_errors,
        channel_results=channel_results,
    )

    if raise_on_error and not summary.is_valid:
        preview = "\n".join(summary.errors[:10])
        raise DataValidationError(
            f"Dataset validation failed ({len(summary.errors)} errors):\n{preview}"
        )

    return summary
