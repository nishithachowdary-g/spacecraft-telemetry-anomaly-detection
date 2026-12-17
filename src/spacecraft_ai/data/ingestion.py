"""Dataset ingestion utilities for NASA SMAP/MSL telemetry and anomaly labels."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ChannelManifest:
    """Metadata and file locations for a single telemetry channel."""

    chan_id: str
    spacecraft: str
    anomaly_sequences: list[tuple[int, int]]
    anomaly_classes: list[str]
    num_values: int
    train_path: Path
    test_path: Path


def resolve_split_dirs(data_dir: Path) -> tuple[Path, Path]:
    """Locate train/ and test/ directories under data_dir (handles nested data/ folders)."""
    candidates = [
        (data_dir / "train", data_dir / "test"),
        (data_dir / "data" / "train", data_dir / "data" / "test"),
        (data_dir / "data" / "data" / "train", data_dir / "data" / "data" / "test"),
    ]
    for train_dir, test_dir in candidates:
        if train_dir.is_dir() and test_dir.is_dir():
            return train_dir, test_dir
    return candidates[0]


def parse_anomaly_sequences(raw_value: str | list[list[int]]) -> list[tuple[int, int]]:
    """Safely parse the anomaly_sequences column into a list of (start, end) tuples."""
    parsed = ast.literal_eval(raw_value) if isinstance(raw_value, str) else raw_value
    if not isinstance(parsed, list):
        raise ValueError(f"Expected list for anomaly_sequences, got {type(parsed).__name__}")

    sequences: list[tuple[int, int]] = []
    for item in parsed:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            raise ValueError(f"Invalid anomaly interval: {item!r}")
        start, end = int(item[0]), int(item[1])
        sequences.append((start, end))
    return sequences


def parse_anomaly_classes(raw_value: str | list[str]) -> list[str]:
    """Safely parse the class column (quoted or unquoted bracketed list) into strings."""
    if isinstance(raw_value, list):
        return [str(item).strip() for item in raw_value]

    text = str(raw_value).strip()
    if not (text.startswith("[") and text.endswith("]")):
        raise ValueError(f"Expected bracketed list for class, got {raw_value!r}")

    inner = text[1:-1].strip()
    if not inner:
        return []
    return [part.strip().strip("'\"") for part in inner.split(",") if part.strip()]


def load_labels_dataframe(labels_path: Path) -> pd.DataFrame:
    """Load labeled_anomalies.csv without mutating raw values."""
    if not labels_path.is_file():
        raise FileNotFoundError(f"Labels file not found: {labels_path}")
    return pd.read_csv(labels_path)


DEFAULT_FLOAT_DTYPE = np.dtype(np.float32)


def load_channel_array(npy_path: Path, *, dtype: np.dtype = DEFAULT_FLOAT_DTYPE) -> np.ndarray:
    """Load a single .npy telemetry array in a memory-conscious manner."""
    if not npy_path.is_file():
        raise FileNotFoundError(f"Telemetry array not found: {npy_path}")

    arr = np.load(npy_path, allow_pickle=False)
    if arr.dtype != dtype:
        arr = arr.astype(dtype, copy=False)
    return arr


def build_channel_manifests(data_dir: Path, labels_path: Path) -> list[ChannelManifest]:
    """Build per-channel manifests pairing CSV metadata with train/test .npy paths."""
    df = load_labels_dataframe(labels_path)
    train_dir, test_dir = resolve_split_dirs(data_dir)
    manifests: list[ChannelManifest] = []

    for row in df.to_dict(orient="records"):
        chan_id = str(row["chan_id"])
        spacecraft = str(row["spacecraft"])
        sequences = parse_anomaly_sequences(row["anomaly_sequences"])
        classes = parse_anomaly_classes(row["class"])
        num_values = int(row["num_values"])
        manifests.append(
            ChannelManifest(
                chan_id=chan_id,
                spacecraft=spacecraft,
                anomaly_sequences=sequences,
                anomaly_classes=classes,
                num_values=num_values,
                train_path=train_dir / f"{chan_id}.npy",
                test_path=test_dir / f"{chan_id}.npy",
            )
        )
    return manifests
