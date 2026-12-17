"""Channel metadata endpoints."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Query

from spacecraft_ai.api.dependencies import AppContainer, get_container
from spacecraft_ai.api.schemas import (
    ChannelListResponse,
    ChannelSummary,
    ChannelTelemetryResponse,
)
from spacecraft_ai.data.ingestion import (
    load_labels_dataframe,
    parse_anomaly_sequences,
    resolve_split_dirs,
)

router = APIRouter(prefix="/channels", tags=["channels"])


@router.get("", response_model=ChannelListResponse)
def list_channels(
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    spacecraft: str | None = Query(default=None),
    container: AppContainer = Depends(get_container),
) -> ChannelListResponse:
    items = container.repository.list_channels(
        limit=limit, offset=offset, spacecraft=spacecraft
    )
    return ChannelListResponse(
        total=len(items),
        limit=limit,
        offset=offset,
        channels=[ChannelSummary(**item) for item in items],
    )


@router.get("/{channel_id}", response_model=ChannelSummary)
def get_channel(
    channel_id: str,
    container: AppContainer = Depends(get_container),
) -> ChannelSummary:
    item = container.repository.get_channel(channel_id)
    if item is None:
        raise HTTPException(status_code=404, detail=f"Channel not found: {channel_id!r}")
    return ChannelSummary(**item)


@router.get("/{channel_id}/telemetry", response_model=ChannelTelemetryResponse)
def get_channel_telemetry(
    channel_id: str,
    split: Literal["train", "test"] = Query(default="test"),
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=500, ge=1, le=2000),
    features: str | None = Query(
        default="0", description="Comma-separated feature indices, e.g. '0,1,2'"
    ),
    container: AppContainer = Depends(get_container),
) -> ChannelTelemetryResponse:
    """Return a bounded slice of real telemetry using memory-mapped .npy reads."""
    item = container.repository.get_channel(channel_id)
    if item is None:
        raise HTTPException(status_code=404, detail=f"Channel not found: {channel_id!r}")

    raw_dir = Path(os.getenv("SPACECRAFT_RAW_DATA_DIR", "data/raw"))
    train_dir, test_dir = resolve_split_dirs(raw_dir)
    npy_path = (train_dir if split == "train" else test_dir) / f"{channel_id}.npy"
    if not npy_path.is_file():
        raise HTTPException(
            status_code=404,
            detail=f"Telemetry file not found for channel {channel_id!r} ({split}).",
        )

    arr = np.load(npy_path, mmap_mode="r", allow_pickle=False)
    total_steps, n_features = int(arr.shape[0]), int(arr.shape[1])

    try:
        feat_indices = (
            [int(tok.strip()) for tok in features.split(",") if tok.strip()]
            if features
            else [0]
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=f"Invalid features parameter: {exc}") from exc

    if not feat_indices or len(feat_indices) > 10:
        raise HTTPException(
            status_code=422, detail="Select between 1 and 10 feature indices per request."
        )
    if any(idx < 0 or idx >= n_features for idx in feat_indices):
        raise HTTPException(
            status_code=422,
            detail=f"Feature index out of bounds [0, {n_features - 1}]: {feat_indices}",
        )

    end = min(offset + limit, total_steps)
    sliced = np.asarray(arr[offset:end], dtype=np.float32)
    timestamps = list(range(offset, end))
    series = {f"f{idx}": sliced[:, idx].tolist() for idx in feat_indices}

    anomaly_seqs: list[list[int]] = []
    if split == "test":
        labels_path = raw_dir / "labeled_anomalies.csv"
        if labels_path.is_file():
            df = load_labels_dataframe(labels_path)
            matched = df[df["chan_id"] == channel_id]
            for raw_seq in matched["anomaly_sequences"].tolist():
                for s, e in parse_anomaly_sequences(raw_seq):
                    anomaly_seqs.append([s, e])

    return ChannelTelemetryResponse(
        chan_id=channel_id,
        spacecraft=str(item["spacecraft"]),
        split=split,
        offset=offset,
        limit=limit,
        total_timesteps=total_steps,
        feature_count=n_features,
        selected_features=feat_indices,
        timestamps=timestamps,
        series=series,
        anomaly_sequences=anomaly_seqs,
    )
