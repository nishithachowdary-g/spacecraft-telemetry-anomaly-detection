"""Interval utilities for 0-based inclusive anomaly segments and duplicate P-2 merging."""

from __future__ import annotations

import numpy as np

from spacecraft_ai.data.ingestion import ChannelManifest


def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge overlapping or adjacent 0-based inclusive [start, end] intervals into their union.

    Example:
        [(5300, 6420), (5350, 6575)] -> [(5300, 6575)]
        [(10, 12), (13, 15)] -> [(10, 15)]
    """
    if not intervals:
        return []

    sorted_iv = sorted((int(s), int(e)) for s, e in intervals)
    merged: list[tuple[int, int]] = [sorted_iv[0]]
    for start, end in sorted_iv[1:]:
        cur_start, cur_end = merged[-1]
        if start <= cur_end + 1:
            merged[-1] = (cur_start, max(cur_end, end))
        else:
            merged.append((start, end))
    return merged


def deduplicate_manifests(manifests: list[ChannelManifest]) -> list[ChannelManifest]:
    """Merge duplicate channel entries (e.g., P-2) by taking the union of their intervals.

    Preserves the first-seen metadata while avoiding double-counting overlapping ground-truth
    anomaly regions during evaluation.
    """
    grouped: dict[str, list[ChannelManifest]] = {}
    order: list[str] = []
    for m in manifests:
        if m.chan_id not in grouped:
            grouped[m.chan_id] = []
            order.append(m.chan_id)
        grouped[m.chan_id].append(m)

    deduped: list[ChannelManifest] = []
    for cid in order:
        items = grouped[cid]
        if len(items) == 1:
            deduped.append(items[0])
            continue

        all_seqs = [seq for item in items for seq in item.anomaly_sequences]
        all_classes = [cls for item in items for cls in item.anomaly_classes]
        merged_seqs = merge_intervals(all_seqs)
        first = items[0]
        deduped.append(
            ChannelManifest(
                chan_id=first.chan_id,
                spacecraft=first.spacecraft,
                anomaly_sequences=merged_seqs,
                anomaly_classes=all_classes,
                num_values=first.num_values,
                train_path=first.train_path,
                test_path=first.test_path,
            )
        )
    return deduped


def intervals_to_mask(n_timesteps: int, intervals: list[tuple[int, int]]) -> np.ndarray:
    """Convert 0-based inclusive [start, end] intervals into a boolean mask."""
    mask = np.zeros(n_timesteps, dtype=bool)
    for start, end in intervals:
        lo = max(0, int(start))
        hi = min(n_timesteps - 1, int(end))
        if lo <= hi:
            mask[lo : hi + 1] = True
    return mask


def predictions_to_intervals(
    y_pred: np.ndarray, *, valid_mask: np.ndarray | None = None
) -> list[tuple[int, int]]:
    """Convert a binary prediction vector into contiguous 0-based inclusive [start, end] intervals.

    Timesteps where valid_mask is False (e.g., warm-up) are treated as non-predicted breaks.
    """
    pred_bool = np.asarray(y_pred, dtype=bool)
    if valid_mask is not None:
        pred_bool = pred_bool & np.asarray(valid_mask, dtype=bool)

    intervals: list[tuple[int, int]] = []
    in_seg = False
    seg_start = 0

    for idx, flag in enumerate(pred_bool):
        if flag and not in_seg:
            in_seg = True
            seg_start = idx
        elif not flag and in_seg:
            in_seg = False
            intervals.append((seg_start, idx - 1))

    if in_seg:
        intervals.append((seg_start, len(pred_bool) - 1))

    return intervals
