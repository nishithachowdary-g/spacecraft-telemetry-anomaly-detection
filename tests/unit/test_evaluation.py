"""Unit tests for pointwise, event-aware, P-2 union, and macro/micro evaluation."""

from __future__ import annotations

import numpy as np
import pytest

from spacecraft_ai.data.ingestion import ChannelManifest
from spacecraft_ai.evaluation.intervals import (
    deduplicate_manifests,
    merge_intervals,
    predictions_to_intervals,
)
from spacecraft_ai.evaluation.metrics import (
    aggregate_results,
    compute_event_metrics,
    compute_pointwise_metrics,
    evaluate_channel,
)


def test_merge_overlapping_and_adjacent_intervals() -> None:
    # P-2 overlap case
    assert merge_intervals([(5350, 6575), (5300, 6420)]) == [(5300, 6575)]
    # Adjacent 0-based inclusive intervals
    assert merge_intervals([(10, 12), (13, 15)]) == [(10, 15)]
    # Disjoint intervals
    assert merge_intervals([(1, 3), (5, 7)]) == [(1, 3), (5, 7)]


def test_deduplicate_manifests_preserves_p2_union(tmp_path) -> None:
    m1 = ChannelManifest("P-2", "SMAP", [(5350, 6575)], ["point"], 8209, tmp_path, tmp_path)
    m2 = ChannelManifest("P-2", "SMAP", [(5300, 6420)], ["point"], 8209, tmp_path, tmp_path)
    deduped = deduplicate_manifests([m1, m2])
    assert len(deduped) == 1
    assert deduped[0].anomaly_sequences == [(5300, 6575)]


def test_perfect_predictions_and_inclusive_boundary() -> None:
    y_true = np.array([0, 0, 1, 1, 1, 0, 0, 1, 1, 1], dtype=bool)
    y_pred = y_true.copy()
    pw = compute_pointwise_metrics(y_true, y_pred)
    assert pw.tp == 6
    assert pw.fp == 0
    assert pw.fn == 0
    assert pw.precision == pytest.approx(1.0)
    assert pw.recall == pytest.approx(1.0)
    assert pw.f1 == pytest.approx(1.0)

    ev = compute_event_metrics(
        [(2, 4), (7, 9)], predictions_to_intervals(y_pred), evaluated_timesteps=10
    )
    assert ev.gt_events == 2
    assert ev.detected_gt_events == 2
    assert ev.event_f1 == pytest.approx(1.0)
    assert ev.mean_detection_delay == pytest.approx(0.0)


def test_no_predicted_anomalies_and_no_ground_truth() -> None:
    y_true = np.array([0, 1, 1, 0], dtype=bool)
    y_zero = np.zeros(4, dtype=bool)
    pw_none = compute_pointwise_metrics(y_true, y_zero)
    assert pw_none.precision == 0.0
    assert pw_none.recall == 0.0
    assert pw_none.f1 == 0.0

    # No ground truth, some false positives
    y_fp = np.array([0, 1, 0, 0], dtype=bool)
    pw_no_gt = compute_pointwise_metrics(y_zero, y_fp)
    assert pw_no_gt.fp == 1
    assert pw_no_gt.precision == 0.0
    assert pw_no_gt.fpr == pytest.approx(0.25)


def test_macro_vs_micro_aggregation_differs_appropriately() -> None:
    # Channel A: 10 steps, 1 TP, 0 FP -> F1=1.0
    res_a = evaluate_channel(
        chan_id="A",
        spacecraft="SMAP",
        n_timesteps=10,
        gt_intervals=[(2, 2)],
        y_pred=np.array([0, 0, 1, 0, 0, 0, 0, 0, 0, 0], dtype=bool),
    )
    # Channel B: 100 steps, 0 TP, 9 FN -> F1=0.0
    res_b = evaluate_channel(
        chan_id="B",
        spacecraft="SMAP",
        n_timesteps=100,
        gt_intervals=[(10, 18)],
        y_pred=np.zeros(100, dtype=bool),
    )
    agg = aggregate_results([res_a, res_b])
    # Macro F1 = (1.0 + 0.0) / 2 = 0.5
    assert agg.pointwise_macro["f1"] == pytest.approx(0.5)
    # Micro: TP=1, FP=0, FN=9 -> Precision=1.0, Recall=0.1, F1=2*0.1/1.1 = 0.1818...
    assert agg.pointwise_micro["recall"] == pytest.approx(0.1)
    assert agg.pointwise_micro["f1"] == pytest.approx(2.0 * 0.1 / 1.1)
