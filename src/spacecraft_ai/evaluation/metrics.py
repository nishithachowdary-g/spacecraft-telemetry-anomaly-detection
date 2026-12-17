"""Pointwise and event/segment-aware evaluation metrics with macro/micro aggregation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from spacecraft_ai.evaluation.intervals import (
    intervals_to_mask,
    merge_intervals,
    predictions_to_intervals,
)


def _safe_div(num: float, den: float) -> float:
    return float(num / den) if den > 0 else 0.0


def _f1(precision: float, recall: float) -> float:
    return _safe_div(2.0 * precision * recall, precision + recall)


@dataclass(frozen=True)
class PointwiseMetrics:
    """Standard timestep-level classification metrics."""

    tp: int
    fp: int
    tn: int
    fn: int
    precision: float
    recall: float
    f1: float
    specificity: float
    fpr: float
    evaluated_timesteps: int


@dataclass(frozen=True)
class EventMetrics:
    """Custom segment/interval-level metrics for time-series anomaly detection.

    Matching rule:
      - A ground-truth interval G = [g_s, g_e] is detected if any predicted interval P = [p_s, p_e]
        overlaps G (p_s <= g_e and p_e >= g_s).
      - A predicted interval P is a true-alarm match if it overlaps at least one G; otherwise it is
        counted as a false-alarm event.
    """

    gt_events: int
    pred_events: int
    detected_gt_events: int
    matched_pred_events: int
    false_alarm_events: int
    event_detection_rate: float
    event_precision: float
    event_recall: float
    event_f1: float
    mean_detection_delay: float | None
    false_alarms_per_1k_steps: float
    evaluated_timesteps: int


@dataclass(frozen=True)
class ChannelEvalResult:
    """Combined pointwise and event-level evaluation for one channel."""

    chan_id: str
    spacecraft: str
    pointwise: PointwiseMetrics
    event: EventMetrics


@dataclass(frozen=True)
class AggregateMetrics:
    """Micro and macro aggregations across a set of channels."""

    num_channels: int
    pointwise_micro: dict[str, float | int]
    pointwise_macro: dict[str, float]
    event_micro: dict[str, float | int | None]
    event_macro: dict[str, float | None]


def compute_pointwise_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    valid_mask: np.ndarray | None = None,
) -> PointwiseMetrics:
    """Compute pointwise confusion matrix and metrics with explicit zero-division guards."""
    yt = np.asarray(y_true, dtype=bool)
    yp = np.asarray(y_pred, dtype=bool)
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true={yt.shape} vs y_pred={yp.shape}")

    if valid_mask is not None:
        vm = np.asarray(valid_mask, dtype=bool)
        yt = yt[vm]
        yp = yp[vm]

    tp = int(np.sum(yt & yp))
    fp = int(np.sum((~yt) & yp))
    tn = int(np.sum((~yt) & (~yp)))
    fn = int(np.sum(yt & (~yp)))

    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    specificity = _safe_div(tn, tn + fp)
    fpr = _safe_div(fp, fp + tn)

    return PointwiseMetrics(
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        precision=precision,
        recall=recall,
        f1=_f1(precision, recall),
        specificity=specificity,
        fpr=fpr,
        evaluated_timesteps=int(len(yt)),
    )


def compute_event_metrics(
    gt_intervals: list[tuple[int, int]],
    pred_intervals: list[tuple[int, int]],
    *,
    evaluated_timesteps: int,
) -> EventMetrics:
    """Compute interval-overlap event metrics between ground-truth and predicted segments."""
    gt_merged = merge_intervals(gt_intervals)
    pred_merged = merge_intervals(pred_intervals)

    detected_gt = 0
    delays: list[int] = []
    for g_s, g_e in gt_merged:
        overlapping = [p_s for p_s, p_e in pred_merged if p_s <= g_e and p_e >= g_s]
        if overlapping:
            detected_gt += 1
            first_hit = min(overlapping)
            delays.append(max(0, first_hit - g_s))

    matched_pred = 0
    for p_s, p_e in pred_merged:
        if any(p_s <= g_e and p_e >= g_s for g_s, g_e in gt_merged):
            matched_pred += 1

    gt_count = len(gt_merged)
    pred_count = len(pred_merged)
    false_alarms = pred_count - matched_pred

    event_recall = _safe_div(detected_gt, gt_count)
    event_precision = _safe_div(matched_pred, pred_count)
    mean_delay = float(np.mean(delays)) if delays else None
    fa_per_1k = _safe_div(false_alarms * 1000.0, evaluated_timesteps)

    return EventMetrics(
        gt_events=gt_count,
        pred_events=pred_count,
        detected_gt_events=detected_gt,
        matched_pred_events=matched_pred,
        false_alarm_events=false_alarms,
        event_detection_rate=event_recall,
        event_precision=event_precision,
        event_recall=event_recall,
        event_f1=_f1(event_precision, event_recall),
        mean_detection_delay=mean_delay,
        false_alarms_per_1k_steps=fa_per_1k,
        evaluated_timesteps=evaluated_timesteps,
    )


def evaluate_channel(
    *,
    chan_id: str,
    spacecraft: str,
    n_timesteps: int,
    gt_intervals: list[tuple[int, int]],
    y_pred: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> ChannelEvalResult:
    """Evaluate a single channel on both pointwise and event-level metrics."""
    merged_gt = merge_intervals(gt_intervals)
    y_true = intervals_to_mask(n_timesteps, merged_gt)
    pw = compute_pointwise_metrics(y_true, y_pred, valid_mask=valid_mask)

    pred_iv = predictions_to_intervals(y_pred, valid_mask=valid_mask)
    ev = compute_event_metrics(
        merged_gt, pred_iv, evaluated_timesteps=pw.evaluated_timesteps
    )
    return ChannelEvalResult(chan_id=chan_id, spacecraft=spacecraft, pointwise=pw, event=ev)


def aggregate_results(results: list[ChannelEvalResult]) -> AggregateMetrics:
    """Compute micro (pooled counts) and macro (unweighted channel mean) aggregates."""
    if not results:
        return AggregateMetrics(
            num_channels=0,
            pointwise_micro={},
            pointwise_macro={},
            event_micro={},
            event_macro={},
        )

    tp = sum(r.pointwise.tp for r in results)
    fp = sum(r.pointwise.fp for r in results)
    tn = sum(r.pointwise.tn for r in results)
    fn = sum(r.pointwise.fn for r in results)
    pw_steps = sum(r.pointwise.evaluated_timesteps for r in results)

    micro_p = _safe_div(tp, tp + fp)
    micro_r = _safe_div(tp, tp + fn)
    micro_spec = _safe_div(tn, tn + fp)
    micro_fpr = _safe_div(fp, fp + tn)

    gt_ev = sum(r.event.gt_events for r in results)
    pred_ev = sum(r.event.pred_events for r in results)
    det_ev = sum(r.event.detected_gt_events for r in results)
    match_ev = sum(r.event.matched_pred_events for r in results)
    fa_ev = sum(r.event.false_alarm_events for r in results)

    ev_micro_p = _safe_div(match_ev, pred_ev)
    ev_micro_r = _safe_div(det_ev, gt_ev)
    delays = [
        r.event.mean_detection_delay
        for r in results
        if r.event.mean_detection_delay is not None
    ]

    return AggregateMetrics(
        num_channels=len(results),
        pointwise_micro={
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "precision": micro_p,
            "recall": micro_r,
            "f1": _f1(micro_p, micro_r),
            "specificity": micro_spec,
            "fpr": micro_fpr,
            "evaluated_timesteps": pw_steps,
        },
        pointwise_macro={
            "precision": float(np.mean([r.pointwise.precision for r in results])),
            "recall": float(np.mean([r.pointwise.recall for r in results])),
            "f1": float(np.mean([r.pointwise.f1 for r in results])),
            "specificity": float(np.mean([r.pointwise.specificity for r in results])),
            "fpr": float(np.mean([r.pointwise.fpr for r in results])),
        },
        event_micro={
            "gt_events": gt_ev,
            "pred_events": pred_ev,
            "detected_gt_events": det_ev,
            "matched_pred_events": match_ev,
            "false_alarm_events": fa_ev,
            "event_detection_rate": ev_micro_r,
            "event_precision": ev_micro_p,
            "event_recall": ev_micro_r,
            "event_f1": _f1(ev_micro_p, ev_micro_r),
            "mean_detection_delay": float(np.mean(delays)) if delays else None,
            "false_alarms_per_1k_steps": _safe_div(fa_ev * 1000.0, pw_steps),
        },
        event_macro={
            "event_detection_rate": float(np.mean([r.event.event_detection_rate for r in results])),
            "event_precision": float(np.mean([r.event.event_precision for r in results])),
            "event_recall": float(np.mean([r.event.event_recall for r in results])),
            "event_f1": float(np.mean([r.event.event_f1 for r in results])),
            "mean_detection_delay": float(np.mean(delays)) if delays else None,
            "false_alarms_per_1k_steps": float(
                np.mean([r.event.false_alarms_per_1k_steps for r in results])
            ),
        },
    )
