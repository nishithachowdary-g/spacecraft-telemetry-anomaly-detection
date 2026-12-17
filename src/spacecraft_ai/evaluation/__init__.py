"""Evaluation engine for pointwise and event-aware spacecraft anomaly detection."""

from spacecraft_ai.evaluation.intervals import (
    deduplicate_manifests,
    intervals_to_mask,
    merge_intervals,
    predictions_to_intervals,
)
from spacecraft_ai.evaluation.metrics import (
    AggregateMetrics,
    ChannelEvalResult,
    EventMetrics,
    PointwiseMetrics,
    aggregate_results,
    compute_event_metrics,
    compute_pointwise_metrics,
    evaluate_channel,
)

__all__ = [
    "AggregateMetrics",
    "ChannelEvalResult",
    "EventMetrics",
    "PointwiseMetrics",
    "aggregate_results",
    "compute_event_metrics",
    "compute_pointwise_metrics",
    "deduplicate_manifests",
    "evaluate_channel",
    "intervals_to_mask",
    "merge_intervals",
    "predictions_to_intervals",
]
