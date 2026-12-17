"""Reproducible benchmarking pipeline for statistical baselines and Isolation Forest."""

from __future__ import annotations

import argparse
import json
import logging
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from spacecraft_ai.baselines.isolation_forest import IsolationForestConfig, IsolationForestDetector
from spacecraft_ai.baselines.statistical import (
    EWMAConfig,
    EWMADetector,
    RollingIQRConfig,
    RollingIQRDetector,
    ZScoreConfig,
    ZScoreDetector,
)
from spacecraft_ai.data.ingestion import build_channel_manifests, load_channel_array
from spacecraft_ai.evaluation.intervals import deduplicate_manifests
from spacecraft_ai.evaluation.metrics import (
    ChannelEvalResult,
    aggregate_results,
    evaluate_channel,
)
from spacecraft_ai.preprocessing.scaling import split_train_validation

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("run_baselines")

DEFAULT_SUBSET = ["P-1", "S-1", "E-1", "P-2", "M-6", "M-1", "T-4", "F-7"]


def _build_detectors(chan_id: str, seed: int) -> dict[str, Any]:
    return {
        "zscore_standard": ZScoreDetector(
            chan_id, ZScoreConfig(variant="standard", threshold=3.0)
        ),
        "zscore_robust": ZScoreDetector(chan_id, ZScoreConfig(variant="robust", threshold=3.0)),
        "rolling_iqr": RollingIQRDetector(
            chan_id, RollingIQRConfig(window_size=50, multiplier=3.0)
        ),
        "ewma": EWMADetector(chan_id, EWMAConfig(alpha=0.2, warmup_steps=20, threshold=3.0)),
        "isolation_forest": IsolationForestDetector(
            chan_id,
            IsolationForestConfig(
                n_estimators=100,
                max_samples=256,
                random_state=seed,
                calibration_quantile=0.99,
            ),
        ),
    }


def run_benchmark(
    raw_dir: Path,
    output_dir: Path,
    *,
    channels: list[str] | None = None,
    val_fraction: float = 0.15,
    seed: int = 42,
) -> Path:
    """Run train-fit, val-calibrate, test-evaluate benchmark one channel at a time."""
    labels_path = raw_dir / "labeled_anomalies.csv"
    raw_manifests = build_channel_manifests(raw_dir, labels_path)
    manifests = deduplicate_manifests(raw_manifests)

    if channels is not None:
        wanted = set(channels)
        manifests = [m for m in manifests if m.chan_id in wanted]

    logger.info(
        "Starting baseline benchmark on %d unique channels (val_fraction=%.2f, seed=%d)",
        len(manifests),
        val_fraction,
        seed,
    )

    model_names = [
        "zscore_standard",
        "zscore_robust",
        "rolling_iqr",
        "ewma",
        "isolation_forest",
    ]
    results_by_model: dict[str, list[ChannelEvalResult]] = {name: [] for name in model_names}
    runtimes_sec: dict[str, float] = {name: 0.0 for name in model_names}
    per_channel_rows: list[dict[str, Any]] = []

    for manifest in manifests:
        train_raw = load_channel_array(manifest.train_path)
        test_raw = load_channel_array(manifest.test_path)
        tr_split, val_split = split_train_validation(train_raw, val_fraction=val_fraction)

        detectors = _build_detectors(manifest.chan_id, seed=seed)
        for model_name, detector in detectors.items():
            t0 = time.perf_counter()
            detector.fit(tr_split)
            if hasattr(detector, "calibrate_threshold"):
                detector.calibrate_threshold(val_split)
            out = detector.score(test_raw, split_name="test")
            elapsed = time.perf_counter() - t0
            runtimes_sec[model_name] += elapsed

            eval_res = evaluate_channel(
                chan_id=manifest.chan_id,
                spacecraft=manifest.spacecraft,
                n_timesteps=len(test_raw),
                gt_intervals=manifest.anomaly_sequences,
                y_pred=out.predictions,
                valid_mask=out.valid_mask,
            )
            results_by_model[model_name].append(eval_res)
            per_channel_rows.append(
                {
                    "model": model_name,
                    "chan_id": manifest.chan_id,
                    "spacecraft": manifest.spacecraft,
                    "threshold": out.threshold,
                    "runtime_sec": round(elapsed, 4),
                    "pw_tp": eval_res.pointwise.tp,
                    "pw_fp": eval_res.pointwise.fp,
                    "pw_tn": eval_res.pointwise.tn,
                    "pw_fn": eval_res.pointwise.fn,
                    "pw_precision": eval_res.pointwise.precision,
                    "pw_recall": eval_res.pointwise.recall,
                    "pw_f1": eval_res.pointwise.f1,
                    "pw_fpr": eval_res.pointwise.fpr,
                    "ev_gt": eval_res.event.gt_events,
                    "ev_pred": eval_res.event.pred_events,
                    "ev_detected": eval_res.event.detected_gt_events,
                    "ev_precision": eval_res.event.event_precision,
                    "ev_recall": eval_res.event.event_recall,
                    "ev_f1": eval_res.event.event_f1,
                    "ev_delay": eval_res.event.mean_detection_delay,
                    "ev_fa_per_1k": eval_res.event.false_alarms_per_1k_steps,
                }
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(per_channel_rows).to_csv(output_dir / "baseline_per_channel.csv", index=False)

    summary_payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "reproducibility": {
            "seed": seed,
            "val_fraction": val_fraction,
            "num_channels": len(manifests),
            "channel_subset": [m.chan_id for m in manifests],
            "p2_policy": "union_merge_overlapping_intervals",
        },
        "models": {},
    }
    comparison_rows: list[dict[str, Any]] = []

    for model_name in model_names:
        all_res = results_by_model[model_name]
        smap_res = [r for r in all_res if r.spacecraft == "SMAP"]
        msl_res = [r for r in all_res if r.spacecraft == "MSL"]

        overall_agg = aggregate_results(all_res)
        smap_agg = aggregate_results(smap_res)
        msl_agg = aggregate_results(msl_res)

        summary_payload["models"][model_name] = {
            "runtime_sec": round(runtimes_sec[model_name], 4),
            "overall": asdict(overall_agg),
            "smap": asdict(smap_agg),
            "msl": asdict(msl_agg),
        }
        comparison_rows.append(
            {
                "model": model_name,
                "channels": overall_agg.num_channels,
                "runtime_sec": round(runtimes_sec[model_name], 4),
                "pw_micro_p": overall_agg.pointwise_micro.get("precision", 0.0),
                "pw_micro_r": overall_agg.pointwise_micro.get("recall", 0.0),
                "pw_micro_f1": overall_agg.pointwise_micro.get("f1", 0.0),
                "pw_macro_f1": overall_agg.pointwise_macro.get("f1", 0.0),
                "ev_micro_p": overall_agg.event_micro.get("event_precision", 0.0),
                "ev_micro_r": overall_agg.event_micro.get("event_recall", 0.0),
                "ev_micro_f1": overall_agg.event_micro.get("event_f1", 0.0),
                "ev_macro_f1": overall_agg.event_macro.get("event_f1", 0.0),
                "ev_fa_per_1k": overall_agg.event_micro.get("false_alarms_per_1k_steps", 0.0),
            }
        )

    pd.DataFrame(comparison_rows).to_csv(output_dir / "baseline_comparison.csv", index=False)
    summary_path = output_dir / "baseline_summary.json"
    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    logger.info("Saved baseline results to %s", output_dir)
    return summary_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run statistical & Isolation Forest baselines.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/baselines"))
    parser.add_argument(
        "--all-channels",
        action="store_true",
        help="Run across all 81 deduplicated labeled channels instead of the 8-channel subset.",
    )
    parser.add_argument("--channels", nargs="*", default=None)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    selected = None if args.all_channels else (args.channels or DEFAULT_SUBSET)
    run_benchmark(
        args.raw_dir,
        args.output_dir,
        channels=selected,
        val_fraction=args.val_fraction,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
