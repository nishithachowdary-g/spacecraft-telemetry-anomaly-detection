"""Reproducible CPU LSTM Forecaster training, dynamic thresholding, and baseline comparison."""

from __future__ import annotations

import argparse
import gc
import json
import logging
import time
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from spacecraft_ai.data.ingestion import build_channel_manifests, load_channel_array
from spacecraft_ai.detection.dynamic_threshold import DynamicThresholdConfig, DynamicThresholder
from spacecraft_ai.evaluation.intervals import deduplicate_manifests
from spacecraft_ai.evaluation.metrics import (
    ChannelEvalResult,
    aggregate_results,
    evaluate_channel,
)
from spacecraft_ai.preprocessing.scaling import split_train_validation
from spacecraft_ai.training.forecasting import forecast_and_score
from spacecraft_ai.training.trainer import TrainingConfig, train_channel_forecaster

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("run_lstm")

DEFAULT_SUBSET = ["P-1", "S-1", "E-1", "P-2", "M-6", "M-1", "T-4", "F-7"]


def run_lstm_benchmark(
    raw_dir: Path,
    artifact_dir: Path,
    output_dir: Path,
    *,
    channels: list[str] | None = None,
    epochs: int = 12,
    window_size: int = 100,
    hidden_dim: int = 64,
    seed: int = 42,
    baseline_per_channel_csv: Path = Path("reports/baselines/baseline_per_channel.csv"),
) -> Path:
    """Train per-channel CPU LSTMs, apply dynamic thresholding, and compare to baselines."""
    labels_path = raw_dir / "labeled_anomalies.csv"
    manifests = deduplicate_manifests(build_channel_manifests(raw_dir, labels_path))
    if channels is not None:
        wanted = set(channels)
        manifests = [m for m in manifests if m.chan_id in wanted]

    train_cfg = TrainingConfig(
        window_size=window_size,
        hidden_dim=hidden_dim,
        num_layers=2,
        dropout=0.2,
        batch_size=64,
        epochs=epochs,
        patience=3,
        seed=seed,
    )
    thresh_cfg = DynamicThresholdConfig()
    thresholder = DynamicThresholder(thresh_cfg)

    eval_results: list[ChannelEvalResult] = []
    per_channel_rows: list[dict[str, Any]] = []
    total_train_sec = 0.0
    total_infer_sec = 0.0

    logger.info(
        "Starting CPU LSTM benchmark on %d channels (window=%d, hidden=%d, epochs=%d, seed=%d)",
        len(manifests),
        window_size,
        hidden_dim,
        epochs,
        seed,
    )

    for manifest in manifests:
        cid = manifest.chan_id
        train_raw = load_channel_array(manifest.train_path)
        test_raw = load_channel_array(manifest.test_path)

        res = train_channel_forecaster(
            train_raw,
            chan_id=cid,
            config=train_cfg,
            artifact_dir=artifact_dir,
        )
        total_train_sec += res.duration_sec

        # Validation residuals for baseline error scale (no test labels used)
        _, val_split = split_train_validation(train_raw, val_fraction=train_cfg.val_fraction)
        t_inf0 = time.perf_counter()
        val_fc = forecast_and_score(
            res.model,
            res.preprocessor,
            val_split,
            chan_id=cid,
            split_name="val",
            window_size=train_cfg.window_size,
            horizon=train_cfg.horizon,
        )
        test_fc = forecast_and_score(
            res.model,
            res.preprocessor,
            test_raw,
            chan_id=cid,
            split_name="test",
            window_size=train_cfg.window_size,
            horizon=train_cfg.horizon,
        )
        dyn_res = thresholder.apply(
            test_fc.abs_errors,
            test_fc.valid_mask,
            val_errors=val_fc.abs_errors,
            val_valid_mask=val_fc.valid_mask,
        )
        infer_sec = time.perf_counter() - t_inf0
        total_infer_sec += infer_sec

        ev = evaluate_channel(
            chan_id=cid,
            spacecraft=manifest.spacecraft,
            n_timesteps=len(test_raw),
            gt_intervals=manifest.anomaly_sequences,
            y_pred=dyn_res.predictions,
            valid_mask=dyn_res.valid_mask,
        )
        eval_results.append(ev)
        per_channel_rows.append(
            {
                "model": "lstm_forecaster",
                "chan_id": cid,
                "spacecraft": manifest.spacecraft,
                "best_epoch": res.best_epoch,
                "best_val_loss": round(res.best_val_loss, 6),
                "train_sec": round(res.duration_sec, 4),
                "infer_sec": round(infer_sec, 4),
                "threshold": round(dyn_res.threshold, 6),
                "z_selected": dyn_res.z_selected,
                "pw_precision": ev.pointwise.precision,
                "pw_recall": ev.pointwise.recall,
                "pw_f1": ev.pointwise.f1,
                "pw_fpr": ev.pointwise.fpr,
                "ev_gt": ev.event.gt_events,
                "ev_pred": ev.event.pred_events,
                "ev_detected": ev.event.detected_gt_events,
                "ev_precision": ev.event.event_precision,
                "ev_recall": ev.event.event_recall,
                "ev_f1": ev.event.event_f1,
                "ev_delay": ev.event.mean_detection_delay,
                "ev_fa_per_1k": ev.event.false_alarms_per_1k_steps,
            }
        )
        logger.info(
            "[%s] epochs=%d val_loss=%.4f train=%.2fs | PW_F1=%.3f EV_F1=%.3f (det=%d/%d)",
            cid,
            res.best_epoch,
            res.best_val_loss,
            res.duration_sec,
            ev.pointwise.f1,
            ev.event.event_f1,
            ev.event.detected_gt_events,
            ev.event.gt_events,
        )

        # Free memory between channels on 8 GB RAM systems
        del res, train_raw, test_raw, val_fc, test_fc, dyn_res
        gc.collect()

    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(per_channel_rows).to_csv(output_dir / "lstm_per_channel.csv", index=False)

    overall_agg = aggregate_results(eval_results)
    smap_agg = aggregate_results([r for r in eval_results if r.spacecraft == "SMAP"])
    msl_agg = aggregate_results([r for r in eval_results if r.spacecraft == "MSL"])

    comparison_rows: list[dict[str, Any]] = [
        {
            "model": "lstm_forecaster",
            "channels": overall_agg.num_channels,
            "runtime_sec": round(total_train_sec + total_infer_sec, 4),
            "pw_micro_f1": overall_agg.pointwise_micro.get("f1", 0.0),
            "pw_macro_f1": overall_agg.pointwise_macro.get("f1", 0.0),
            "ev_micro_p": overall_agg.event_micro.get("event_precision", 0.0),
            "ev_micro_r": overall_agg.event_micro.get("event_recall", 0.0),
            "ev_micro_f1": overall_agg.event_micro.get("event_f1", 0.0),
            "ev_macro_f1": overall_agg.event_macro.get("event_f1", 0.0),
            "ev_fa_per_1k": overall_agg.event_micro.get("false_alarms_per_1k_steps", 0.0),
        }
    ]

    if baseline_per_channel_csv.is_file():
        b_df = pd.read_csv(baseline_per_channel_csv)
        eval_cids = {m.chan_id for m in manifests}
        b_sub = b_df[b_df["chan_id"].isin(eval_cids)]
        for m_name, grp in b_sub.groupby("model"):
            tp = int(grp["pw_tp"].sum())
            fp = int(grp["pw_fp"].sum())
            fn = int(grp["pw_fn"].sum())
            pw_p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            pw_r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            pw_f1 = (2 * pw_p * pw_r / (pw_p + pw_r)) if (pw_p + pw_r) > 0 else 0.0

            ev_gt = int(grp["ev_gt"].sum())
            ev_pred = int(grp["ev_pred"].sum())
            ev_det = int(grp["ev_detected"].sum())
            ev_p = ev_det / ev_pred if ev_pred > 0 else 0.0
            ev_r = ev_det / ev_gt if ev_gt > 0 else 0.0
            ev_f1 = (2 * ev_p * ev_r / (ev_p + ev_r)) if (ev_p + ev_r) > 0 else 0.0
            comparison_rows.append(
                {
                    "model": str(m_name),
                    "channels": int(len(grp)),
                    "runtime_sec": round(float(grp["runtime_sec"].sum()), 4),
                    "pw_micro_f1": pw_f1,
                    "pw_macro_f1": float(grp["pw_f1"].mean()),
                    "ev_micro_p": ev_p,
                    "ev_micro_r": ev_r,
                    "ev_micro_f1": ev_f1,
                    "ev_macro_f1": float(grp["ev_f1"].mean()),
                    "ev_fa_per_1k": float(grp["ev_fa_per_1k"].mean()),
                }
            )

    pd.DataFrame(comparison_rows).to_csv(output_dir / "lstm_vs_baselines.csv", index=False)

    summary_payload = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "training_config": asdict(train_cfg),
        "threshold_config": asdict(thresh_cfg),
        "total_train_sec": round(total_train_sec, 4),
        "total_infer_sec": round(total_infer_sec, 4),
        "overall": asdict(overall_agg),
        "smap": asdict(smap_agg),
        "msl": asdict(msl_agg),
    }
    summary_path = output_dir / "lstm_summary.json"
    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    logger.info("Saved LSTM benchmark report to %s", output_dir)
    return summary_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate CPU LSTM Forecaster.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--artifact-dir", type=Path, default=Path("artifacts/models/lstm_forecaster")
    )
    parser.add_argument("--output-dir", type=Path, default=Path("reports/lstm"))
    parser.add_argument("--all-channels", action="store_true")
    parser.add_argument("--channels", nargs="*", default=None)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--window-size", type=int, default=100)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    selected = None if args.all_channels else (args.channels or DEFAULT_SUBSET)
    run_lstm_benchmark(
        args.raw_dir,
        args.artifact_dir,
        args.output_dir,
        channels=selected,
        epochs=args.epochs,
        window_size=args.window_size,
        hidden_dim=args.hidden_dim,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
