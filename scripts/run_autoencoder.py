"""Reproducible CPU LSTM Autoencoder benchmark, registry registration, and 7-model comparison."""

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

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from spacecraft_ai.data.ingestion import build_channel_manifests, load_channel_array
from spacecraft_ai.evaluation.intervals import deduplicate_manifests
from spacecraft_ai.evaluation.metrics import (
    ChannelEvalResult,
    aggregate_results,
    evaluate_channel,
)
from spacecraft_ai.preprocessing.scaling import split_train_validation
from spacecraft_ai.registry.model_registry import ModelRecord, ModelRegistry
from spacecraft_ai.training.autoencoder_trainer import (
    AutoencoderTrainingConfig,
    calibrate_reconstruction_threshold,
    fit_feature_error_stats,
    reconstruct_and_score,
    train_channel_autoencoder,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("run_autoencoder")

DEFAULT_SUBSET = ["P-1", "S-1", "E-1", "P-2", "M-6", "M-1", "T-4", "F-7"]


def _plot_training_losses(
    histories: dict[str, tuple[list[float], list[float]]], out_path: Path
) -> None:
    if not histories:
        return
    n = len(histories)
    cols = 4
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(14, 3.2 * rows), squeeze=False)
    for idx, (cid, (tr_l, val_l)) in enumerate(histories.items()):
        ax = axes[idx // cols, idx % cols]
        ax.plot(tr_l, label="Train MSE", color="#2563eb")
        ax.plot(val_l, label="Val MSE", color="#ea580c")
        ax.set_title(cid)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("MSE")
        ax.legend(fontsize=8)
    for idx in range(n, rows * cols):
        axes[idx // cols, idx % cols].axis("off")
    fig.suptitle("LSTM Autoencoder Training vs Validation Loss", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _aggregate_from_csv(
    df: pd.DataFrame, model_name: str, eval_cids: set[str]
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    sub = df[df["chan_id"].isin(eval_cids)]
    for m_name, grp in sub.groupby("model"):
        tp = int(grp["pw_tp"].sum()) if "pw_tp" in grp else 0
        fp = int(grp["pw_fp"].sum()) if "pw_fp" in grp else 0
        fn = int(grp["pw_fn"].sum()) if "pw_fn" in grp else 0
        tn = int(grp["pw_tn"].sum()) if "pw_tn" in grp else 0
        pw_steps = tp + fp + tn + fn
        pw_p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        pw_r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        pw_f1 = (2 * pw_p * pw_r / (pw_p + pw_r)) if (pw_p + pw_r) > 0 else 0.0
        pw_spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0

        ev_gt = int(grp["ev_gt"].sum())
        ev_pred = int(grp["ev_pred"].sum())
        ev_det = int(grp["ev_detected"].sum())
        ev_fa = ev_pred - ev_det
        ev_p = ev_det / ev_pred if ev_pred > 0 else 0.0
        ev_r = ev_det / ev_gt if ev_gt > 0 else 0.0
        ev_f1 = (2 * ev_p * ev_r / (ev_p + ev_r)) if (ev_p + ev_r) > 0 else 0.0
        rt_col = "runtime_sec" if "runtime_sec" in grp else "train_sec"
        rows.append(
            {
                "model": str(m_name),
                "channels": int(len(grp)),
                "evaluated_timesteps": pw_steps,
                "runtime_sec": round(float(grp[rt_col].sum()), 4),
                "pw_micro_p": pw_p,
                "pw_micro_r": pw_r,
                "pw_micro_f1": pw_f1,
                "pw_micro_spec": pw_spec,
                "pw_macro_f1": float(grp["pw_f1"].mean()),
                "ev_micro_p": ev_p,
                "ev_micro_r": ev_r,
                "ev_micro_f1": ev_f1,
                "ev_macro_f1": float(grp["ev_f1"].mean()),
                "ev_micro_fa_per_1k": (ev_fa * 1000.0 / pw_steps) if pw_steps > 0 else 0.0,
                "ev_macro_fa_per_1k": float(grp["ev_fa_per_1k"].mean()),
            }
        )
    return rows


def run_autoencoder_benchmark(
    raw_dir: Path,
    artifact_dir: Path,
    output_dir: Path,
    registry_path: Path,
    *,
    channels: list[str] | None = None,
    epochs: int = 12,
    sequence_length: int = 50,
    hidden_dim: int = 32,
    latent_dim: int = 16,
    seed: int = 42,
    mad_k: float = 4.0,
) -> Path:
    """Train per-channel CPU LSTM Autoencoders, register them, and compare all 7 models."""
    labels_path = raw_dir / "labeled_anomalies.csv"
    manifests = deduplicate_manifests(build_channel_manifests(raw_dir, labels_path))
    if channels is not None:
        wanted = set(channels)
        manifests = [m for m in manifests if m.chan_id in wanted]

    train_cfg = AutoencoderTrainingConfig(
        sequence_length=sequence_length,
        stride=1,
        hidden_dim=hidden_dim,
        latent_dim=latent_dim,
        num_layers=1,
        dropout=0.0,
        batch_size=64,
        epochs=epochs,
        patience=3,
        seed=seed,
    )
    registry = ModelRegistry(registry_path)

    eval_results: list[ChannelEvalResult] = []
    per_channel_rows: list[dict[str, Any]] = []
    histories: dict[str, tuple[list[float], list[float]]] = {}
    total_train_sec = 0.0
    total_infer_sec = 0.0

    logger.info(
        "Starting CPU LSTM Autoencoder benchmark on %d channels (seq=%d, hidden=%d, latent=%d)",
        len(manifests),
        sequence_length,
        hidden_dim,
        latent_dim,
    )

    for manifest in manifests:
        cid = manifest.chan_id
        train_raw = load_channel_array(manifest.train_path)
        test_raw = load_channel_array(manifest.test_path)

        res = train_channel_autoencoder(
            train_raw,
            chan_id=cid,
            config=train_cfg,
            artifact_dir=artifact_dir,
        )
        total_train_sec += res.duration_sec
        histories[cid] = (res.train_losses, res.val_losses)

        _, val_split = split_train_validation(train_raw, val_fraction=train_cfg.val_fraction)
        t_inf0 = time.perf_counter()
        val_rec = reconstruct_and_score(
            res.model,
            res.preprocessor,
            val_split,
            chan_id=cid,
            split_name="val",
            score_mode="target_col",
        )
        threshold = calibrate_reconstruction_threshold(
            val_rec.errors,
            val_rec.valid_mask,
            method="robust_mad",
            mad_k=mad_k,
        )
        feat_stats = fit_feature_error_stats(res.model, res.preprocessor, val_split)
        feat_center_list = [float(x) for x in feat_stats.center]
        feat_scale_list = [float(x) for x in feat_stats.scale]
        test_rec = reconstruct_and_score(
            res.model,
            res.preprocessor,
            test_raw,
            chan_id=cid,
            split_name="test",
            score_mode="target_col",
        )
        preds = (test_rec.errors > threshold) & test_rec.valid_mask
        infer_sec = time.perf_counter() - t_inf0
        total_infer_sec += infer_sec

        ev = evaluate_channel(
            chan_id=cid,
            spacecraft=manifest.spacecraft,
            n_timesteps=len(test_raw),
            gt_intervals=manifest.anomaly_sequences,
            y_pred=preds,
            valid_mask=test_rec.valid_mask,
        )
        eval_results.append(ev)

        metrics_dict = {
            "pw_precision": ev.pointwise.precision,
            "pw_recall": ev.pointwise.recall,
            "pw_f1": ev.pointwise.f1,
            "pw_specificity": ev.pointwise.specificity,
            "ev_precision": ev.event.event_precision,
            "ev_recall": ev.event.event_recall,
            "ev_f1": ev.event.event_f1,
            "ev_fa_per_1k": ev.event.false_alarms_per_1k_steps,
        }

        if res.checkpoint_dir is not None:
            cal_payload = {
                "method": "robust_mad",
                "mad_k": mad_k,
                "threshold": float(threshold),
                "score_mode": "target_col",
                "feature_error_center": feat_center_list,
                "feature_error_scale": feat_scale_list,
            }
            (res.checkpoint_dir / "calibration.json").write_text(
                json.dumps(cal_payload, indent=2), encoding="utf-8"
            )
            registry.register(
                ModelRecord(
                    model_id=f"lstm_autoencoder__{cid}__seed{seed}",
                    model_family="lstm_autoencoder",
                    algorithm_name="lstm_autoencoder",
                    chan_id=cid,
                    model_config=asdict(res.model.config),
                    training_config=asdict(train_cfg),
                    dataset_version="nasa_smap_msl_telemanom",
                    preprocessing_config=asdict(res.preprocessor.config),
                    val_loss=res.best_val_loss,
                    calibration_config=cal_payload,
                    evaluation_metrics=metrics_dict,
                    evaluation_protocol="chronological_85_15_p2_union_v1",
                    artifact_paths={
                        "checkpoint_dir": str(res.checkpoint_dir),
                        "weights": str(res.checkpoint_dir / "weights.pt"),
                        "metadata": str(res.checkpoint_dir / "metadata.json"),
                        "preprocessor": str(res.checkpoint_dir / "preprocessor.json"),
                    },
                    random_seed=seed,
                )
            )

        per_channel_rows.append(
            {
                "model": "lstm_autoencoder",
                "chan_id": cid,
                "spacecraft": manifest.spacecraft,
                "best_epoch": res.best_epoch,
                "best_val_loss": round(res.best_val_loss, 6),
                "train_sec": round(res.duration_sec, 4),
                "infer_sec": round(infer_sec, 4),
                "threshold": round(threshold, 6),
                "evaluated_timesteps": ev.pointwise.evaluated_timesteps,
                "pw_tp": ev.pointwise.tp,
                "pw_fp": ev.pointwise.fp,
                "pw_tn": ev.pointwise.tn,
                "pw_fn": ev.pointwise.fn,
                "pw_precision": ev.pointwise.precision,
                "pw_recall": ev.pointwise.recall,
                "pw_f1": ev.pointwise.f1,
                "pw_specificity": ev.pointwise.specificity,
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
        del res, train_raw, test_raw, val_rec, test_rec
        gc.collect()

    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(per_channel_rows).to_csv(output_dir / "autoencoder_per_channel.csv", index=False)
    _plot_training_losses(histories, output_dir / "training_losses.png")

    overall_agg = aggregate_results(eval_results)
    smap_agg = aggregate_results([r for r in eval_results if r.spacecraft == "SMAP"])
    msl_agg = aggregate_results([r for r in eval_results if r.spacecraft == "MSL"])

    comparison_rows: list[dict[str, Any]] = [
        {
            "model": "lstm_autoencoder",
            "channels": overall_agg.num_channels,
            "evaluated_timesteps": overall_agg.pointwise_micro.get("evaluated_timesteps", 0),
            "runtime_sec": round(total_train_sec + total_infer_sec, 4),
            "pw_micro_p": overall_agg.pointwise_micro.get("precision", 0.0),
            "pw_micro_r": overall_agg.pointwise_micro.get("recall", 0.0),
            "pw_micro_f1": overall_agg.pointwise_micro.get("f1", 0.0),
            "pw_micro_spec": overall_agg.pointwise_micro.get("specificity", 0.0),
            "pw_macro_f1": overall_agg.pointwise_macro.get("f1", 0.0),
            "ev_micro_p": overall_agg.event_micro.get("event_precision", 0.0),
            "ev_micro_r": overall_agg.event_micro.get("event_recall", 0.0),
            "ev_micro_f1": overall_agg.event_micro.get("event_f1", 0.0),
            "ev_macro_f1": overall_agg.event_macro.get("event_f1", 0.0),
            "ev_micro_fa_per_1k": overall_agg.event_micro.get("false_alarms_per_1k_steps", 0.0),
            "ev_macro_fa_per_1k": overall_agg.event_macro.get("false_alarms_per_1k_steps", 0.0),
        }
    ]

    eval_cids = {m.chan_id for m in manifests}
    baseline_csv = Path("reports/baselines/baseline_per_channel.csv")
    if baseline_csv.is_file():
        comparison_rows.extend(
            _aggregate_from_csv(pd.read_csv(baseline_csv), "baselines", eval_cids)
        )

    lstm_sum_path = Path("reports/lstm/lstm_summary.json")
    if lstm_sum_path.is_file():
        lstm_sum = json.loads(lstm_sum_path.read_text(encoding="utf-8"))
        ov = lstm_sum["overall"]
        comparison_rows.append(
            {
                "model": "lstm_forecaster",
                "channels": ov["num_channels"],
                "evaluated_timesteps": ov["pointwise_micro"]["evaluated_timesteps"],
                "runtime_sec": round(
                    float(lstm_sum["total_train_sec"]) + float(lstm_sum["total_infer_sec"]), 4
                ),
                "pw_micro_p": ov["pointwise_micro"]["precision"],
                "pw_micro_r": ov["pointwise_micro"]["recall"],
                "pw_micro_f1": ov["pointwise_micro"]["f1"],
                "pw_micro_spec": ov["pointwise_micro"]["specificity"],
                "pw_macro_f1": ov["pointwise_macro"]["f1"],
                "ev_micro_p": ov["event_micro"]["event_precision"],
                "ev_micro_r": ov["event_micro"]["event_recall"],
                "ev_micro_f1": ov["event_micro"]["event_f1"],
                "ev_macro_f1": ov["event_macro"]["event_f1"],
                "ev_micro_fa_per_1k": ov["event_micro"]["false_alarms_per_1k_steps"],
                "ev_macro_fa_per_1k": ov["event_macro"]["false_alarms_per_1k_steps"],
            }
        )

    pd.DataFrame(comparison_rows).to_csv(output_dir / "autoencoder_vs_baselines.csv", index=False)

    summary_payload = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "training_config": asdict(train_cfg),
        "calibration_config": {"method": "robust_mad", "mad_k": mad_k, "score_mode": "target_col"},
        "total_train_sec": round(total_train_sec, 4),
        "total_infer_sec": round(total_infer_sec, 4),
        "overall": asdict(overall_agg),
        "smap": asdict(smap_agg),
        "msl": asdict(msl_agg),
    }
    summary_path = output_dir / "autoencoder_summary.json"
    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    logger.info("Saved Autoencoder benchmark report to %s", output_dir)
    return summary_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate CPU LSTM Autoencoder.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--artifact-dir", type=Path, default=Path("artifacts/models/lstm_autoencoder")
    )
    parser.add_argument("--output-dir", type=Path, default=Path("reports/autoencoder"))
    parser.add_argument(
        "--registry-path", type=Path, default=Path("artifacts/registry/registry.json")
    )
    parser.add_argument("--channels", nargs="*", default=None)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--sequence-length", type=int, default=50)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--latent-dim", type=int, default=16)
    parser.add_argument("--mad-k", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_autoencoder_benchmark(
        args.raw_dir,
        args.artifact_dir,
        args.output_dir,
        args.registry_path,
        channels=args.channels or DEFAULT_SUBSET,
        epochs=args.epochs,
        sequence_length=args.sequence_length,
        hidden_dim=args.hidden_dim,
        latent_dim=args.latent_dim,
        mad_k=args.mad_k,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
