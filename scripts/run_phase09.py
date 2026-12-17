"""Phase 09: Multi-feature AE evaluation, post-processing comparison, and 4-family registration."""

from __future__ import annotations

import argparse
import gc
import json
import logging
import time
import tracemalloc
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from spacecraft_ai.baselines.isolation_forest import IsolationForestConfig, IsolationForestDetector
from spacecraft_ai.baselines.serialization import (
    save_isolation_forest_detector,
    save_statistical_detector,
)
from spacecraft_ai.baselines.statistical import (
    EWMAConfig,
    EWMADetector,
    RollingIQRConfig,
    RollingIQRDetector,
    ZScoreConfig,
    ZScoreDetector,
)
from spacecraft_ai.data.ingestion import build_channel_manifests, load_channel_array
from spacecraft_ai.detection.dynamic_threshold import DynamicThresholder
from spacecraft_ai.evaluation.intervals import deduplicate_manifests, intervals_to_mask
from spacecraft_ai.evaluation.metrics import (
    ChannelEvalResult,
    aggregate_results,
    evaluate_channel,
)
from spacecraft_ai.models.lstm_autoencoder import load_autoencoder_checkpoint
from spacecraft_ai.models.lstm_forecaster import load_lstm_checkpoint
from spacecraft_ai.preprocessing.scaling import ChannelPreprocessor, split_train_validation
from spacecraft_ai.registry.model_registry import ModelRecord, ModelRegistry
from spacecraft_ai.services.postprocessing import PostProcessingConfig, postprocess_anomaly_scores
from spacecraft_ai.training.autoencoder_trainer import (
    ScoreMode,
    calibrate_reconstruction_threshold,
    fit_feature_error_stats,
    reconstruct_and_score,
)
from spacecraft_ai.training.forecasting import forecast_and_score

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("run_phase09")

BENCHMARK_CHANNELS = ["P-1", "S-1", "E-1", "P-2", "M-6", "M-1", "T-4", "F-7"]


def _dir_size_kb(path: Path) -> float:
    if path.is_file():
        return round(path.stat().st_size / 1024.0, 2)
    if path.is_dir():
        return round(sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / 1024.0, 2)
    return 0.0


def _plot_phase09_charts(df: pd.DataFrame, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    models = df["model"].tolist()
    x = np.arange(len(models))

    # 1. Event F1 vs Micro FA / 1k steps
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].barh(x, df["ev_micro_f1"], color="#4f6d8f")
    axes[0].set_yticks(x, models, fontsize=8)
    axes[0].set_xlabel("Event Micro F1")
    axes[0].set_title("Event Micro F1 Comparison")
    axes[0].invert_yaxis()

    axes[1].barh(x, df["ev_micro_fa_per_1k"], color="#a64d55")
    axes[1].set_yticks(x, models, fontsize=8)
    axes[1].set_xlabel("False Alarms per 1,000 Evaluated Steps")
    axes[1].set_title("False Alarm Rate (Lower is Better)")
    axes[1].invert_yaxis()
    fig.tight_layout()
    fig.savefig(out_dir / "01_event_f1_vs_false_alarms.png", dpi=150)
    plt.close(fig)

    # 2. Pointwise vs Event F1
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(x - 0.18, df["pw_micro_f1"], width=0.35, label="Pointwise Micro F1", color="#8ba6c4")
    ax.bar(x + 0.18, df["ev_micro_f1"], width=0.35, label="Event Micro F1", color="#2f4562")
    ax.set_xticks(x, models, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("F1 Score")
    ax.set_title("Pointwise vs Event-Level Micro F1 (8-Channel Subset)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "02_pointwise_vs_event_f1.png", dpi=150)
    plt.close(fig)

    # 3. Inference Runtime & Artifact Size
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].barh(x, df["infer_sec"], color="#6b8cae")
    axes[0].set_yticks(x, models, fontsize=8)
    axes[0].set_xlabel("Total 8-Channel Inference Time (s)")
    axes[0].set_title("CPU Inference Runtime")
    axes[0].invert_yaxis()

    axes[1].barh(x, df["avg_artifact_kb"], color="#b8864b")
    axes[1].set_yticks(x, models, fontsize=8)
    axes[1].set_xlabel("Avg Artifact Size per Channel (KB)")
    axes[1].set_title("Model Artifact Footprint")
    axes[1].invert_yaxis()
    fig.tight_layout()
    fig.savefig(out_dir / "03_inference_runtime_and_size.png", dpi=150)
    plt.close(fig)


def run_phase09(
    raw_dir: Path = Path("data/raw"),
    registry_path: Path = Path("artifacts/registry/registry.json"),
    output_dir: Path = Path("reports/phase09"),
    *,
    seed: int = 42,
) -> Path:
    """Run controlled 8-channel Phase 09 benchmark and complete 4-family registration."""
    manifests = deduplicate_manifests(
        build_channel_manifests(raw_dir, raw_dir / "labeled_anomalies.csv")
    )
    wanted = set(BENCHMARK_CHANNELS)
    manifests = [m for m in manifests if m.chan_id in wanted]
    registry = ModelRegistry(registry_path)

    model_keys = [
        "zscore_robust",
        "rolling_iqr",
        "ewma",
        "isolation_forest",
        "lstm_forecaster",
        "lstm_ae__target_col",
        "lstm_ae__mean_all",
        "lstm_ae__standardized_all",
        "lstm_ae__weighted_target_cmd",
        "lstm_ae__target_col_postproc",
    ]
    results_map: dict[str, list[ChannelEvalResult]] = {k: [] for k in model_keys}
    infer_secs: dict[str, float] = {k: 0.0 for k in model_keys}
    peak_mem_mb: dict[str, float] = {k: 0.0 for k in model_keys}
    artifact_kbs: dict[str, list[float]] = {k: [] for k in model_keys}

    for manifest in manifests:
        cid = manifest.chan_id
        train_raw = load_channel_array(manifest.train_path)
        test_raw = load_channel_array(manifest.test_path)
        tr_split, val_split = split_train_validation(train_raw, val_fraction=0.15)
        input_dim = int(train_raw.shape[1])

        # 1. Statistical & Isolation Forest baselines (save & register zscore_robust + iforest)
        z_det = ZScoreDetector(cid, ZScoreConfig(variant="robust", threshold=3.0)).fit(tr_split)
        z_det.calibrate_threshold(val_split)
        z_dir = Path("artifacts/models/zscore_robust") / cid
        z_file = save_statistical_detector(z_dir, z_det, input_dim=input_dim)
        artifact_kbs["zscore_robust"].append(_dir_size_kb(z_file))

        r_det = RollingIQRDetector(cid, RollingIQRConfig(window_size=50, multiplier=3.0)).fit(
            tr_split
        )
        e_det = EWMADetector(cid, EWMAConfig(alpha=0.2, warmup_steps=20, threshold=3.0)).fit(
            tr_split
        )
        e_det.calibrate_threshold(val_split)

        if_det = IsolationForestDetector(
            cid, IsolationForestConfig(n_estimators=100, max_samples=256, random_state=seed)
        ).fit(tr_split)
        if_det.calibrate_threshold(val_split)
        if_dir = Path("artifacts/models/isolation_forest") / cid
        save_isolation_forest_detector(if_dir, if_det, input_dim=input_dim)
        artifact_kbs["isolation_forest"].append(_dir_size_kb(if_dir))

        for name, det in [
            ("zscore_robust", z_det),
            ("rolling_iqr", r_det),
            ("ewma", e_det),
            ("isolation_forest", if_det),
        ]:
            tracemalloc.start()
            t0 = time.perf_counter()
            out = det.score(test_raw, split_name="test")
            infer_secs[name] += time.perf_counter() - t0
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            peak_mem_mb[name] = max(peak_mem_mb[name], peak / (1024 * 1024))
            ev = evaluate_channel(
                chan_id=cid,
                spacecraft=manifest.spacecraft,
                n_timesteps=len(test_raw),
                gt_intervals=manifest.anomaly_sequences,
                y_pred=out.predictions,
                valid_mask=out.valid_mask,
            )
            results_map[name].append(ev)

        # Register zscore_robust & isolation_forest in ModelRegistry
        z_ev = results_map["zscore_robust"][-1]
        registry.register(
            ModelRecord(
                model_id=f"zscore_robust__{cid}",
                model_family="statistical",
                algorithm_name="zscore_robust",
                chan_id=cid,
                model_config={"input_dim": input_dim, "variant": "robust"},
                calibration_config={"threshold": float(z_det.threshold_)},
                evaluation_metrics={
                    "pw_f1": z_ev.pointwise.f1,
                    "ev_f1": z_ev.event.event_f1,
                },
                evaluation_protocol="chronological_85_15_p2_union_v1",
                artifact_paths={"detector": str(z_file)},
                random_seed=seed,
            )
        )
        if_ev = results_map["isolation_forest"][-1]
        registry.register(
            ModelRecord(
                model_id=f"isolation_forest__{cid}__seed{seed}",
                model_family="isolation_forest",
                algorithm_name="isolation_forest",
                chan_id=cid,
                model_config={"input_dim": input_dim, "n_estimators": 100},
                calibration_config={"threshold": float(if_det.threshold_ or 0.0)},
                evaluation_metrics={
                    "pw_f1": if_ev.pointwise.f1,
                    "ev_f1": if_ev.event.event_f1,
                },
                evaluation_protocol="chronological_85_15_p2_union_v1",
                artifact_paths={
                    "checkpoint_dir": str(if_dir),
                    "model": str(if_dir / "model.joblib"),
                    "metadata": str(if_dir / "metadata.json"),
                },
                random_seed=seed,
            )
        )

        # 2. LSTM Forecaster (register existing Phase 04 checkpoint & benchmark)
        fc_dir = Path("artifacts/models/lstm_forecaster") / cid
        if fc_dir.is_dir():
            fc_model, fc_meta = load_lstm_checkpoint(fc_dir)
            fc_prep = ChannelPreprocessor.load(fc_dir / "preprocessor.json")
            artifact_kbs["lstm_forecaster"].append(_dir_size_kb(fc_dir))
            win_size = int(fc_meta.get("training_config", {}).get("window_size", 100))

            tracemalloc.start()
            t0 = time.perf_counter()
            val_fc = forecast_and_score(
                fc_model, fc_prep, val_split, chan_id=cid, split_name="val", window_size=win_size
            )
            test_fc = forecast_and_score(
                fc_model, fc_prep, test_raw, chan_id=cid, split_name="test", window_size=win_size
            )
            dyn = DynamicThresholder().apply(
                test_fc.abs_errors,
                test_fc.valid_mask,
                val_errors=val_fc.abs_errors,
                val_valid_mask=val_fc.valid_mask,
            )
            infer_secs["lstm_forecaster"] += time.perf_counter() - t0
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            peak_mem_mb["lstm_forecaster"] = max(
                peak_mem_mb["lstm_forecaster"], peak / (1024 * 1024)
            )

            fc_ev = evaluate_channel(
                chan_id=cid,
                spacecraft=manifest.spacecraft,
                n_timesteps=len(test_raw),
                gt_intervals=manifest.anomaly_sequences,
                y_pred=dyn.predictions,
                valid_mask=dyn.valid_mask,
            )
            results_map["lstm_forecaster"].append(fc_ev)
            registry.register(
                ModelRecord(
                    model_id=f"lstm_forecaster__{cid}__seed{seed}",
                    model_family="lstm_forecaster",
                    algorithm_name="lstm_forecaster",
                    chan_id=cid,
                    model_config=asdict(fc_model.config),
                    training_config=fc_meta.get("training_config", {}),
                    dataset_version="nasa_smap_msl_telemanom",
                    preprocessing_config=asdict(fc_prep.config),
                    val_loss=fc_meta.get("best_val_loss"),
                    calibration_config={
                        "method": "dynamic_threshold",
                        "z_selected": dyn.z_selected,
                    },
                    evaluation_metrics={
                        "pw_f1": fc_ev.pointwise.f1,
                        "ev_f1": fc_ev.event.event_f1,
                    },
                    evaluation_protocol="chronological_85_15_p2_union_v1",
                    artifact_paths={
                        "checkpoint_dir": str(fc_dir),
                        "weights": str(fc_dir / "weights.pt"),
                        "metadata": str(fc_dir / "metadata.json"),
                        "preprocessor": str(fc_dir / "preprocessor.json"),
                    },
                    random_seed=seed,
                )
            )
            del fc_model

        # 3. LSTM Autoencoder scoring variants + post-processing
        ae_dir = Path("artifacts/models/lstm_autoencoder") / cid
        if ae_dir.is_dir():
            ae_model, _ = load_autoencoder_checkpoint(ae_dir)
            ae_prep = ChannelPreprocessor.load(ae_dir / "preprocessor.json")
            ae_kb = _dir_size_kb(ae_dir)
            feat_stats = fit_feature_error_stats(ae_model, ae_prep, val_split)

            modes: list[tuple[str, ScoreMode]] = [
                ("lstm_ae__target_col", "target_col"),
                ("lstm_ae__mean_all", "mean_all"),
                ("lstm_ae__standardized_all", "standardized_all"),
                ("lstm_ae__weighted_target_cmd", "weighted_target_cmd"),
            ]
            for key, mode in modes:
                artifact_kbs[key].append(ae_kb)
                tracemalloc.start()
                t0 = time.perf_counter()
                val_rec = reconstruct_and_score(
                    ae_model,
                    ae_prep,
                    val_split,
                    chan_id=cid,
                    split_name="val",
                    score_mode=mode,
                    feature_stats=feat_stats if mode == "standardized_all" else None,
                )
                thresh = calibrate_reconstruction_threshold(
                    val_rec.errors, val_rec.valid_mask, method="robust_mad", mad_k=4.0
                )
                test_rec = reconstruct_and_score(
                    ae_model,
                    ae_prep,
                    test_raw,
                    chan_id=cid,
                    split_name="test",
                    score_mode=mode,
                    feature_stats=feat_stats if mode == "standardized_all" else None,
                )
                preds = (test_rec.errors > thresh) & test_rec.valid_mask
                infer_secs[key] += time.perf_counter() - t0
                _, peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                peak_mem_mb[key] = max(peak_mem_mb[key], peak / (1024 * 1024))

                ev = evaluate_channel(
                    chan_id=cid,
                    spacecraft=manifest.spacecraft,
                    n_timesteps=len(test_raw),
                    gt_intervals=manifest.anomaly_sequences,
                    y_pred=preds,
                    valid_mask=test_rec.valid_mask,
                )
                results_map[key].append(ev)

                if mode == "target_col":
                    # Also evaluate post-processed intervals (none smoothing + gap merge + min_len)
                    pp_key = "lstm_ae__target_col_postproc"
                    artifact_kbs[pp_key].append(ae_kb)
                    t_pp0 = time.perf_counter()
                    ivs = postprocess_anomaly_scores(
                        test_rec.errors,
                        test_rec.valid_mask,
                        thresh,
                        config=PostProcessingConfig(
                            enabled=True, smoothing_method="none", merge_gap=2, min_segment_length=3
                        ),
                    )
                    pp_preds = intervals_to_mask(
                        len(test_raw), [(iv.start_idx, iv.end_idx) for iv in ivs]
                    )
                    infer_secs[pp_key] += (time.perf_counter() - t_pp0) + (
                        infer_secs[key] if False else 0.0
                    )
                    results_map[pp_key].append(
                        evaluate_channel(
                            chan_id=cid,
                            spacecraft=manifest.spacecraft,
                            n_timesteps=len(test_raw),
                            gt_intervals=manifest.anomaly_sequences,
                            y_pred=pp_preds,
                            valid_mask=test_rec.valid_mask,
                        )
                    )
            del ae_model

        del train_raw, test_raw
        gc.collect()

    # Fix postproc total infer_sec to include reconstruction time
    infer_secs["lstm_ae__target_col_postproc"] += infer_secs["lstm_ae__target_col"]

    summary_rows: list[dict[str, Any]] = []
    full_summary: dict[str, Any] = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "channels": BENCHMARK_CHANNELS,
        "seed": seed,
        "models": {},
    }

    for key in model_keys:
        res_list = results_map[key]
        if not res_list:
            continue
        agg = aggregate_results(res_list)
        avg_kb = float(np.mean(artifact_kbs[key])) if artifact_kbs[key] else 0.0
        row = {
            "model": key,
            "channels": agg.num_channels,
            "evaluated_timesteps": agg.pointwise_micro.get("evaluated_timesteps", 0),
            "infer_sec": round(infer_secs[key], 4),
            "peak_mem_mb": round(peak_mem_mb[key], 2),
            "avg_artifact_kb": round(avg_kb, 2),
            "pw_micro_p": agg.pointwise_micro.get("precision", 0.0),
            "pw_micro_r": agg.pointwise_micro.get("recall", 0.0),
            "pw_micro_f1": agg.pointwise_micro.get("f1", 0.0),
            "pw_micro_fpr": agg.pointwise_micro.get("fpr", 0.0),
            "pw_macro_f1": agg.pointwise_macro.get("f1", 0.0),
            "ev_micro_p": agg.event_micro.get("event_precision", 0.0),
            "ev_micro_r": agg.event_micro.get("event_recall", 0.0),
            "ev_micro_f1": agg.event_micro.get("event_f1", 0.0),
            "ev_macro_f1": agg.event_macro.get("event_f1", 0.0),
            "ev_detected": agg.event_micro.get("detected_gt_events", 0),
            "ev_total_gt": agg.event_micro.get("gt_events", 0),
            "ev_false_alarms": agg.event_micro.get("false_alarm_events", 0),
            "ev_micro_fa_per_1k": agg.event_micro.get("false_alarms_per_1k_steps", 0.0),
            "ev_mean_delay": agg.event_micro.get("mean_detection_delay"),
        }
        summary_rows.append(row)
        full_summary["models"][key] = {"metrics": asdict(agg), "engineering": row}

    output_dir.mkdir(parents=True, exist_ok=True)
    comp_df = pd.DataFrame(summary_rows)
    comp_df.to_csv(output_dir / "phase09_comparison.csv", index=False)
    comp_df[comp_df["model"].str.startswith("lstm_ae__")].to_csv(
        output_dir / "phase09_ae_variants.csv", index=False
    )
    _plot_phase09_charts(comp_df, output_dir)

    summary_path = output_dir / "phase09_summary.json"
    summary_path.write_text(json.dumps(full_summary, indent=2), encoding="utf-8")
    logger.info(
        "Phase 09 benchmark saved to %s (registered models=%d)",
        output_dir,
        len(registry.list_models()),
    )
    return summary_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Phase 09 ML evaluation & optimization benchmark."
    )
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--registry-path",
        type=Path,
        default=Path("artifacts/registry/registry.json"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("reports/phase09"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_phase09(args.raw_dir, args.registry_path, args.output_dir, seed=args.seed)


if __name__ == "__main__":
    main()
