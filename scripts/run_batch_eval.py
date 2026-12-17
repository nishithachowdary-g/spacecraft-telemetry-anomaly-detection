"""Controlled, checkpoint-resumable batch evaluation CLI for SMAP/MSL channels.

Evaluates a bounded batch of channels on CPU using lightweight baselines
(Robust Z-score + Isolation Forest) without modifying the promoted ModelRegistry.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import time
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from spacecraft_ai.baselines import (
    IsolationForestConfig,
    IsolationForestDetector,
    ZScoreConfig,
    ZScoreDetector,
)
from spacecraft_ai.data.ingestion import build_channel_manifests, load_channel_array
from spacecraft_ai.evaluation import deduplicate_manifests, evaluate_channel
from spacecraft_ai.preprocessing import split_train_validation

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("spacecraft_ai.batch_eval")


def run_batch_evaluation(
    *,
    raw_dir: Path,
    output_dir: Path,
    channels: list[str] | None = None,
    offset: int = 0,
    max_channels: int = 10,
    resume: bool = True,
    seed: int = 42,
) -> Path:
    """Evaluate a bounded slice of labelled channels with checkpoint recovery."""
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = output_dir / "checkpoint.json"
    csv_path = output_dir / "batch_results.csv"

    manifests = deduplicate_manifests(
        build_channel_manifests(raw_dir, raw_dir / "labeled_anomalies.csv")
    )
    if channels:
        wanted = set(channels)
        selected = [m for m in manifests if m.chan_id in wanted]
    else:
        selected = manifests[offset : offset + max_channels]

    completed: set[str] = set()
    failed: dict[str, str] = {}
    rows: list[dict[str, object]] = []
    if resume and ckpt_path.exists() and csv_path.exists():
        ckpt = json.loads(ckpt_path.read_text(encoding="utf-8"))
        completed = set(ckpt.get("completed_channels", []))
        failed = dict(ckpt.get("failed_channels", {}))
        rows = pd.read_csv(csv_path).to_dict(orient="records")
        logger.info("Resuming batch evaluation (%d channels already completed)", len(completed))

    total = len(selected)
    for idx, manifest in enumerate(selected, start=1):
        cid = manifest.chan_id
        if cid in completed:
            logger.info("[%d/%d] Skipping completed channel %s", idx, total, cid)
            continue

        t0 = time.perf_counter()
        try:
            train_raw = load_channel_array(manifest.train_path)
            test_raw = load_channel_array(manifest.test_path)
            tr_sub, val_sub = split_train_validation(train_raw, val_fraction=0.15)

            z_det = ZScoreDetector(cid, ZScoreConfig(variant="robust", threshold=3.5)).fit(tr_sub)
            z_out = z_det.score(test_raw, split_name="test")
            z_ev = evaluate_channel(
                chan_id=cid,
                spacecraft=manifest.spacecraft,
                n_timesteps=len(test_raw),
                gt_intervals=manifest.anomaly_sequences,
                y_pred=z_out.predictions,
                valid_mask=z_out.valid_mask,
            )

            if_det = IsolationForestDetector(
                cid,
                IsolationForestConfig(n_estimators=100, contamination=0.01, random_state=seed),
            ).fit(tr_sub)
            if len(val_sub) > 30:
                if_det.calibrate_threshold(val_sub, quantile=0.99)
            if_out = if_det.score(test_raw, split_name="test")
            if_ev = evaluate_channel(
                chan_id=cid,
                spacecraft=manifest.spacecraft,
                n_timesteps=len(test_raw),
                gt_intervals=manifest.anomaly_sequences,
                y_pred=if_out.predictions,
                valid_mask=if_out.valid_mask,
            )

            elapsed = round(time.perf_counter() - t0, 3)
            for model_name, ev in (("zscore_robust", z_ev), ("isolation_forest", if_ev)):
                rows.append(
                    {
                        "chan_id": cid,
                        "spacecraft": manifest.spacecraft,
                        "model": model_name,
                        "pw_f1": ev.pointwise.f1,
                        "ev_f1": ev.event.event_f1,
                        "ev_detected": ev.event.detected_gt_events,
                        "ev_total_gt": ev.event.gt_events,
                        "false_alarms": ev.event.false_alarm_events,
                        "runtime_sec": elapsed,
                    }
                )

            completed.add(cid)
            failed.pop(cid, None)
            pd.DataFrame(rows).to_csv(csv_path, index=False)
            logger.info(
                "[%d/%d] %s done in %.2fs (iforest ev_f1=%.3f)",
                idx,
                total,
                cid,
                elapsed,
                if_ev.event.event_f1,
            )
            del train_raw, test_raw, tr_sub, val_sub, z_det, if_det
        except Exception as exc:
            failed[cid] = str(exc)
            logger.warning("[%d/%d] %s failed: %s", idx, total, cid, exc)
        finally:
            ckpt_path.write_text(
                json.dumps(
                    {
                        "completed_channels": sorted(completed),
                        "failed_channels": failed,
                        "last_channel": cid,
                        "seed": seed,
                        "note": "Read-only batch evaluation; promoted registry untouched.",
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            gc.collect()

    summary_path = output_dir / "batch_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "evaluated_channels": len(completed),
                "results_csv": str(csv_path),
                "models": ["zscore_robust", "isolation_forest"],
                "sample_row": asdict(z_ev.event) if rows and "z_ev" in locals() else None,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return csv_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Controlled batch evaluation CLI (never alters promoted registry)."
    )
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/batch_eval"))
    parser.add_argument("--channels", nargs="*", default=None)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--max-channels", type=int, default=10)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_batch_evaluation(
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
        channels=args.channels,
        offset=args.offset,
        max_channels=args.max_channels,
        resume=not args.no_resume,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
