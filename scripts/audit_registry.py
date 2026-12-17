"""Model Registry audit and validation-only autoencoder calibration backfill tool."""

from __future__ import annotations

import argparse
import gc
import json
import logging
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from spacecraft_ai.data.ingestion import build_channel_manifests, load_channel_array
from spacecraft_ai.evaluation import deduplicate_manifests
from spacecraft_ai.persistence import DatabaseManager, TelemetryRepository
from spacecraft_ai.preprocessing import split_train_validation
from spacecraft_ai.registry import ModelRegistry
from spacecraft_ai.services import InferenceService
from spacecraft_ai.training.autoencoder_trainer import fit_feature_error_stats

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("spacecraft_ai.audit_registry")


def backfill_ae_calibration(
    registry: ModelRegistry,
    *,
    raw_dir: Path,
) -> int:
    """Compute and persist train/val feature_error_center/scale for registered AE models."""
    manifests = {
        m.chan_id: m
        for m in deduplicate_manifests(
            build_channel_manifests(raw_dir, raw_dir / "labeled_anomalies.csv")
        )
    }
    updated = 0
    for rec in [r for r in registry.list_models() if r.model_family == "lstm_autoencoder"]:
        cal = dict(rec.calibration_config)
        if "feature_error_center" in cal and "feature_error_scale" in cal:
            continue
        manifest = manifests.get(rec.chan_id)
        if manifest is None:
            continue

        model, prep, _ = registry.load_artifact(rec.model_id)
        if prep is None:
            continue
        train_raw = load_channel_array(manifest.train_path)
        val_frac = float(rec.training_config.get("val_fraction", 0.15))
        _, val_split = split_train_validation(train_raw, val_fraction=val_frac)
        stats = fit_feature_error_stats(model, prep, val_split)

        cal["feature_error_center"] = [float(x) for x in stats.center]
        cal["feature_error_scale"] = [float(x) for x in stats.scale]
        cal.setdefault("score_mode", "target_col")

        if "checkpoint_dir" in rec.artifact_paths:
            ckpt_dir = Path(rec.artifact_paths["checkpoint_dir"])
            (ckpt_dir / "calibration.json").write_text(
                json.dumps(cal, indent=2), encoding="utf-8"
            )

        registry.register(replace(rec, calibration_config=cal))
        updated += 1
        logger.info("Backfilled validation feature stats for %s", rec.model_id)
        del train_raw, val_split, model, prep
        gc.collect()
    return updated


def audit_registry(
    *,
    registry_path: Path = Path("artifacts/registry/registry.json"),
    raw_dir: Path = Path("data/raw"),
    output_path: Path = Path("reports/final/registry_audit.json"),
    backfill_ae: bool = False,
) -> dict[str, Any]:
    """Verify all registered models across all 4 families without promoting new ones."""
    registry = ModelRegistry(registry_path)
    backfilled = backfill_ae_calibration(registry, raw_dir=raw_dir) if backfill_ae else 0

    tmp_db = Path("reports/final/.audit_tmp.db")
    tmp_db.parent.mkdir(parents=True, exist_ok=True)
    if tmp_db.exists():
        tmp_db.unlink()
    db = DatabaseManager(tmp_db)
    db.initialize()
    service = InferenceService(registry=registry, repository=TelemetryRepository(db))

    records = registry.list_models()
    family_counts: dict[str, int] = {}
    entries: list[dict[str, Any]] = []
    passed = 0

    rng = np.random.default_rng(42)
    for rec in records:
        family_counts[rec.model_family] = family_counts.get(rec.model_family, 0) + 1
        status: dict[str, Any] = {
            "model_id": rec.model_id,
            "model_family": rec.model_family,
            "chan_id": rec.chan_id,
            "evaluation_protocol": rec.evaluation_protocol,
            "sha256_verified": False,
            "lazy_loaded": False,
            "inference_ok": False,
            "standardized_all_ok": None,
            "error": None,
        }
        try:
            status["sha256_verified"] = registry.verify_artifacts(rec.model_id)
            model_obj, _, _ = registry.load_artifact(rec.model_id)
            status["lazy_loaded"] = model_obj is not None

            input_dim = int(rec.model_config.get("input_dim", 1))
            seq_len = max(110, int(rec.model_config.get("sequence_length", 50)) + 10)
            synth = rng.normal(0.0, 0.1, size=(seq_len, input_dim)).astype(np.float32)

            res = service.run_inference(
                chan_id=rec.chan_id,
                model_id=rec.model_id,
                telemetry=synth,
                persist=False,
            )
            status["inference_ok"] = res.evaluated_timesteps > 0

            if rec.model_family == "lstm_autoencoder":
                std_res = service.run_inference(
                    chan_id=rec.chan_id,
                    model_id=rec.model_id,
                    telemetry=synth,
                    score_mode="standardized_all",
                    persist=False,
                )
                status["standardized_all_ok"] = std_res.evaluated_timesteps > 0

            service.cache.clear()
            gc.collect()
            passed += 1
        except Exception as exc:
            status["error"] = str(exc)

        entries.append(status)

    if tmp_db.exists():
        tmp_db.unlink()

    report = {
        "audited_at_utc": datetime.now(UTC).isoformat(),
        "registry_path": str(registry_path),
        "total_models": len(records),
        "passed_models": passed,
        "failed_models": len(records) - passed,
        "backfilled_ae_calibrations": backfilled,
        "family_counts": family_counts,
        "models": entries,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Registry audit complete: %d/%d passed", passed, len(records))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit SPACECRAFT AI ModelRegistry.")
    parser.add_argument(
        "--registry-path", type=Path, default=Path("artifacts/registry/registry.json")
    )
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--output-path", type=Path, default=Path("reports/final/registry_audit.json")
    )
    parser.add_argument("--backfill-ae-calibration", action="store_true")
    args = parser.parse_args()
    audit_registry(
        registry_path=args.registry_path,
        raw_dir=args.raw_dir,
        output_path=args.output_path,
        backfill_ae=args.backfill_ae_calibration,
    )


if __name__ == "__main__":
    main()
