"""Safe artifact serialization for statistical baselines and Isolation Forest."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import joblib

from spacecraft_ai.baselines.isolation_forest import (
    IsolationForestConfig,
    IsolationForestDetector,
)
from spacecraft_ai.baselines.statistical import (
    EWMAConfig,
    EWMADetector,
    RollingIQRConfig,
    RollingIQRDetector,
    ZScoreConfig,
    ZScoreDetector,
)
from spacecraft_ai.preprocessing.features import FeatureConfig


def save_statistical_detector(
    artifact_dir: Path,
    detector: ZScoreDetector | RollingIQRDetector | EWMADetector,
    *,
    input_dim: int | None = None,
) -> Path:
    """Save fitted statistical detector parameters and config as JSON."""
    artifact_dir.mkdir(parents=True, exist_ok=True)
    state: dict[str, Any] = {
        "algorithm": detector.name,
        "chan_id": detector.chan_id,
        "input_dim": input_dim,
        "config": asdict(detector.config),
        "threshold": float(detector.threshold_),
    }
    if isinstance(detector, ZScoreDetector):
        state["center"] = detector.center_
        state["scale"] = detector.scale_
    elif isinstance(detector, RollingIQRDetector):
        state["fallback_scale"] = detector.fallback_scale_
    elif isinstance(detector, EWMADetector):
        state["residual_scale"] = detector.residual_scale_

    out_path = artifact_dir / "detector.json"
    out_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
    return out_path


def load_statistical_detector(
    artifact_path: Path,
) -> ZScoreDetector | RollingIQRDetector | EWMADetector:
    """Restore a fitted statistical detector from JSON."""
    state = json.loads(artifact_path.read_text(encoding="utf-8"))
    algo = state["algorithm"]
    chan_id = str(state["chan_id"])

    if algo == "zscore":
        det = ZScoreDetector(chan_id, ZScoreConfig(**state["config"]))
        det.center_ = state["center"]
        det.scale_ = state["scale"]
        det.threshold_ = float(state["threshold"])
        return det
    if algo == "rolling_iqr":
        det_r = RollingIQRDetector(chan_id, RollingIQRConfig(**state["config"]))
        det_r.fallback_scale_ = state["fallback_scale"]
        det_r.threshold_ = float(state["threshold"])
        return det_r
    if algo == "ewma":
        det_e = EWMADetector(chan_id, EWMAConfig(**state["config"]))
        det_e.residual_scale_ = state["residual_scale"]
        det_e.threshold_ = float(state["threshold"])
        return det_e
    raise ValueError(f"Unknown statistical detector algorithm: {algo!r}")


def save_isolation_forest_detector(
    artifact_dir: Path,
    detector: IsolationForestDetector,
    *,
    input_dim: int | None = None,
) -> Path:
    """Save fitted IsolationForest model (joblib) and JSON metadata."""
    if detector.model_ is None or detector.threshold_ is None:
        raise RuntimeError("Cannot save unfitted IsolationForestDetector.")
    artifact_dir.mkdir(parents=True, exist_ok=True)
    model_path = artifact_dir / "model.joblib"
    meta_path = artifact_dir / "metadata.json"

    joblib.dump(detector.model_, model_path)
    cfg_dict = asdict(detector.config)
    payload = {
        "chan_id": detector.chan_id,
        "input_dim": input_dim,
        "config": cfg_dict,
        "threshold": float(detector.threshold_),
        "feature_names": list(detector.feature_names_ or ()),
    }
    meta_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return artifact_dir


def load_isolation_forest_detector(artifact_dir: Path) -> IsolationForestDetector:
    """Restore fitted IsolationForestDetector from joblib + JSON metadata."""
    meta = json.loads((artifact_dir / "metadata.json").read_text(encoding="utf-8"))
    raw_cfg = dict(meta["config"])
    fc_raw = raw_cfg.pop("feature_config")
    fc_raw["windows"] = tuple(fc_raw["windows"])
    fc_raw["lags"] = tuple(fc_raw["lags"])
    cfg = IsolationForestConfig(**raw_cfg, feature_config=FeatureConfig(**fc_raw))

    det = IsolationForestDetector(str(meta["chan_id"]), cfg)
    det.model_ = joblib.load(artifact_dir / "model.joblib")
    det.threshold_ = float(meta["threshold"])
    det.feature_names_ = tuple(meta["feature_names"])
    return det
