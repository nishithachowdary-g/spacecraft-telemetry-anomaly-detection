"""Reproducible EDA entry point generating summary JSON and Matplotlib plots."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from spacecraft_ai.data.ingestion import build_channel_manifests
from spacecraft_ai.eda.plots import generate_eda_plots
from spacecraft_ai.eda.statistics import compute_dataset_eda_summary, write_eda_summary

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("run_eda")


def run_eda(raw_dir: Path, output_dir: Path) -> Path:
    """Compute EDA statistics and generate plots for NASA SMAP/MSL telemetry."""
    labels_path = raw_dir / "labeled_anomalies.csv"
    logger.info("Computing channel-by-channel EDA statistics from %s", raw_dir)
    summary = compute_dataset_eda_summary(raw_dir, labels_path)
    summary_path = write_eda_summary(summary, output_dir / "eda_summary.json")
    logger.info("Saved EDA summary JSON to %s", summary_path)

    manifests = build_channel_manifests(raw_dir, labels_path)
    plots = generate_eda_plots(summary, manifests, output_dir)
    logger.info("Generated %d EDA visualizations in %s", len(plots), output_dir)
    return summary_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run EDA on NASA SMAP/MSL telemetry.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports/eda"))
    args = parser.parse_args()
    run_eda(args.raw_dir, args.output_dir)


if __name__ == "__main__":
    main()
