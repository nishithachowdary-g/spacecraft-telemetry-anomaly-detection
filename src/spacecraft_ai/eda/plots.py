"""Matplotlib visualizations for NASA SMAP/MSL Exploratory Data Analysis."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from spacecraft_ai.data.ingestion import ChannelManifest, load_channel_array
from spacecraft_ai.eda.statistics import DatasetEDASummary, build_anomaly_mask


def _plot_smap_vs_msl_overview(summary: DatasetEDASummary, out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    spacecrafts = ["SMAP", "MSL"]
    colors = ["#2563eb", "#ea580c"]

    # 1. Channel row counts
    axes[0].bar(spacecrafts, [summary.smap_entries, summary.msl_entries], color=colors)
    axes[0].set_title("Labeled Channel Entries")
    axes[0].set_ylabel("Count")

    # 2. Point vs Contextual anomalies
    smap_cls = summary.smap_summary.get("anomaly_class_counts", {})
    msl_cls = summary.msl_summary.get("anomaly_class_counts", {})
    point_vals = [smap_cls.get("point", 0), msl_cls.get("point", 0)]
    ctx_vals = [smap_cls.get("contextual", 0), msl_cls.get("contextual", 0)]
    x = np.arange(2)
    axes[1].bar(x - 0.18, point_vals, width=0.35, label="Point", color="#16a34a")
    axes[1].bar(x + 0.18, ctx_vals, width=0.35, label="Contextual", color="#9333ea")
    axes[1].set_xticks(x, spacecrafts)
    axes[1].set_title("Anomaly Class Breakdown")
    axes[1].legend()

    # 3. Total test timesteps
    tr_steps = [
        summary.smap_summary.get("total_train_timesteps", 0),
        summary.msl_summary.get("total_train_timesteps", 0),
    ]
    te_steps = [
        summary.smap_summary.get("total_test_timesteps", 0),
        summary.msl_summary.get("total_test_timesteps", 0),
    ]
    axes[2].bar(x - 0.18, tr_steps, width=0.35, label="Train", color="#0284c7")
    axes[2].bar(x + 0.18, te_steps, width=0.35, label="Test", color="#f59e0b")
    axes[2].set_xticks(x, spacecrafts)
    axes[2].set_title("Total Timesteps (Train vs Test)")
    axes[2].legend()

    fig.suptitle("NASA SMAP vs MSL Dataset Overview", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out_path = out_dir / "01_smap_vs_msl_overview.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def _plot_lengths_and_anomaly_rates(summary: DatasetEDASummary, out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    train_lens = [ch.n_train for ch in summary.channels]
    test_lens = [ch.n_test for ch in summary.channels]
    anom_pcts = [ch.anomaly_fraction * 100.0 for ch in summary.channels]

    axes[0].hist(train_lens, bins=20, alpha=0.7, label="Train", color="#2563eb")
    axes[0].hist(test_lens, bins=20, alpha=0.7, label="Test", color="#ea580c")
    axes[0].set_title("Channel Sequence Length Distribution")
    axes[0].set_xlabel("Timesteps")
    axes[0].set_ylabel("Channels")
    axes[0].legend()

    axes[1].hist(anom_pcts, bins=20, color="#dc2626", alpha=0.8)
    axes[1].set_title("Per-Channel Anomaly Coverage (%)")
    axes[1].set_xlabel("Anomalous Test Timesteps (%)")
    axes[1].set_ylabel("Channels")

    fig.tight_layout()
    out_path = out_dir / "02_channel_lengths_and_anomaly_rates.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def _plot_train_vs_test_distributions(summary: DatasetEDASummary, out_dir: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    tr_means = [ch.train_mean for ch in summary.channels]
    te_means = [ch.test_mean for ch in summary.channels]
    tr_stds = [ch.train_std for ch in summary.channels]
    te_stds = [min(ch.test_std, 10.0) for ch in summary.channels]  # clip extreme spike for view

    axes[0].scatter(tr_means, te_means, alpha=0.7, s=28, color="#2563eb")
    axes[0].plot([-1, 1], [-1, 1], "k--", lw=1, label="y = x")
    axes[0].set_title("Train vs Test Mean (Telemetry Col 0)")
    axes[0].set_xlabel("Train Mean")
    axes[0].set_ylabel("Test Mean")
    axes[0].legend()

    axes[1].scatter(tr_stds, te_stds, alpha=0.7, s=28, color="#ea580c")
    axes[1].plot([0, 1.5], [0, 1.5], "k--", lw=1, label="y = x")
    axes[1].set_title("Train vs Test Std (Test Std Clipped at 10.0)")
    axes[1].set_xlabel("Train Std")
    axes[1].set_ylabel("Test Std")
    axes[1].legend()

    fig.tight_layout()
    out_path = out_dir / "03_train_vs_test_distributions.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def _plot_example_channels(
    manifests: list[ChannelManifest],
    target_ids: list[str],
    title: str,
    out_path: Path,
) -> Path | None:
    manifest_map = {m.chan_id: m for m in manifests}
    selected = [manifest_map[cid] for cid in target_ids if cid in manifest_map]
    if not selected:
        selected = manifests[:2]
    if not selected:
        return None

    fig, axes = plt.subplots(len(selected), 1, figsize=(13, 3.6 * len(selected)), squeeze=False)
    for idx, manifest in enumerate(selected):
        ax = axes[idx, 0]
        test_arr = load_channel_array(manifest.test_path)
        vals = test_arr[:, 0]
        ax.plot(vals, lw=0.8, color="#1e293b", label="Telemetry (col 0)")
        for s_idx, (start, end) in enumerate(manifest.anomaly_sequences):
            lbl = "Labeled Anomaly" if s_idx == 0 else None
            ax.axvspan(start, end, color="#ef4444", alpha=0.28, label=lbl)
        ax.set_title(
            f"{manifest.chan_id} ({manifest.spacecraft}) — "
            f"Classes: {manifest.anomaly_classes}, Intervals: {manifest.anomaly_sequences}"
        )
        ax.set_xlabel("Test Timestep")
        ax.set_ylabel("Value")
        ax.legend(loc="upper right")

    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def _plot_normal_vs_anomalous_region(
    manifests: list[ChannelManifest], out_dir: Path
) -> Path | None:
    manifest_map = {m.chan_id: m for m in manifests}
    chosen = manifest_map.get("P-1") or (manifests[0] if manifests else None)
    if chosen is None:
        return None

    test_arr = load_channel_array(chosen.test_path)
    vals = test_arr[:, 0]
    mask = build_anomaly_mask(len(vals), chosen.anomaly_sequences)
    normal_vals = vals[~mask]
    anom_vals = vals[mask]

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.hist(normal_vals, bins=40, density=True, alpha=0.65, label="Normal Region", color="#2563eb")
    if len(anom_vals) > 0:
        ax.hist(
            anom_vals, bins=40, density=True, alpha=0.65, label="Anomalous Region", color="#dc2626"
        )
    ax.set_title(f"Normal vs Anomalous Value Density — {chosen.chan_id} ({chosen.spacecraft})")
    ax.set_xlabel("Telemetry Value (col 0)")
    ax.set_ylabel("Density")
    ax.legend()
    fig.tight_layout()
    out_path = out_dir / "06_normal_vs_anomalous_density.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def generate_eda_plots(
    summary: DatasetEDASummary,
    manifests: list[ChannelManifest],
    out_dir: Path,
) -> list[Path]:
    """Generate and save all Phase 02 EDA plots under out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = [
        _plot_smap_vs_msl_overview(summary, out_dir),
        _plot_lengths_and_anomaly_rates(summary, out_dir),
        _plot_train_vs_test_distributions(summary, out_dir),
    ]

    p_fig = _plot_example_channels(
        manifests,
        ["S-1", "M-6"],
        "Point Anomaly Examples (Test Stream & Labeled Intervals)",
        out_dir / "04_point_anomaly_examples.png",
    )
    if p_fig is not None:
        generated.append(p_fig)

    c_fig = _plot_example_channels(
        manifests,
        ["P-1", "M-1"],
        "Contextual Anomaly Examples (Test Stream & Labeled Intervals)",
        out_dir / "05_contextual_anomaly_examples.png",
    )
    if c_fig is not None:
        generated.append(c_fig)

    d_fig = _plot_normal_vs_anomalous_region(manifests, out_dir)
    if d_fig is not None:
        generated.append(d_fig)

    return generated
