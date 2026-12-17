"""Exploratory Data Analysis (EDA) utilities for NASA SMAP/MSL spacecraft telemetry."""

from spacecraft_ai.eda.plots import generate_eda_plots
from spacecraft_ai.eda.statistics import (
    ChannelEDAStats,
    DatasetEDASummary,
    compute_channel_eda_stats,
    compute_dataset_eda_summary,
    write_eda_summary,
)

__all__ = [
    "ChannelEDAStats",
    "DatasetEDASummary",
    "compute_channel_eda_stats",
    "compute_dataset_eda_summary",
    "generate_eda_plots",
    "write_eda_summary",
]
