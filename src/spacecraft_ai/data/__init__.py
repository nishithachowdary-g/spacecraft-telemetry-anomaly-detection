"""Data acquisition, archive handling, validation, and inventory for NASA SMAP/MSL telemetry."""

from spacecraft_ai.data.archive import SafeArchiveError, extract_zip_safely, verify_zip_archive
from spacecraft_ai.data.ingestion import (
    ChannelManifest,
    load_channel_array,
    load_labels_dataframe,
)
from spacecraft_ai.data.inventory import build_dataset_inventory, write_inventory_report
from spacecraft_ai.data.validation import (
    DataValidationError,
    ValidationSummary,
    validate_channel_pair,
    validate_dataset,
    validate_labels_dataframe,
)

__all__ = [
    "ChannelManifest",
    "DataValidationError",
    "SafeArchiveError",
    "ValidationSummary",
    "build_dataset_inventory",
    "extract_zip_safely",
    "load_channel_array",
    "load_labels_dataframe",
    "validate_channel_pair",
    "validate_dataset",
    "validate_labels_dataframe",
    "verify_zip_archive",
    "write_inventory_report",
]
