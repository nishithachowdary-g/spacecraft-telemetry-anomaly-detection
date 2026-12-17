"""Download, verify, safely extract, and validate NASA SMAP/MSL telemetry datasets."""

from __future__ import annotations

import argparse
import hashlib
import logging
from datetime import UTC, datetime
from pathlib import Path

import requests

from spacecraft_ai.data.archive import SafeArchiveError, extract_zip_safely, verify_zip_archive
from spacecraft_ai.data.inventory import build_dataset_inventory, write_inventory_report
from spacecraft_ai.data.validation import validate_dataset

DATA_ZIP_PRIMARY_URL = "https://s3-us-west-2.amazonaws.com/telemanom/data.zip"
DATA_ZIP_FALLBACK_URL = (
    "https://www.kaggle.com/api/v1/datasets/download/"
    "patrickfleith/nasa-anomaly-detection-dataset-smap-msl"
)
LABELS_CSV_URL = "https://raw.githubusercontent.com/khundman/telemanom/master/labeled_anomalies.csv"

CHUNK_SIZE = 64 * 1024  # 64 KB streaming chunks for low RAM usage
REQUEST_TIMEOUT = 30

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("download_data")


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 digest of a file using streaming reads."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_url_accessible(url: str, *, session: requests.Session) -> int | None:
    """Verify URL returns a successful HTTP status and return Content-Length if provided."""
    resp = session.head(url, allow_redirects=True, timeout=REQUEST_TIMEOUT)
    if resp.status_code in (403, 404, 405):
        resp.close()
        resp = session.get(url, stream=True, timeout=REQUEST_TIMEOUT)
        content_length = resp.headers.get("Content-Length")
        resp.close()
        resp.raise_for_status()
        return int(content_length) if content_length and content_length.isdigit() else None
    resp.raise_for_status()
    content_length = resp.headers.get("Content-Length")
    return int(content_length) if content_length and content_length.isdigit() else None


def stream_download(url: str, dest_path: Path, *, session: requests.Session) -> None:
    """Stream a file to disk via a .part temporary file to prevent partial corruption."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_suffix(dest_path.suffix + ".part")

    with session.get(url, stream=True, timeout=REQUEST_TIMEOUT) as resp:
        resp.raise_for_status()
        total_bytes = int(resp.headers.get("Content-Length", "0") or 0)
        downloaded = 0
        last_reported_pct = -10

        with part_path.open("wb") as fh:
            for chunk in resp.iter_content(chunk_size=CHUNK_SIZE):
                if not chunk:
                    continue
                fh.write(chunk)
                downloaded += len(chunk)
                if total_bytes > 0:
                    pct = int((downloaded * 100) / total_bytes)
                    if pct >= last_reported_pct + 10 or downloaded == total_bytes:
                        logger.info(
                            "Downloading %s: %d%% (%.2f / %.2f MB)",
                            dest_path.name,
                            pct,
                            downloaded / (1024 * 1024),
                            total_bytes / (1024 * 1024),
                        )
                        last_reported_pct = pct

    part_path.replace(dest_path)


def resolve_archive_url(session: requests.Session) -> tuple[str, int | None]:
    """Return the first accessible archive URL (primary Telemanom S3, then official mirror)."""
    try:
        logger.info("Checking primary Telemanom S3 URL: %s", DATA_ZIP_PRIMARY_URL)
        size = check_url_accessible(DATA_ZIP_PRIMARY_URL, session=session)
        return DATA_ZIP_PRIMARY_URL, size
    except requests.HTTPError as exc:
        logger.warning(
            "Primary Telemanom S3 URL unavailable (%s). Falling back to Telemanom-recommended "
            "Kaggle mirror: %s",
            exc,
            DATA_ZIP_FALLBACK_URL,
        )
        size = check_url_accessible(DATA_ZIP_FALLBACK_URL, session=session)
        return DATA_ZIP_FALLBACK_URL, size


def run_acquisition(
    raw_dir: Path,
    *,
    force: bool = False,
    check_only: bool = False,
) -> Path:
    """Execute the full acquisition, extraction, validation, and inventory pipeline."""
    zip_path = raw_dir / "data.zip"
    labels_path = raw_dir / "labeled_anomalies.csv"
    inventory_path = raw_dir / "dataset_inventory.json"

    with requests.Session() as session:
        archive_url, zip_expected_bytes = resolve_archive_url(session)
        logger.info("Checking accessibility of %s", LABELS_CSV_URL)
        labels_expected_bytes = check_url_accessible(LABELS_CSV_URL, session=session)

        if check_only:
            logger.info(
                "URLs accessible. archive=%s (%s bytes), labeled_anomalies.csv=%s bytes",
                archive_url,
                zip_expected_bytes,
                labels_expected_bytes,
            )
            return inventory_path

        need_zip = force or not zip_path.is_file()
        if not need_zip:
            try:
                verify_zip_archive(zip_path)
                logger.info("Existing archive verified; skipping download: %s", zip_path)
            except SafeArchiveError as exc:
                logger.warning("Existing archive invalid (%s); re-downloading.", exc)
                need_zip = True

        if need_zip:
            stream_download(archive_url, zip_path, session=session)
            verify_zip_archive(zip_path)
            logger.info("Verified downloaded archive integrity: %s", zip_path)

        if force or not labels_path.is_file() or labels_path.stat().st_size == 0:
            stream_download(LABELS_CSV_URL, labels_path, session=session)
        else:
            logger.info("Existing labels file found; skipping download: %s", labels_path)

    logger.info("Extracting %s safely into %s", zip_path, raw_dir)
    extracted = extract_zip_safely(zip_path, raw_dir, skip_existing=not force)
    logger.info("Extraction complete (%d files verified/extracted).", len(extracted))

    logger.info("Validating extracted dataset...")
    summary = validate_dataset(
        raw_dir, labels_path, raise_on_error=True, allow_duplicate_chan_ids=True
    )
    if summary.duplicate_chan_ids:
        logger.warning(
            "Known Telemanom metadata duplicate chan_id(s) detected: %s",
            summary.duplicate_chan_ids,
        )
    logger.info(
        "Validation PASSED: %d total channels (SMAP=%d, MSL=%d), %d anomalies.",
        summary.total_channels,
        summary.smap_channels,
        summary.msl_channels,
        summary.total_anomalies,
    )

    acquisition_meta = {
        "acquired_at_utc": datetime.now(UTC).isoformat(),
        "primary_archive_url": DATA_ZIP_PRIMARY_URL,
        "archive_url_used": archive_url,
        "labels_url": LABELS_CSV_URL,
        "archive_size_bytes": zip_path.stat().st_size,
        "archive_sha256": compute_sha256(zip_path),
        "labels_size_bytes": labels_path.stat().st_size,
        "labels_sha256": compute_sha256(labels_path),
    }
    inventory = build_dataset_inventory(
        raw_dir,
        labels_path,
        acquisition_meta=acquisition_meta,
        validation_summary=summary,
    )
    write_inventory_report(inventory, inventory_path)
    logger.info("Dataset inventory written to %s", inventory_path)
    return inventory_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Acquire and validate NASA SMAP/MSL telemetry datasets."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw"),
        help="Destination directory for raw dataset files (default: data/raw)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download and re-extract even if valid files already exist.",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Only verify remote URL accessibility without downloading.",
    )
    args = parser.parse_args()
    run_acquisition(args.raw_dir, force=args.force, check_only=args.check_only)


if __name__ == "__main__":
    main()
