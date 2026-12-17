"""Safe ZIP archive verification and extraction utilities."""

from __future__ import annotations

import shutil
import zipfile
from pathlib import Path


class SafeArchiveError(Exception):
    """Raised when an archive is missing, corrupted, or contains unsafe paths."""


def verify_zip_archive(zip_path: Path) -> list[str]:
    """Verify ZIP archive integrity and return member names.

    Args:
        zip_path: Path to the ZIP file on disk.

    Returns:
        List of archive member names.

    Raises:
        SafeArchiveError: If the file does not exist, is not a valid ZIP, or fails CRC checks.
    """
    if not zip_path.is_file():
        raise SafeArchiveError(f"Archive does not exist: {zip_path}")

    try:
        with zipfile.ZipFile(zip_path, mode="r") as zf:
            corrupted_member = zf.testzip()
            if corrupted_member is not None:
                raise SafeArchiveError(
                    f"Corrupted member detected in archive {zip_path}: {corrupted_member}"
                )
            return zf.namelist()
    except zipfile.BadZipFile as exc:
        raise SafeArchiveError(f"Invalid or corrupted ZIP archive {zip_path}: {exc}") from exc
    except OSError as exc:
        raise SafeArchiveError(f"Failed reading archive {zip_path}: {exc}") from exc


def _resolve_safe_target(dest_dir: Path, member_name: str) -> Path:
    """Resolve an archive member path inside dest_dir, rejecting path traversal."""
    if not member_name or member_name.startswith(("/", "\\")):
        raise SafeArchiveError(f"Unsafe absolute archive member path: {member_name!r}")

    resolved_dest = dest_dir.resolve()
    # Normalize POSIX-style ZIP separators safely
    rel_parts = [part for part in member_name.replace("\\", "/").split("/") if part]
    if any(part == ".." for part in rel_parts):
        raise SafeArchiveError(f"Path traversal detected in archive member: {member_name!r}")

    candidate = (resolved_dest / Path(*rel_parts)).resolve()
    if candidate != resolved_dest and resolved_dest not in candidate.parents:
        raise SafeArchiveError(f"Archive member escapes target directory: {member_name!r}")
    return candidate


def extract_zip_safely(
    zip_path: Path,
    dest_dir: Path,
    *,
    skip_existing: bool = True,
) -> list[Path]:
    """Safely extract a ZIP archive into dest_dir without path traversal.

    Args:
        zip_path: Path to the ZIP archive.
        dest_dir: Destination root directory.
        skip_existing: Skip extracting files that already exist with matching byte size.

    Returns:
        List of extracted (or verified existing) file paths.

    Raises:
        SafeArchiveError: On corrupted archive, path traversal, or I/O failure.
    """
    verify_zip_archive(zip_path)
    dest_dir.mkdir(parents=True, exist_ok=True)
    extracted_paths: list[Path] = []

    try:
        with zipfile.ZipFile(zip_path, mode="r") as zf:
            for info in zf.infolist():
                target_path = _resolve_safe_target(dest_dir, info.filename)
                if info.is_dir():
                    target_path.mkdir(parents=True, exist_ok=True)
                    continue

                target_path.parent.mkdir(parents=True, exist_ok=True)
                if (
                    skip_existing
                    and target_path.is_file()
                    and target_path.stat().st_size == info.file_size
                ):
                    extracted_paths.append(target_path)
                    continue

                with zf.open(info, mode="r") as src, target_path.open("wb") as dst:
                    shutil.copyfileobj(src, dst, length=1024 * 1024)
                extracted_paths.append(target_path)
    except SafeArchiveError:
        raise
    except (zipfile.BadZipFile, OSError, ValueError) as exc:
        raise SafeArchiveError(f"Extraction failed for {zip_path}: {exc}") from exc

    return extracted_paths
