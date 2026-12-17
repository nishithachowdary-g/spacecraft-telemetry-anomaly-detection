"""Unit tests for safe ZIP archive verification and extraction."""

from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from spacecraft_ai.data.archive import SafeArchiveError, extract_zip_safely, verify_zip_archive


def test_verify_and_extract_valid_archive(tmp_path: Path) -> None:
    zip_path = tmp_path / "valid.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("train/P-1.npy", b"fake-train-bytes")
        zf.writestr("test/P-1.npy", b"fake-test-bytes")

    members = verify_zip_archive(zip_path)
    assert sorted(members) == ["test/P-1.npy", "train/P-1.npy"]

    dest = tmp_path / "out"
    extracted = extract_zip_safely(zip_path, dest)
    assert len(extracted) == 2
    assert (dest / "train" / "P-1.npy").read_bytes() == b"fake-train-bytes"
    assert (dest / "test" / "P-1.npy").read_bytes() == b"fake-test-bytes"

    # Second run with skip_existing=True should succeed idempotently
    extracted_again = extract_zip_safely(zip_path, dest, skip_existing=True)
    assert len(extracted_again) == 2


def test_corrupted_archive_raises(tmp_path: Path) -> None:
    bad_zip = tmp_path / "corrupt.zip"
    bad_zip.write_bytes(b"this is definitely not a zip archive")

    with pytest.raises(SafeArchiveError, match="Invalid or corrupted ZIP"):
        verify_zip_archive(bad_zip)


def test_path_traversal_is_blocked(tmp_path: Path) -> None:
    evil_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../../escaped.txt", b"malicious")

    with pytest.raises(SafeArchiveError, match="Path traversal detected"):
        extract_zip_safely(evil_zip, tmp_path / "out")
