"""Tests for tools/download_data.py."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest

from tools.download_data import DEFAULT_SHARED_FOLDER, download_and_move_gdrive_folder

REQUIRED_PACKAGES = ("gdown",)


def test_required_packages_installed():
    """Verify all third-party packages needed by download_data.py are installed."""
    missing = []
    for pkg in REQUIRED_PACKAGES:
        try:
            importlib.import_module(pkg)
        except ModuleNotFoundError:
            missing.append(pkg)
    assert not missing, f"Missing required packages: {', '.join(missing)}"


def test_download_folder_from_scratch(tmp_path: Path):
    """Verify dry-run and full download of DEFAULT_SHARED_FOLDER into a fresh workspace."""
    workspace = tmp_path / "workspace"
    workspace.mkdir()

    # Dry-run should list remote files without creating anything on disk.
    download_and_move_gdrive_folder(
        folder_url_or_id=DEFAULT_SHARED_FOLDER,
        destination_dir=workspace,
        dry_run=True,
    )
    assert not any(workspace.iterdir()), "Dry-run should not write files to disk."

    # Real download should populate the fresh workspace.
    result = download_and_move_gdrive_folder(
        folder_url_or_id=DEFAULT_SHARED_FOLDER,
        destination_dir=workspace,
    )
    assert result == workspace.resolve()
    assert any(workspace.iterdir()), f"Expected downloaded files in {workspace}"

    # Running again when the destinations already exist must stop immediately.
    with pytest.raises(FileExistsError):
        download_and_move_gdrive_folder(
            folder_url_or_id=DEFAULT_SHARED_FOLDER,
            destination_dir=workspace,
        )
