"""CLI tool to download required UniMoral experiment data from Google Drive into the workspace.

Expected to be run in a freshly cloned repository that is missing the large
data folders (such as ``computed_lens`` and ``data/experiments/UniMoral``).
Supports ``--dry-run`` to inspect which remote files are found and where each
file would be placed locally without downloading anything.
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
from collections.abc import Sequence
from pathlib import Path

# Default publicly shared Google Drive folder URL or folder ID.
# Accepts either a full URL ("https://drive.google.com/drive/folders/<ID>") or a bare "<ID>".
DEFAULT_SHARED_FOLDER = "https://drive.google.com/drive/folders/1dq-dCd_DuaqBlGbO8fngaYIL2diH-OMw?usp=drive_link"

# Default target directory is the repository root (current workspace).
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_TARGET_DIRECTORY = REPO_ROOT

# Map top-level folder names in the shared Google Drive folder to their
# destination paths relative to the workspace root. Any unmapped top-level
# item is placed directly under the target directory with its original name.
FOLDER_DESTINATIONS: dict[str, Path] = {
    "computed_lens": Path("computed_lens"),
    "experiments_UniMoral": Path("data/experiments/UniMoral"),
}


def _normalize_folder_url(folder_url_or_id: str) -> str:
    """Validate and normalize a bare Google Drive folder ID into a full URL."""
    cleaned = folder_url_or_id.strip()
    if not cleaned or "YOUR_FOLDER_ID_HERE" in cleaned:
        raise ValueError(
            "Please provide a valid Google Drive folder URL or ID via "
            "--shared-folder or update DEFAULT_SHARED_FOLDER."
        )
    if not cleaned.startswith(("http://", "https://")):
        return f"https://drive.google.com/drive/folders/{cleaned}"
    return cleaned


def _resolve_destination_path(rel_path: Path, workspace_root: Path) -> Path:
    """Resolve a remote file's relative path to its local destination in ``workspace_root``."""
    parts = rel_path.parts
    if parts and parts[0] in FOLDER_DESTINATIONS:
        return workspace_root / FOLDER_DESTINATIONS[parts[0]] / Path(*parts[1:])
    return workspace_root / rel_path


def _collect_existing_targets(
    planned_files: Sequence[tuple[Path, Path]], workspace_root: Path
) -> list[Path]:
    """Return any destination folders or files that already exist in ``workspace_root``."""
    existing: list[Path] = []
    seen: set[Path] = set()

    for rel_path, dest_file in planned_files:
        # Check mapped top-level folders (e.g. computed_lens, data/experiments/UniMoral)
        # as well as individual destination files.
        candidates = [dest_file]
        if rel_path.parts and rel_path.parts[0] in FOLDER_DESTINATIONS:
            candidates.insert(0, workspace_root / FOLDER_DESTINATIONS[rel_path.parts[0]])

        for candidate in candidates:
            if candidate not in seen and (candidate.exists() or candidate.is_symlink()):
                seen.add(candidate)
                existing.append(candidate)

    return existing


def list_gdrive_folder_files(
    folder_url_or_id: str = DEFAULT_SHARED_FOLDER,
    destination_dir: str | Path = DEFAULT_TARGET_DIRECTORY,
    quiet: bool = False,
    use_cookies: bool = False,
) -> list[tuple[Path, Path]]:
    """Query Google Drive without downloading and return ``(remote_rel_path, local_dest)`` pairs."""
    import gdown

    folder_url = _normalize_folder_url(folder_url_or_id)
    workspace_root = Path(destination_dir).expanduser().resolve()

    # skip_download=True fetches folder metadata from Google Drive without downloading files.
    remote_files = gdown.download_folder(
        url=folder_url,
        output=str(workspace_root),
        quiet=quiet,
        use_cookies=use_cookies,
        skip_download=True,
    )

    if not remote_files:
        raise RuntimeError(
            "No files were found. Verify the folder link is publicly shared "
            "('Anyone with the link can view') and not empty."
        )

    planned: list[tuple[Path, Path]] = []
    for entry in remote_files:
        rel_path = Path(entry.path) if hasattr(entry, "path") else Path(entry)
        dest_file = _resolve_destination_path(rel_path, workspace_root)
        planned.append((rel_path, dest_file))

    return planned


def download_and_move_gdrive_folder(
    folder_url_or_id: str = DEFAULT_SHARED_FOLDER,
    destination_dir: str | Path = DEFAULT_TARGET_DIRECTORY,
    quiet: bool = False,
    use_cookies: bool = False,
    dry_run: bool = False,
) -> Path:
    """Download a publicly shared Google Drive folder into ``destination_dir``.

    When ``dry_run=True``, prints all files found in the shared folder and where
    each would be downloaded without writing anything to disk.

    When ``dry_run=False``, stops immediately with ``FileExistsError`` if any
    target folder or file already exists in ``destination_dir``. Files are
    downloaded into a temporary workspace first to avoid partial writes if the
    transfer is interrupted.
    """
    import gdown

    folder_url = _normalize_folder_url(folder_url_or_id)
    workspace_root = Path(destination_dir).expanduser().resolve()

    # Inspect the remote folder first to preview paths (for dry-run) and to
    # detect pre-existing destinations before downloading large files.
    planned_files = list_gdrive_folder_files(
        folder_url_or_id=folder_url,
        destination_dir=workspace_root,
        quiet=quiet,
        use_cookies=use_cookies,
    )
    existing_targets = _collect_existing_targets(planned_files, workspace_root)

    if dry_run:
        print(f"[DRY RUN] Source folder: {folder_url}")
        print(f"[DRY RUN] Target workspace: {workspace_root}")
        print(f"[DRY RUN] Found {len(planned_files)} file(s):")
        for rel_path, dest_file in planned_files:
            status = " [ALREADY EXISTS]" if (dest_file.exists() or dest_file.is_symlink()) else ""
            print(f"  {rel_path} -> {dest_file}{status}")
        if existing_targets:
            print(
                "\n[DRY RUN] Warning: the following destination(s) already exist "
                "and would stop a real download:"
            )
            for path in existing_targets:
                print(f"  - {path}")
        return workspace_root

    # Stop immediately if any target destination already exists.
    if existing_targets:
        formatted = "\n  - ".join(str(p) for p in existing_targets)
        raise FileExistsError(
            "Destination already exists; stopping download:\n"
            f"  - {formatted}\n"
            "Remove the existing path(s) first or choose a different --target-dir."
        )

    # Download to a temporary workspace first to avoid partial writes.
    with tempfile.TemporaryDirectory() as tmp_dir:
        temp_download_target = Path(tmp_dir) / "downloaded_folder"

        if not quiet:
            print(f"Downloading folder from: {folder_url}")

        # gdown returns a list of downloaded file paths.
        downloaded = gdown.download_folder(
            url=folder_url,
            output=str(temp_download_target),
            quiet=quiet,
            use_cookies=use_cookies,
        )

        if not downloaded or not temp_download_target.exists():
            raise RuntimeError(
                "No files were downloaded. Verify the folder link is publicly shared "
                "('Anyone with the link can view') and not empty."
            )

        if not quiet:
            print(f"\nMoving contents into workspace: {workspace_root}")

        # Move each downloaded file to its mapped destination in the workspace.
        for downloaded_file in temp_download_target.rglob("*"):
            if downloaded_file.is_dir():
                continue
            rel_path = downloaded_file.relative_to(temp_download_target)
            dest_file = _resolve_destination_path(rel_path, workspace_root)
            if dest_file.exists() or dest_file.is_symlink():
                raise FileExistsError(f"Destination already exists: {dest_file}")

            dest_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(downloaded_file), str(dest_file))

    if not quiet:
        print("Download and migration complete.")
    return workspace_root


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for downloading a shared Google Drive folder."""
    parser = argparse.ArgumentParser(
        description=(
            "Download required UniMoral experiment data from a publicly shared "
            "Google Drive folder into the current workspace (stops if any "
            "destination already exists)."
        )
    )
    parser.add_argument(
        "--shared-folder",
        "--folder",
        dest="shared_folder",
        type=str,
        default=DEFAULT_SHARED_FOLDER,
        help=(
            "Publicly shared Google Drive folder URL or folder ID "
            f"(default: {DEFAULT_SHARED_FOLDER!r})."
        ),
    )
    parser.add_argument(
        "--target-dir",
        "-o",
        "--output",
        dest="target_dir",
        type=Path,
        default=DEFAULT_TARGET_DIRECTORY,
        help=(
            "Workspace root directory where downloaded folders will be placed "
            f"(default: {DEFAULT_TARGET_DIRECTORY})."
        ),
    )
    parser.add_argument(
        "--dry-run",
        "-n",
        action="store_true",
        default=False,
        help=(
            "List the files found in the shared Google Drive folder and where "
            "they would be downloaded without downloading anything."
        ),
    )
    parser.add_argument(
        "--quiet",
        "-q",
        action="store_true",
        default=False,
        help="Suppress download progress and status output (default: False).",
    )
    parser.add_argument(
        "--use-cookies",
        action="store_true",
        default=False,
        help="Use cached gdown cookies when accessing Google Drive (default: False).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> Path:
    """CLI entry point."""
    args = parse_args(argv)
    return download_and_move_gdrive_folder(
        folder_url_or_id=args.shared_folder,
        destination_dir=args.target_dir,
        quiet=args.quiet,
        use_cookies=args.use_cookies,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()
