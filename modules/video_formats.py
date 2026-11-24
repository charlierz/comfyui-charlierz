"""Ship extra VideoHelperSuite save formats from this package's `video_formats/` folder.

VideoHelperSuite lists the files registered under the `VHS_video_formats` folder name next to its own,
named with their extension: `video_formats/ffv1-bt709-mkv.json` is the format `video/ffv1-bt709-mkv.json`.
"""

from __future__ import annotations

from pathlib import Path

FOLDER_NAME = "VHS_video_formats"
FORMATS_DIR = Path(__file__).resolve().parents[1] / "video_formats"


def register_video_formats(folders: dict | None = None) -> None:
    """Add FORMATS_DIR to the formats folder, whether or not VideoHelperSuite has registered it yet."""
    if folders is None:
        import folder_paths

        folders = folder_paths.folder_names_and_paths
    paths, extensions = folders.get(FOLDER_NAME, ([], set()))
    if str(FORMATS_DIR) not in paths:
        # VideoHelperSuite registers an immutable empty tuple, so rebuild the entry.
        folders[FOLDER_NAME] = ([*paths, str(FORMATS_DIR)], {*extensions, ".json"})
