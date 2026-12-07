"""Sort ComfyUI's model and LoRA lists like a file manager: folders first, ignoring case, numbers by value.

ComfyUI sorts these lists with plain `sorted()`, which puts every uppercase name before any lowercase one
and `v10` before `v2`. Every list passes through `folder_paths.get_filename_list_`, so wrapping it reorders
all model dropdowns.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from types import ModuleType
from typing import Any

_DIGITS = re.compile(r"(\d+)")
_SEPARATORS = re.compile(r"[/\\]")


def _part_key(part: str) -> list[str | int]:
    # re.split with a capture group alternates text and digits, starting with text, so chunk types line up.
    return [
        int(chunk) if i % 2 else chunk.casefold()
        for i, chunk in enumerate(_DIGITS.split(part))
    ]


def natural_key(name: str) -> tuple[list[tuple[bool, list[str | int]]], str]:
    """Sort key for a relative path: at each level folders come before files, text is compared without
    case and digit runs as numbers. The name itself breaks ties."""
    *folders, file = _SEPARATORS.split(name)
    parts = [(False, _part_key(folder)) for folder in folders]
    parts.append((True, _part_key(file)))
    return parts, name


def install_natural_sort(module: ModuleType | None = None) -> None:
    """Wrap `get_filename_list_` in `module` (default `folder_paths`) so its lists use `natural_key`."""
    if module is None:
        import folder_paths

        module = folder_paths
    original: Callable[[str], tuple[list[str], Any, Any]] = module.get_filename_list_
    if getattr(original, "_natural_sort", False):
        return

    def get_filename_list_(folder_name: str) -> tuple[list[str], Any, Any]:
        names, folders, timestamp = original(folder_name)
        return sorted(names, key=natural_key), folders, timestamp

    get_filename_list_._natural_sort = True  # pyright: ignore[reportFunctionMemberAccess]
    module.get_filename_list_ = get_filename_list_
    # Drop lists cached before the wrap so they are rebuilt in the new order.
    getattr(module, "filename_list_cache", {}).clear()
