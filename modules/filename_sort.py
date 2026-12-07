"""Sort ComfyUI's model and LoRA lists like a file manager: ignoring case, with numbers in numeric order.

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


def natural_key(name: str) -> tuple[list[str | int], str]:
    """Sort key: text chunks compared without case, digit runs compared as numbers, the name breaking ties."""
    # re.split with a capture group alternates text and digits, starting with text, so chunk types line up.
    chunks: list[str | int] = [
        int(chunk) if i % 2 else chunk.casefold()
        for i, chunk in enumerate(_DIGITS.split(name))
    ]
    return chunks, name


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
