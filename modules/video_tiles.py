"""Cut video frames into overlapping tiles and feather them back together.

The layout follows Ultimate SD Upscale: a grid of equal tiles, each cropped with extra
padding and clamped inside the frame. Blending keeps every pixel from its own tile and
crossfades linearly across a narrow band centred on each interior seam, so the padding
gives the model context without averaging two tiles over a wide area.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

ORIGIN_STEP = 16  # crop origins snap to this grid
SIZE_STEP = 32  # crop sizes round up to this (video VAEs and DiTs need multiples of 32)


@dataclass(frozen=True)
class TilePlan:
    width: int
    height: int
    grid: int
    tile_width: int
    tile_height: int
    crop_width: int
    crop_height: int
    xs: tuple[int, ...]
    ys: tuple[int, ...]

    @property
    def origins(self) -> list[tuple[int, int]]:
        """(x, y) of each crop, row by row."""
        return [(x, y) for y in self.ys for x in self.xs]


def _axis(size: int, grid: int, padding: int) -> tuple[int, int, tuple[int, ...]]:
    tile = size // grid
    crop = tile + padding * (2 if grid > 2 else 1)
    crop = min(-(-crop // SIZE_STEP) * SIZE_STEP, size)
    origins = tuple(
        min(max((i * tile - padding) // ORIGIN_STEP * ORIGIN_STEP, 0), size - crop)
        for i in range(grid)
    )
    return tile, crop, origins


def plan_tiles(width: int, height: int, grid: int, padding: int) -> TilePlan:
    if grid < 1:
        raise ValueError(f"grid must be at least 1, got {grid}")
    tile_w, crop_w, xs = _axis(width, grid, padding)
    tile_h, crop_h, ys = _axis(height, grid, padding)
    return TilePlan(width, height, grid, tile_w, tile_h, crop_w, crop_h, xs, ys)


def split(images: torch.Tensor, plan: TilePlan) -> list[torch.Tensor]:
    """Crops of (frames, height, width, channels) images, in plan order."""
    w, h = plan.crop_width, plan.crop_height
    return [images[:, y : y + h, x : x + w] for x, y in plan.origins]


def split_paired(paired: torch.Tensor, plan: TilePlan) -> list[torch.Tensor]:
    """The same regions cut from a video at another resolution (e.g. the source of an upscale)."""
    height, width = paired.shape[1:3]
    scale = width / plan.width
    exact = [plan.crop_width, plan.crop_height, *plan.xs, *plan.ys]
    if height / plan.height != scale or any((v * scale) % 1 for v in exact):
        raise ValueError(
            f"Paired video {width}x{height} does not map tiles of the {plan.width}x{plan.height} "
            "video onto whole pixels; its size must be the main size times 1/2, 1/4, 2, etc."
        )
    w, h = round(plan.crop_width * scale), round(plan.crop_height * scale)
    return [
        paired[:, round(y * scale) : round(y * scale) + h, round(x * scale) : round(x * scale) + w]
        for x, y in plan.origins
    ]


def _ramp(i: int, grid: int, tile: int, crop: int, origin: int, feather: int) -> torch.Tensor:
    """Tile i's weight along one axis: 1 on its own span, linear across `feather` px at interior seams."""
    pos = torch.arange(crop, dtype=torch.float64) + origin
    w = torch.ones(crop, dtype=torch.float64)
    if i > 0:
        w *= ((pos - (i * tile - feather / 2)) / feather).clamp(0, 1)
    if i < grid - 1:
        w *= (((i + 1) * tile + feather / 2 - pos) / feather).clamp(0, 1)
    return w.float()


def blend(tiles: list[torch.Tensor], plan: TilePlan, feather: int, chunk: int = 8) -> torch.Tensor:
    """Reassemble tiles from `split` (after processing) into full frames."""
    origins = plan.origins
    if len(tiles) != len(origins):
        raise ValueError(f"Expected {len(origins)} tiles for a {plan.grid}x{plan.grid} grid, got {len(tiles)}")
    size = (plan.crop_height, plan.crop_width)
    for k, tile in enumerate(tiles):
        if tuple(tile.shape[1:3]) != size:
            raise ValueError(f"Tile {k} is {tile.shape[2]}x{tile.shape[1]}, expected {size[1]}x{size[0]}")
    frames = min(t.shape[0] for t in tiles)
    if any(t.shape[0] != frames for t in tiles):
        raise ValueError(f"Tiles have different frame counts: {[t.shape[0] for t in tiles]}")
    if feather > min(plan.tile_width, plan.tile_height):
        raise ValueError(f"feather {feather} is wider than a tile")
    weights = []
    for k, (x, y) in enumerate(origins):
        iy, ix = divmod(k, plan.grid)
        wy = _ramp(iy, plan.grid, plan.tile_height, plan.crop_height, y, feather)
        wx = _ramp(ix, plan.grid, plan.tile_width, plan.crop_width, x, feather)
        weights.append((wy[:, None] * wx[None, :])[..., None])
    channels = tiles[0].shape[3]
    out = torch.zeros((frames, plan.height, plan.width, channels), dtype=torch.float32)
    h, w = size
    for start in range(0, frames, chunk):
        end = min(start + chunk, frames)
        for (x, y), weight, tile in zip(origins, weights, tiles):
            part = tile[start:end].to(device="cpu", dtype=torch.float32)
            out[start:end, y : y + h, x : x + w] += part * weight
    return out
