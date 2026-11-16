"""Equal-angle bands around an untouched source square.

H3 outpaints a canvas whose centre is the unchanged tangent source. The bands
are read as per-axis equal-angle space: identity on the source square, and
outside it each axis advances at constant angle per pixel, C1 at the edge.
Unwarping that canvas gives a tangent wide layer whose centre and seams equal a
flat outpaint, while limbs H3 continues at constant pixel scale keep their
angular size towards the edge.

Per axis, with u the tangent coordinate normalised so the source edge is |u| = 1
and t = tan(source_fov / 2), the canvas coordinate (source half-width = 1) is

    v(u) = u                                            |u| <= 1
    v(u) = sign(u) (1 + (1 + t^2) / t (atan(|u| t) - atan t))   |u| > 1

``strength`` blends linearly between flat (0) and equal-angle (1); both
profiles have slope 1 at the edge, so every blend stays C1.
"""

from __future__ import annotations

import math

import torch


def band_profile(u: torch.Tensor, source_fov: float, strength: float) -> torch.Tensor:
    t = math.tan(math.radians(source_fov / 2))
    a = u.abs()
    outside = 1 + (1 + t * t) / t * (torch.atan(a * t) - math.atan(t))
    equal = torch.where(a > 1, outside, a)
    return torch.sign(u) * ((1 - strength) * a + strength * equal)


def band_extent(v: float, source_fov: float, strength: float) -> float:
    """Inverse of ``band_profile`` for a canvas extent ``v >= 1`` (bisection)."""
    lo, hi = 1.0, 50.0
    for _ in range(100):
        mid = (lo + hi) / 2
        got = band_profile(
            torch.tensor([mid], dtype=torch.float64), source_fov, strength
        )
        lo, hi = (mid, hi) if got.item() < v else (lo, mid)
    return lo


def unwarp_grid(
    canvas: int,
    source: int,
    source_offset_y: int,
    scale: float,
    size: int,
    source_fov: float,
    strength: float,
) -> torch.Tensor:
    """Sampling grid [size, size, 2]: output is a tangent square spanning
    ``scale`` times the source's tangent half-width on every side, centred on
    the source; input is the canvas with the source centred horizontally and
    shifted ``source_offset_y`` px down."""
    centres = ((torch.arange(size, dtype=torch.float64) + 0.5) / size * 2 - 1) * scale
    v = band_profile(centres, source_fov, strength)
    half = source / 2
    x = (canvas / 2 + v * half) / canvas * 2 - 1
    y = (canvas / 2 + source_offset_y + v * half) / canvas * 2 - 1
    gy, gx = torch.meshgrid(y, x, indexing="ij")
    return torch.stack([gx, gy], dim=-1).to(torch.float32)


def coverage(
    canvas: int, source: int, source_offset_y: int, source_fov: float, strength: float
) -> dict[str, float]:
    """Tangent half-extent (source half-width = 1) the canvas reaches per side."""
    half = source / 2
    bands = {
        "left": canvas / 2,
        "right": canvas / 2,
        "top": canvas / 2 + source_offset_y,
        "bottom": canvas / 2 - source_offset_y,
    }
    return {k: band_extent(b / half, source_fov, strength) for k, b in bands.items()}


def resample(images: torch.Tensor, grid: torch.Tensor, chunk: int = 8) -> torch.Tensor:
    """Bicubic resampling of [N, H, W, C] images in [0, 1]; outside the canvas
    repeats its border (only where a side was not outpainted that far)."""
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    size = grid.shape[0]
    out = torch.empty(
        (images.shape[0], size, size, images.shape[-1]), dtype=images.dtype
    )
    g = grid.to(device).unsqueeze(0)
    for start in range(0, images.shape[0], chunk):
        batch = images[start : start + chunk].to(device, torch.float32).movedim(-1, 1)
        warped = torch.nn.functional.grid_sample(
            batch,
            g.expand(batch.shape[0], -1, -1, -1),
            mode="bicubic",
            padding_mode="border",
            align_corners=False,
        )
        out[start : start + batch.shape[0]] = (
            warped.clamp(0, 1).movedim(1, -1).to(out.dtype).cpu()
        )
    return out
