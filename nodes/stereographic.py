"""Tangent <-> stereographic warps for outpainting in stereographic space.

A tangent (rectilinear) wide layer shrinks content towards its edges once a
fisheye renderer projects it: H3 continues limbs at the centre's pixel scale,
so outpainted hands come out small. Stereographic projection is conformal and
nearly equal-angle, so H3 drawing at constant pixel scale means roughly
constant size per degree. Warp the tangent source into stereographic space,
outpaint there, and unwarp the result to a tangent wide layer.

Stereographic radius r = 2 f tan(theta / 2), with f = 1. The warped source is
the largest square inscribed in the tangent square's stereographic image
(half-width ``inscribed_half``); its corners touch the tangent corners and its
edges lie inside the tangent edges.
"""

from __future__ import annotations

import math

import torch


def inscribed_half(source_fov: float) -> float:
    """Per-axis stereographic coordinate of the tangent square's corner."""
    corner = math.atan(math.sqrt(2) * math.tan(math.radians(source_fov / 2)))
    return 2 * math.tan(corner / 2) / math.sqrt(2)


def tangent_fov(source_fov: float, canvas: int, source: int) -> float:
    """Tangent FOV of the unwarped wide layer: ``canvas / source`` times the
    source's tangent extent, the same scale as a tangent outpaint."""
    half = canvas / source * math.tan(math.radians(source_fov / 2))
    return 2 * math.degrees(math.atan(half))


def _centres(size: int) -> torch.Tensor:
    return (torch.arange(size, dtype=torch.float64) + 0.5) / size * 2 - 1


def _radial(size: int, map_radius) -> torch.Tensor:
    """Sampling grid [size, size, 2] for a radial map from output to input
    radius, both in normalised [-1, 1] coordinates."""
    u = _centres(size)
    y, x = torch.meshgrid(u, u, indexing="ij")
    r = torch.hypot(x, y)
    ratio = map_radius(r)
    return torch.stack([x * ratio, y * ratio], dim=-1).to(torch.float32)


def warp_grid(source_fov: float, size: int) -> torch.Tensor:
    """Output: the inscribed stereographic square. Input: the tangent source."""
    q = inscribed_half(source_fov)
    half = math.tan(math.radians(source_fov / 2))

    def ratio(r):
        s = r * q
        theta = 2 * torch.atan(s / 2)
        return torch.where(s > 0, torch.tan(theta) / s.clamp_min(1e-12), 1.0) * q / half

    return _radial(size, ratio)


def unwarp_grid(source_fov: float, canvas: int, source: int, size: int) -> torch.Tensor:
    """Output: the tangent wide layer. Input: the stereographic canvas whose
    centred ``source`` px hold the warped source."""
    canvas_half = inscribed_half(source_fov) * canvas / source
    half = math.tan(math.radians(tangent_fov(source_fov, canvas, source) / 2))

    def ratio(r):
        t = r * half
        s = 2 * torch.tan(torch.atan(t) / 2)
        return torch.where(t > 0, s / t.clamp_min(1e-12), 1.0) * half / canvas_half

    return _radial(size, ratio)


def resample(images: torch.Tensor, grid: torch.Tensor, chunk: int = 8) -> torch.Tensor:
    """Bicubic resampling of [N, H, W, C] images in [0, 1]; outside is black."""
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
            padding_mode="zeros",
            align_corners=False,
        )
        out[start : start + batch.shape[0]] = (
            warped.clamp(0, 1).movedim(1, -1).to(out.dtype).cpu()
        )
    return out
