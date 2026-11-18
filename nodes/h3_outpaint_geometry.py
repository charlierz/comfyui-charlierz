"""Explicit square-canvas geometry for H3 four-sided outpainting.

The source is shrunk to ``source_size`` and centred on a ``canvas_size``
square. Pure Python so it can be tested without ComfyUI.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import asdict, dataclass

CANVAS_MULTIPLE = 32  # H3 canvas sides
LATENT_MULTIPLE = 16  # H3 VAE spatial stride
SOURCE_HALF_FOV_DEGREES = 38.0  # the 76 degree Tangent Master


@dataclass(frozen=True)
class OutpaintGeometry:
    canvas: int
    source: int
    band: int  # pixels on every side
    scale: float  # canvas / source
    fov_degrees: float  # full FOV of the canvas when the source spans 76 degrees
    filter: str

    def as_dict(self) -> dict:
        return asdict(self)


def outpaint_geometry(
    canvas: int, source: int, filter: str = "lanczos"
) -> OutpaintGeometry:
    if canvas % CANVAS_MULTIPLE:
        raise ValueError(
            f"canvas_size {canvas} must be a multiple of {CANVAS_MULTIPLE}"
        )
    if source % LATENT_MULTIPLE:
        raise ValueError(
            f"source_size {source} must be a multiple of {LATENT_MULTIPLE}"
        )
    if not 0 < source < canvas:
        raise ValueError(
            f"source_size {source} must be positive and smaller than canvas_size {canvas}"
        )
    band2 = canvas - source
    if band2 % (2 * LATENT_MULTIPLE):
        raise ValueError(
            f"canvas_size - source_size = {band2} must split into two bands of a multiple of {LATENT_MULTIPLE} px"
        )
    band = band2 // 2
    if band < 2 * LATENT_MULTIPLE:
        raise ValueError(f"band {band} px is narrower than two latent rows")
    scale = canvas / source
    fov = 2 * math.degrees(
        math.atan(scale * math.tan(math.radians(SOURCE_HALF_FOV_DEGREES)))
    )
    return OutpaintGeometry(canvas, source, band, scale, fov, filter)


def vertical_bands(band: int, offset_y: int) -> tuple[int, int]:
    """Top and bottom bands when the source sits ``offset_y`` px below centre
    (negative: above). Both stay multiples of the latent stride and at least
    two latent rows."""
    if offset_y % LATENT_MULTIPLE:
        raise ValueError(
            f"source_offset_y {offset_y} must be a multiple of {LATENT_MULTIPLE}"
        )
    top, bottom = band + offset_y, band - offset_y
    if min(top, bottom) < 2 * LATENT_MULTIPLE:
        raise ValueError(
            f"source_offset_y {offset_y} leaves a band of {min(top, bottom)} px, narrower than two latent rows"
        )
    return top, bottom


def keyframe_region(
    band_tokens: int, source_tokens: int, latent_tokens: int
) -> tuple[int, int, int]:
    """Positioned keyframe crop along one axis, mirroring the upstream sampler.

    Returns (offset_in_canvas, start_in_source, stop_in_source) in latent rows.
    The band-facing edge row stays free (upstream ``_pinned_span``) and the
    keyframe covers the 2x2-patch aligned interior of the pinned rows.
    """
    start = band_tokens + (band_tokens > 0)
    stop = band_tokens + source_tokens - (band_tokens + source_tokens < latent_tokens)
    key_start = (start + 1) // 2 * 2 - band_tokens
    key_stop = stop // 2 * 2 - band_tokens
    return band_tokens + key_start, key_start, key_stop


def window_stride(window: int, overlap: int) -> int:
    """Frames between window starts for a given overlap.

    Windows start on 17-frame chunks and H3 lengths are 17k + 5, so the
    overlap must be 17j + 5 (22 reproduces upstream's 34-frame stride at 56).
    """
    if overlap % 17 != 5:
        raise ValueError(
            f"window_overlap_frames {overlap} must be 17k + 5 (5, 22, 39, ...)"
        )
    if not 0 < overlap < window:
        raise ValueError(
            f"window_overlap_frames {overlap} must be below the window ({window})"
        )
    return window - overlap


def pad_frames(frames, aligned_count: int):
    """Repeat the last frame up to the H3 aligned count; the output is trimmed back later."""
    import torch

    count = frames.shape[0]
    if aligned_count < count:
        raise ValueError(
            f"aligned count {aligned_count} is below the frame count {count}"
        )
    out = torch.empty((aligned_count, *frames.shape[1:]), dtype=frames.dtype)
    out[:count] = frames
    out[count:] = frames[-1]
    return out


@contextmanager
def without_reencode(core):
    """Skip the per-window VAE round trip in ``core._sample_sliding_latent``.

    Upstream re-encodes each window's generated tokens so drift off the
    encoder manifold doesn't compound into the next window. A refine pass
    starts from an already decoded-quality latent at partial denoise, so the
    round trip may be unnecessary there; this lets the caller test that
    without editing the verbatim core. Restores the original on exit.
    """
    original = core._reencode_generated
    core._reencode_generated = lambda video_vae, sampled_video, window_video_mask: (
        sampled_video
    )
    try:
        yield
    finally:
        core._reencode_generated = original
