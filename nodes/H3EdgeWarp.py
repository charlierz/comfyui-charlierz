"""Unwarp an equal-angle-band outpaint canvas to a tangent wide layer.

Wire H3 Outpaint Refine (``wide_layer``) -> H3 Equal-Angle Unwarp -> Save. The
outpaint itself is unchanged: the source square is not warped. Use the same
canvas_size and source_size as the outpaint nodes; ``scale`` is the wide
layer's tangent extent relative to the source (3/2 gives 99.05 degrees for a
76 degree source) and must not exceed the ``coverage`` the canvas reaches.
"""

from __future__ import annotations

import json

from .edge_warp import coverage, resample, unwarp_grid


class H3EqualAngleUnwarp:
    CATEGORY = "charlierz/h3"
    FUNCTION = "unwarp"
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("images", "coverage")
    DESCRIPTION = "Canvas with equal-angle bands around an untouched source -> tangent wide layer."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "canvas_size": (
                    "INT",
                    {"default": 1152, "min": 64, "max": 4096, "step": 32},
                ),
                "source_size": (
                    "INT",
                    {"default": 768, "min": 32, "max": 4096, "step": 16},
                ),
                "scale": (
                    "FLOAT",
                    {"default": 1.5, "min": 1.0, "max": 8.0, "step": 0.001},
                ),
                "output_size": (
                    "INT",
                    {"default": 1280, "min": 64, "max": 8192, "step": 16},
                ),
                "strength": (
                    "FLOAT",
                    {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05},
                ),
                "source_fov": (
                    "FLOAT",
                    {"default": 76.0, "min": 10.0, "max": 150.0, "step": 0.1},
                ),
                "source_offset_y": (
                    "INT",
                    {"default": 0, "min": -2048, "max": 2048, "step": 16},
                ),
            }
        }

    def unwarp(
        self,
        images,
        canvas_size,
        source_size,
        scale,
        output_size,
        strength,
        source_fov,
        source_offset_y,
    ):
        if images.shape[1] != canvas_size or images.shape[2] != canvas_size:
            raise ValueError(
                f"expected {canvas_size}^2 canvas frames, got {tuple(images.shape[1:3])}"
            )
        reach = coverage(
            canvas_size, source_size, source_offset_y, source_fov, strength
        )
        if scale > max(reach.values()) + 1e-6:
            raise ValueError(f"scale {scale} exceeds the canvas coverage {reach}")
        grid = unwarp_grid(
            canvas_size,
            source_size,
            source_offset_y,
            scale,
            output_size,
            source_fov,
            strength,
        )
        return (
            resample(images, grid),
            json.dumps({k: round(v, 4) for k, v in reach.items()}),
        )


NODE_CLASS_MAPPINGS = {"H3EqualAngleUnwarp": H3EqualAngleUnwarp}
NODE_DISPLAY_NAME_MAPPINGS = {"H3EqualAngleUnwarp": "H3 Equal-Angle Unwarp"}
