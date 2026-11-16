"""Warp nodes around H3 outpainting: tangent source -> stereographic -> tangent wide layer.

Wire Load Video -> H3 Stereographic Warp -> H3 Four-Side Outpaint / H3
Outpaint Refine (``images``), and the refined frames -> H3 Stereographic
Unwarp -> Save. Use the same canvas_size and source_size on the unwarp node as
on the outpaint nodes; the result is a tangent wide layer with the scale of a
tangent outpaint (``canvas_size / source_size``).
"""

from __future__ import annotations

from .stereographic import resample, tangent_fov, unwarp_grid, warp_grid


class H3StereographicWarp:
    CATEGORY = "charlierz/h3"
    FUNCTION = "warp"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    DESCRIPTION = (
        "Tangent source frames -> the square inscribed in their stereographic image."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "source_fov": (
                    "FLOAT",
                    {"default": 76.0, "min": 10.0, "max": 150.0, "step": 0.1},
                ),
                "size": ("INT", {"default": 1024, "min": 64, "max": 4096, "step": 16}),
            }
        }

    def warp(self, images, source_fov, size):
        if images.shape[1] != images.shape[2]:
            raise ValueError("H3 Stereographic Warp needs square frames")
        return (resample(images, warp_grid(source_fov, size)),)


class H3StereographicUnwarp:
    CATEGORY = "charlierz/h3"
    FUNCTION = "unwarp"
    RETURN_TYPES = ("IMAGE", "FLOAT")
    RETURN_NAMES = ("images", "tangent_fov")
    DESCRIPTION = "Stereographic outpaint canvas -> tangent wide layer at canvas_size / source_size scale."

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
                "source_fov": (
                    "FLOAT",
                    {"default": 76.0, "min": 10.0, "max": 150.0, "step": 0.1},
                ),
            }
        }

    def unwarp(self, images, canvas_size, source_size, source_fov):
        if images.shape[1] != images.shape[2]:
            raise ValueError("H3 Stereographic Unwarp needs square frames")
        size = images.shape[1]
        grid = unwarp_grid(source_fov, canvas_size, source_size, size)
        return (
            resample(images, grid),
            tangent_fov(source_fov, canvas_size, source_size),
        )


NODE_CLASS_MAPPINGS = {
    "H3StereographicWarp": H3StereographicWarp,
    "H3StereographicUnwarp": H3StereographicUnwarp,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "H3StereographicWarp": "H3 Stereographic Warp",
    "H3StereographicUnwarp": "H3 Stereographic Unwarp",
}
