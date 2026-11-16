from __future__ import annotations

import math
import unittest

import torch

from nodes.stereographic import (
    inscribed_half,
    resample,
    tangent_fov,
    unwarp_grid,
    warp_grid,
)


def scene(x, y, z):
    """A smooth pattern on the sphere of view directions."""
    n = torch.sqrt(x * x + y * y + z * z)
    return 0.5 + 0.2 * torch.sin(4 * x / n) * torch.cos(3 * y / n) + 0.1 * (y / n)


def centres(size):
    u = (torch.arange(size, dtype=torch.float64) + 0.5) / size * 2 - 1
    return torch.meshgrid(u, u, indexing="ij")


def tangent_render(fov, size):
    v, u = centres(size)
    half = math.tan(math.radians(fov / 2))
    return scene(u * half, v * half, torch.ones_like(u))


def stereographic_render(half_width, size):
    v, u = centres(size)
    sx, sy = u * half_width, v * half_width
    r = torch.hypot(sx, sy)
    theta = 2 * torch.atan(r / 2)
    k = torch.where(r > 0, torch.sin(theta) / r.clamp_min(1e-12), 1.0)
    return scene(sx * k, sy * k, torch.cos(theta))


def as_images(values):
    return values.to(torch.float32)[None, :, :, None].repeat(1, 1, 1, 3)


class StereographicOutpaintTest(unittest.TestCase):
    def test_wide_layer_has_the_scale_of_a_tangent_outpaint(self):
        self.assertAlmostEqual(tangent_fov(76.0, 1152, 768), 99.052, places=3)

    def test_a_perfect_stereographic_outpaint_unwarps_to_the_true_wide_view(self):
        fov, canvas, source = 76.0, 288, 192
        # The outpaint pins the warped source in the centre of a canvas whose
        # bands continue the same scene in stereographic projection.
        warped = resample(as_images(tangent_render(fov, 512)), warp_grid(fov, source))
        band = stereographic_render(inscribed_half(fov) * canvas / source, canvas)
        canvas_images = as_images(band)
        o = (canvas - source) // 2
        canvas_images[:, o : o + source, o : o + source] = warped

        wide = resample(canvas_images, unwarp_grid(fov, canvas, source, canvas))

        truth = tangent_render(tangent_fov(fov, canvas, source), canvas)
        error = (wide[0, ..., 0].double() - truth).abs()[3:-3, 3:-3]
        self.assertLess(error.max().item(), 0.01)
        self.assertLess(error.mean().item(), 0.002)


if __name__ == "__main__":
    unittest.main()
