from __future__ import annotations

import math
import unittest

import torch

from nodes.edge_warp import band_profile, coverage, resample, unwarp_grid

FOV = 76.0
T = math.tan(math.radians(FOV / 2))


def scene_at_angles(ax, ay):
    """A smooth pattern of per-axis view angles (radians)."""
    return 0.5 + 0.2 * torch.sin(9 * ax) * torch.cos(7 * ay) + 0.1 * ay


def centres(n):
    return (torch.arange(n, dtype=torch.float64) + 0.5) / n * 2 - 1


def tangent_render(scale, n):
    u = centres(n) * scale
    ay, ax = torch.meshgrid(torch.atan(u * T), torch.atan(u * T), indexing="ij")
    return scene_at_angles(ax, ay)


def canvas_render(canvas, source, strength):
    """What a perfect outpaint draws: the scene laid out in v (canvas) space."""
    v = centres(canvas) * canvas / source
    # invert v -> u numerically on a fine table
    u_table = torch.linspace(-6, 6, 200001, dtype=torch.float64)
    v_table = band_profile(u_table, FOV, strength)
    idx = torch.searchsorted(v_table, v.contiguous()).clamp(1, len(u_table) - 1)
    w = (v - v_table[idx - 1]) / (v_table[idx] - v_table[idx - 1])
    u = u_table[idx - 1] + w * (u_table[idx] - u_table[idx - 1])
    ay, ax = torch.meshgrid(torch.atan(u * T), torch.atan(u * T), indexing="ij")
    return scene_at_angles(ax, ay)


def eight_bit(x):
    return (x * 255).round().to(torch.uint8)


def images(values):
    return values.to(torch.float32)[None, :, :, None].repeat(1, 1, 1, 3)


class EqualAngleUnwarpTest(unittest.TestCase):
    def test_profile_is_identity_on_the_source_and_c1_at_its_edge(self):
        u = torch.tensor([-1.0, -0.4, 0.0, 0.7, 1.0], dtype=torch.float64)
        self.assertTrue(torch.allclose(band_profile(u, FOV, 1.0), u))
        e = 1e-6
        edge = torch.tensor([1 - e, 1 + e], dtype=torch.float64)
        lo, hi = band_profile(edge, FOV, 1.0)
        self.assertAlmostEqual(((hi - lo) / (2 * e)).item(), 1.0, places=4)

    def test_99_degree_layer_needs_less_canvas(self):
        v = band_profile(torch.tensor([1.5], dtype=torch.float64), FOV, 1.0).item()
        self.assertAlmostEqual(v, 1.4147, places=3)
        reach = coverage(1152, 768, 0, FOV, 1.0)
        self.assertGreater(reach["left"], 1.6)
        self.assertEqual(reach["top"], reach["bottom"])

    def test_source_square_passes_through_unchanged(self):
        canvas = torch.randint(0, 256, (1, 288, 288, 3)).float() / 255
        out = resample(canvas, unwarp_grid(288, 192, 0, 1.5, 288, FOV, 1.0))
        inner = slice(48 + 3, 240 - 3)
        # 8-bit identical: the source survives the unwarp exactly.
        self.assertTrue(
            torch.equal(
                eight_bit(out)[0, inner, inner], eight_bit(canvas)[0, inner, inner]
            )
        )

    def test_perfect_outpaint_unwarps_to_the_true_tangent_view(self):
        for strength in (1.0, 0.5):
            canvas = images(canvas_render(288, 192, strength))
            out = resample(canvas, unwarp_grid(288, 192, 0, 1.5, 288, FOV, strength))
            truth = tangent_render(1.5, 288)
            error = (out[0, ..., 0].double() - truth).abs()[3:-3, 3:-3]
            self.assertLess(error.max().item(), 0.01, strength)

    def test_strength_zero_is_the_flat_outpaint(self):
        canvas = torch.randint(0, 256, (1, 288, 288, 3)).float() / 255
        out = resample(canvas, unwarp_grid(288, 192, 0, 1.5, 288, FOV, 0.0))
        self.assertTrue(torch.equal(eight_bit(out), eight_bit(canvas)))

    def test_offset_source_moves_with_its_canvas_position(self):
        canvas = torch.zeros(1, 288, 288, 3)
        canvas[:, 48 - 32 : 240 - 32, 48:240] = 1.0  # source shifted 32 px up
        out = resample(canvas, unwarp_grid(288, 192, -32, 1.5, 288, FOV, 1.0))
        self.assertGreater(out[0, 60:228, 60:228].min().item(), 0.99)
        reach = coverage(288, 192, -32, FOV, 1.0)
        self.assertLess(reach["top"], reach["bottom"])


if __name__ == "__main__":
    unittest.main()
