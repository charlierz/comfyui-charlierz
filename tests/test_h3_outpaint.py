from __future__ import annotations

import ast
import math
import pathlib
import unittest

import torch

from nodes.h3_outpaint_geometry import (
    keyframe_region,
    outpaint_geometry,
    pad_frames,
    vertical_bands,
    window_stride,
)

CORE = pathlib.Path(__file__).resolve().parents[1] / "nodes" / "h3_outpaint_core.py"


def _core_functions(*names):
    """The exact upstream helpers, without importing ComfyUI."""
    tree = ast.parse(CORE.read_text())
    selected = [
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names
    ]
    namespace = {"torch": torch, "CONTEXT_FRAMES": 17, "WINDOW_STRIDE_FRAMES": 34}
    exec(compile(ast.Module(selected, []), str(CORE), "exec"), namespace)  # noqa: S102 - repository source
    return [namespace[n] for n in names]


class GeometryTests(unittest.TestCase):
    def test_starting_geometry(self):
        g = outpaint_geometry(1152, 768)
        self.assertEqual(g.band, 192)
        self.assertAlmostEqual(g.scale, 1.5)
        self.assertAlmostEqual(g.fov_degrees, 99.1, places=1)

    def test_fov_matches_tangent_scaling(self):
        g = outpaint_geometry(1280, 640)
        expected = 2 * math.degrees(math.atan(2 * math.tan(math.radians(38))))
        self.assertAlmostEqual(g.fov_degrees, expected)

    def test_rejects_off_grid_sizes(self):
        for canvas, source, message in [
            (1150, 768, "multiple of 32"),
            (1152, 760, "multiple of 16"),
            (
                1152,
                752,
                "two bands",
            ),  # 400 px total: 200 per band is not a multiple of 16
            (1152, 1152, "smaller"),
            (1152, 1120, "narrower"),
        ]:
            with self.subTest(canvas=canvas, source=source):
                with self.assertRaisesRegex(ValueError, message):
                    outpaint_geometry(canvas, source)


class MaskAndKeyframeTests(unittest.TestCase):
    def test_four_sided_mask_pins_interior_and_frees_edge_rows(self):
        (mask_fn,) = _core_functions("_pinned_span", "_spatial_generation_mask")[1:]
        g = outpaint_geometry(1152, 768)
        latent = g.canvas // 16  # 72
        mask = mask_fn(latent, latent, g.source, g.source, g.band, g.band, "cpu")[0, 0]
        band_tokens = g.band // 16  # 12
        source_tokens = g.source // 16  # 48
        pinned = (mask == 0).nonzero()
        # Source occupies rows/cols 12..59; the band-facing edge row on each side stays free.
        self.assertEqual(pinned[:, 0].min().item(), band_tokens + 1)
        self.assertEqual(pinned[:, 0].max().item(), band_tokens + source_tokens - 2)
        self.assertEqual(pinned[:, 1].min().item(), band_tokens + 1)
        self.assertEqual(pinned[:, 1].max().item(), band_tokens + source_tokens - 2)
        self.assertTrue(bool((mask[:band_tokens] == 1).all()))
        self.assertTrue(bool((mask[:, -band_tokens:] == 1).all()))
        self.assertEqual(int((mask == 0).sum()), (source_tokens - 2) ** 2)

    def test_keyframe_is_patch_aligned_inside_pinned_rows(self):
        offset, start, stop = keyframe_region(12, 48, 72)
        self.assertEqual((offset, start, stop), (14, 2, 46))
        self.assertEqual(offset % 2, 0)
        self.assertEqual((stop - start) % 2, 0)
        # 1280 canvas, 960 source: 10-token bands
        self.assertEqual(keyframe_region(10, 60, 80), (12, 2, 58))


class AsymmetricPlacementTests(unittest.TestCase):
    def test_offset_moves_the_pinned_source_down_without_resizing_it(self):
        (mask_fn,) = _core_functions("_pinned_span", "_spatial_generation_mask")[1:]
        g = outpaint_geometry(1152, 768)
        top, bottom = vertical_bands(g.band, -96)  # source raised: small top band
        self.assertEqual((top, bottom), (96, 288))
        self.assertEqual(top + bottom + g.source, g.canvas)
        mask = mask_fn(72, 72, g.source, g.source, g.band, top, "cpu")[0, 0]
        rows = (mask == 0).nonzero()[:, 0]
        self.assertEqual(rows.min().item(), top // 16 + 1)
        self.assertEqual(rows.max().item(), top // 16 + 48 - 2)
        self.assertEqual(int((mask == 0).sum()), 46**2)

    def test_offsets_off_the_latent_grid_or_eating_a_band_are_rejected(self):
        with self.assertRaises(ValueError):
            vertical_bands(192, 8)
        with self.assertRaises(ValueError):
            vertical_bands(192, -176)
        self.assertEqual(vertical_bands(192, 0), (192, 192))


class WindowTests(unittest.TestCase):
    def test_default_overlap_reproduces_upstream_windows(self):
        (starts,) = _core_functions("_global_window_starts")
        self.assertEqual(window_stride(56, 22), 34)
        self.assertEqual(starts(277, 56), starts(277, 56, window_stride(56, 22)))
        self.assertEqual(starts(277, 56), [0, 34, 68, 102, 136, 170, 204, 221])

    def test_larger_windows_cover_the_clip_in_fewer_windows(self):
        (starts,) = _core_functions("_global_window_starts")
        windows = starts(277, 107, window_stride(107, 22))
        self.assertEqual(windows, [0, 85, 170])
        # every frame is covered and consecutive windows overlap by at least 22 frames
        for a, b in zip(windows, windows[1:]):
            self.assertGreaterEqual(a + 107 - b, 22)
        self.assertEqual(windows[-1] + 107, 277)

    def test_rejects_overlaps_off_the_chunk_grid(self):
        for window, overlap in [(56, 20), (56, 56), (56, 73)]:
            with self.subTest(window=window, overlap=overlap):
                with self.assertRaises(ValueError):
                    window_stride(window, overlap)


class PaddingTests(unittest.TestCase):
    def test_pads_with_last_frame_and_keeps_originals(self):
        frames = (
            torch.arange(6, dtype=torch.uint8)
            .view(6, 1, 1, 1)
            .expand(6, 2, 2, 3)
            .clone()
        )
        padded = pad_frames(frames, 22)
        self.assertEqual(padded.shape[0], 22)
        self.assertTrue(torch.equal(padded[:6], frames))
        self.assertTrue(bool((padded[6:] == 5).all()))

    def test_rejects_shrinking(self):
        with self.assertRaises(ValueError):
            pad_frames(torch.zeros(10, 1, 1, 3), 5)


if __name__ == "__main__":
    unittest.main()


class RefineInitTests(unittest.TestCase):
    def test_upscaled_latent_fills_free_tokens_and_source_stays_pinned(self):
        from nodes.H3Outpaint import fill_masked

        (mask_fn,) = _core_functions("_pinned_span", "_spatial_generation_mask")[1:]
        # canvas 1152, source 768: 72x72 tokens, source spans 12..60
        mask = (
            mask_fn(72, 72, 768, 768, 192, 192, "cpu")
            .unsqueeze(2)
            .expand(1, 1, 3, 72, 72)
        )
        source = torch.zeros(1, 24, 3, 72, 72)
        source[..., 12:60, 12:60] = 5.0
        upscaled = torch.full((1, 24, 3, 72, 72), -1.0, dtype=torch.bfloat16)
        out = fill_masked(source, mask, upscaled)
        self.assertEqual(out.dtype, torch.float32)
        self.assertTrue(
            torch.all(out[..., 13:59, 13:59] == 5.0)
        )  # pinned interior keeps the full-res source
        self.assertTrue(
            torch.all(out[..., :12, :] == -1.0)
        )  # bands take the upscaled stage 1
        self.assertTrue(torch.all(out[..., 12, 12:60] == -1.0))  # free edge row too

    def test_rejects_latent_not_upscaled_to_canvas(self):
        from nodes.H3Outpaint import fill_masked

        with self.assertRaises(ValueError):
            fill_masked(
                torch.zeros(1, 24, 3, 72, 72),
                torch.ones(1, 1, 3, 72, 72),
                torch.zeros(1, 24, 3, 48, 48),
            )
