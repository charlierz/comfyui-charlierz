from __future__ import annotations

import unittest

import torch

from nodes.H3Outpaint import reference_size, window_pictures, with_references


class ReferenceSizeTest(unittest.TestCase):
    def test_large_reference_shrinks_to_the_canvas_area_on_the_grid(self):
        self.assertEqual(reference_size(1536, 1536, 640), (640, 640))
        w, h = reference_size(2048, 1024, 640)
        self.assertEqual((w % 32, h % 32), (0, 0))
        self.assertAlmostEqual(w / h, 2.0, delta=0.1)
        self.assertLessEqual(w * h, 640 * 640 * 1.1)

    def test_small_reference_is_never_upscaled(self):
        self.assertEqual(reference_size(512, 384, 1280), (512, 384))


class WindowPicturesTest(unittest.TestCase):
    frame, sheet, legs = object(), object(), object()

    def test_window_frame_stays_picture_one_with_references_after(self):
        self.assertEqual(
            window_pictures(self.frame, [self.sheet, self.legs], "after_window_frame"),
            [self.frame, self.sheet, self.legs],
        )

    def test_references_only_hides_the_window_frame(self):
        self.assertEqual(
            window_pictures(self.frame, [self.sheet], "references_only"), [self.sheet]
        )

    def test_without_references_both_modes_keep_plain_fl2va(self):
        for mode in ("after_window_frame", "references_only"):
            self.assertEqual(window_pictures(self.frame, [], mode), [self.frame])

    def test_unknown_mode_is_rejected(self):
        with self.assertRaises(ValueError):
            window_pictures(self.frame, [self.sheet], "first")


class WithReferencesTest(unittest.TestCase):
    def test_blocks_ride_on_every_entry_without_touching_the_input(self):
        cond = [[torch.zeros(1), {"pooled": 1}], [torch.ones(1), {}]]
        blocks = [{"kind": "image", "latent": torch.zeros(1)}]
        out = with_references(cond, blocks)
        self.assertEqual([c[1]["minimax_refs"] for c in out], [blocks, blocks])
        self.assertEqual(out[0][1]["pooled"], 1)
        self.assertNotIn("minimax_refs", cond[0][1])

    def test_no_blocks_returns_the_conditioning_unchanged(self):
        cond = [[torch.zeros(1), {}]]
        self.assertIs(with_references(cond, []), cond)


if __name__ == "__main__":
    unittest.main()
