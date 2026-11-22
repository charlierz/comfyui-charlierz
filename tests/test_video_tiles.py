from __future__ import annotations

import unittest

import torch

from modules import video_tiles as vt


def video(frames=3, height=256, width=256):
    torch.manual_seed(0)
    return torch.rand(frames, height, width, 3)


class VideoTilesTest(unittest.TestCase):
    def test_production_layout_at_2560(self):
        plan = vt.plan_tiles(2560, 2560, 2, 64)
        self.assertEqual((plan.crop_width, plan.xs), (1344, (0, 1216)))

    def test_untouched_tiles_reassemble_exactly(self):
        for grid, (h, w) in ((2, (256, 256)), (3, (192, 320)), (1, (64, 96))):
            images = video(height=h, width=w)
            plan = vt.plan_tiles(w, h, grid, 32)
            out = vt.blend(vt.split(images, plan), plan, 16)
            self.assertTrue(torch.allclose(out, images, rtol=0, atol=1e-6), grid)

    def test_seams_crossfade_linearly_and_only_across_the_feather(self):
        plan = vt.plan_tiles(256, 256, 2, 32)
        tiles = [torch.full((1, plan.crop_height, plan.crop_width, 3), float(k)) for k in range(4)]
        row = vt.blend(tiles, plan, 16)[0, 10, :, 0]  # top row of tiles: 0 on the left, 1 on the right
        self.assertTrue(torch.all(row[:120] == 0) and torch.all(row[136:] == 1))
        steps = row[120:136].diff()
        self.assertTrue(torch.allclose(steps, torch.full_like(steps, 1 / 16)))
        self.assertEqual(row[128].item(), 0.5)  # the seam pixel

    def test_paired_tiles_cover_the_same_regions(self):
        images = video(height=256, width=256)
        half = images[:, ::2, ::2]
        plan = vt.plan_tiles(256, 256, 2, 32)
        for full, small in zip(vt.split(images, plan), vt.split_paired(half, plan)):
            self.assertTrue(torch.equal(full[:, ::2, ::2], small))

    def test_paired_video_must_map_onto_whole_pixels(self):
        plan = vt.plan_tiles(256, 256, 2, 32)
        with self.assertRaisesRegex(ValueError, "whole pixels"):
            vt.split_paired(video(height=100, width=100), plan)

    def test_blend_rejects_missing_or_mismatched_tiles(self):
        plan = vt.plan_tiles(256, 256, 2, 32)
        tiles = vt.split(video(), plan)
        with self.assertRaisesRegex(ValueError, "Expected 4 tiles"):
            vt.blend(tiles[:3], plan, 16)
        with self.assertRaisesRegex(ValueError, "frame counts"):
            vt.blend([tiles[0][:2], *tiles[1:]], plan, 16)


if __name__ == "__main__":
    unittest.main()
