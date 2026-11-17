from __future__ import annotations

import unittest

import torch

from nodes.H3Outpaint import context_tokens, pin_context


class SegmentContextTest(unittest.TestCase):
    def test_context_must_fill_whole_tokens(self):
        self.assertEqual(context_tokens(21), 6)
        self.assertEqual(context_tokens(1), 1)
        with self.assertRaises(ValueError):
            context_tokens(22)

    def test_context_tokens_are_pinned_and_the_rest_left_free(self):
        video = torch.zeros(1, 24, 10, 4, 4)
        mask = torch.ones(1, 1, 10, 4, 4)
        mask[..., 1:3, 1:3] = 0  # pinned source
        context = torch.full((1, 24, 6, 4, 4), 7.0)
        out, out_mask = pin_context(video, mask, context)
        self.assertTrue(torch.equal(out[:, :, :6], context))
        self.assertTrue(torch.equal(out[:, :, 6:], video[:, :, 6:]))
        self.assertEqual(out_mask[:, :, :6].abs().sum().item(), 0)
        self.assertTrue(torch.equal(out_mask[:, :, 6:], mask[:, :, 6:]))
        self.assertEqual(video.abs().sum().item(), 0)  # inputs untouched

    def test_context_from_another_canvas_size_is_rejected(self):
        with self.assertRaises(ValueError):
            pin_context(
                torch.zeros(1, 24, 10, 4, 4),
                torch.ones(1, 1, 10, 4, 4),
                torch.zeros(1, 24, 6, 5, 5),
            )


if __name__ == "__main__":
    unittest.main()
