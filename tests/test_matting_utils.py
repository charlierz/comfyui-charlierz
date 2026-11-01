import unittest

import torch

from nodes.MattingUtils import (
    GuidedFilterMask,
    SmoothBackgroundUnmix,
)


class MattingUtilsTests(unittest.TestCase):
    def test_guided_filter_preserves_constant_mask(self):
        image = torch.rand(1, 16, 16, 3)
        mask = torch.full((1, 16, 16), 0.4)

        (result,) = GuidedFilterMask().refine(image, mask, 2, 0.001, 1.0)

        self.assertTrue(torch.allclose(result, mask, atol=1e-5))

    def test_smooth_background_unmix_cleanup_reaches_zero(self):
        image = torch.ones(1, 16, 16, 3)
        image[:, 4:12, 8:9] = 0.9
        mask = torch.zeros(1, 16, 16)

        alpha, rgba = SmoothBackgroundUnmix().unmix(
            image, mask, 0.2, 0.06, 0.5, 0.0, 2, 0.0
        )

        self.assertEqual(alpha.max(), 0.0)
        self.assertTrue(torch.equal(rgba[..., :3], image))
        self.assertEqual(rgba.shape[-1], 4)

    def test_smooth_background_unmix_recovers_local_detail(self):
        image = torch.ones(1, 32, 32, 3)
        image[:, 8:24, 15:17] = 0.0
        mask = torch.zeros(1, 32, 32)

        alpha, _ = SmoothBackgroundUnmix().unmix(
            image, mask, 0.5, 0.06, 0.5, 0.0, 1, 0.0, 8
        )

        self.assertGreater(alpha[0, 16, 16], 0.9)
        self.assertEqual(alpha[0, 16, 0], 0.0)

    def test_smooth_background_unmix_cleanup_does_not_change_foreground_color(self):
        image = torch.ones(1, 16, 16, 3)
        image[:, 4:12, 4:12] = 0.8
        mask = torch.zeros(1, 16, 16)

        _, low_cleanup = SmoothBackgroundUnmix().unmix(
            image, mask, 0.1, 0.06, 0.5, 0.0, 2, 0.0
        )
        _, high_cleanup = SmoothBackgroundUnmix().unmix(
            image, mask, 0.8, 0.06, 0.5, 0.0, 2, 0.0
        )

        visible = (low_cleanup[..., 3:] > 1.0 / 255.0) & (
            high_cleanup[..., 3:] > 1.0 / 255.0
        )
        self.assertTrue(
            torch.equal(
                low_cleanup[..., :3][visible.expand_as(low_cleanup[..., :3])],
                high_cleanup[..., :3][visible.expand_as(high_cleanup[..., :3])],
            )
        )

    def test_smooth_background_unmix_protection_only_changes_alpha(self):
        image = torch.ones(1, 16, 16, 3)
        image[:, 4:12, 4:12] = 0.95
        mask = torch.zeros(1, 16, 16)
        mask[:, 4:12, 4:12] = 0.3

        protected_alpha, protected_rgba = SmoothBackgroundUnmix().unmix(
            image, mask, 0.0, 0.06, 0.5, 0.0, 2, 0.0
        )
        color_alpha, color_rgba = SmoothBackgroundUnmix().unmix(
            image, mask, 0.0, 0.4, 0.8, 0.0, 2, 0.0
        )

        self.assertTrue(
            torch.equal(
                protected_rgba[:, 4:12, 4:12, :3], color_rgba[:, 4:12, 4:12, :3]
            )
        )
        self.assertGreater(protected_alpha[0, 8, 8], color_alpha[0, 8, 8])

    def test_smooth_background_unmix_decontamination_only_changes_foreground_color(
        self,
    ):
        image = torch.ones(1, 16, 16, 3)
        image[:, 4:12, 4:12] = 0.95
        mask = torch.zeros(1, 16, 16)
        mask[:, 4:12, 4:12] = 0.3

        conservative_alpha, conservative = SmoothBackgroundUnmix().unmix(
            image, mask, 0.0, 0.06, 0.5, 0.0, 2, 0.0
        )
        decontaminated_alpha, decontaminated = SmoothBackgroundUnmix().unmix(
            image, mask, 0.0, 0.06, 0.5, 1.0, 2, 0.0
        )

        self.assertTrue(torch.equal(conservative_alpha, decontaminated_alpha))
        self.assertLess(decontaminated[0, 8, 8, 0], conservative[0, 8, 8, 0])

    def test_smooth_background_unmix_protects_semantic_foreground(self):
        image = torch.ones(1, 32, 32, 3)
        image[:, 8:24, 8:24] = 0.95
        mask = torch.zeros(1, 32, 32)
        mask[:, 8:24, 8:24] = 1.0

        alpha, rgba = SmoothBackgroundUnmix().unmix(
            image, mask, 0.215, 0.06, 0.5, 0.0, 3, 0.0
        )

        self.assertEqual(rgba.shape, (1, 32, 32, 4))
        self.assertGreater(alpha[0, 16, 16], 0.99)
        self.assertLess(alpha[0, 0, 0], 0.01)


if __name__ == "__main__":
    unittest.main()
