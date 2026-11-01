from __future__ import annotations

import unittest

from nodes.AVLatent import SeparateAVLatent


class FakeNestedTensor:
    is_nested = True

    def __init__(self, values):
        self.values = values

    def unbind(self):
        return self.values


class SeparateAVLatentTests(unittest.TestCase):
    def test_separates_list_backed_av_latent(self):
        latent = {"samples": ["video", "audio"], "metadata": "kept"}

        video, audio = SeparateAVLatent().separate(latent)

        self.assertEqual(video, {"samples": "video", "metadata": "kept"})
        self.assertEqual(audio, {"samples": "audio", "metadata": "kept"})

    def test_separates_nested_samples_and_masks(self):
        latent = {
            "samples": FakeNestedTensor(("video", "audio")),
            "noise_mask": FakeNestedTensor(("video mask", "audio mask")),
        }

        video, audio = SeparateAVLatent().separate(latent)

        self.assertEqual(video, {"samples": "video", "noise_mask": "video mask"})
        self.assertEqual(audio, {"samples": "audio", "noise_mask": "audio mask"})

    def test_rejects_single_tensor_latent(self):
        with self.assertRaisesRegex(ValueError, "joint AV latent"):
            SeparateAVLatent().separate({"samples": object()})


if __name__ == "__main__":
    unittest.main()
