from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch

from nodes.AVLatent import ResizeAVLatentVideo, SeparateAVLatent

# ComfyUI root, for comfy.utils. Appended after importing this package's namespace `nodes`, which
# ComfyUI's nodes.py would otherwise shadow.
sys.path.append(str(Path(__file__).resolve().parents[3]))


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


class ResizeAVLatentVideoTests(unittest.TestCase):
    def test_resizes_video_to_the_pixel_grid_and_keeps_audio(self):
        video = torch.arange(2 * 3 * 8 * 8, dtype=torch.float32).reshape(1, 2, 3, 8, 8)
        audio = torch.randn(1, 8, 5, 16)

        (out,) = ResizeAVLatentVideo().resize({"samples": [video, audio]}, 64, 32)

        resized, kept = out["samples"]
        self.assertEqual(tuple(resized.shape), (1, 2, 3, 2, 4))
        self.assertIs(kept, audio)
        # area resize averages each 4x2 block of the source grid
        self.assertAlmostEqual(
            resized[0, 0, 0, 0, 0].item(), video[0, 0, 0, :4, :2].mean().item()
        )

    def test_rejects_sizes_off_the_32_px_grid(self):
        latent = {"samples": [torch.zeros(1, 2, 1, 4, 4), torch.zeros(1, 8, 1, 16)]}
        with self.assertRaisesRegex(ValueError, "divisible by 32"):
            ResizeAVLatentVideo().resize(latent, 48, 64)


if __name__ == "__main__":
    unittest.main()
