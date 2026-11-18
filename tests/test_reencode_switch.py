from __future__ import annotations

import types
import unittest

from nodes.h3_outpaint_geometry import without_reencode


def _core():
    calls = []

    def reencode(video_vae, sampled_video, window_video_mask):
        calls.append(sampled_video)
        return "clean"

    def sample(video):
        # Mirrors _sample_sliding_latent: looks the helper up at call time.
        return core._reencode_generated("vae", video, "mask")

    core = types.SimpleNamespace(_reencode_generated=reencode, sample=sample)
    return core, calls


class WithoutReencodeTests(unittest.TestCase):
    def test_sampler_commits_its_own_output_while_skipped(self):
        core, calls = _core()
        with without_reencode(core):
            self.assertEqual(core.sample("sampled"), "sampled")
        self.assertEqual(calls, [])

    def test_round_trip_returns_after_the_block_even_on_error(self):
        core, calls = _core()
        with self.assertRaises(RuntimeError), without_reencode(core):
            raise RuntimeError("sampling failed")
        self.assertEqual(core.sample("sampled"), "clean")
        self.assertEqual(calls, ["sampled"])


if __name__ == "__main__":
    unittest.main()
