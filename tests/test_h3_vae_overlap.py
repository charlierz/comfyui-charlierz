from __future__ import annotations

import unittest

from nodes.H3VAEOverlap import with_encoder_overlap


class FakeH3Model:
    def __init__(self):
        self.tile_overlap_min = 64
        self.weights = object()
        self.seen = []

    def split(self):
        self.seen.append(self.tile_overlap_min)

    def tiled_encode(self, x):
        self.split()
        return ("encoded", x)

    def tiled_decode(self, z):
        self.split()
        return ("decoded", z)

    def encode(self, x):
        return self.tiled_encode(x)


class FakeVAE:
    def __init__(self, model):
        self.first_stage_model = model
        self.patcher = object()

    def encode(self, x):
        return self.first_stage_model.encode(x)

    def decode(self, z):
        return self.first_stage_model.tiled_decode(z)


class H3VAEEncoderOverlapTests(unittest.TestCase):
    def test_copy_encodes_with_the_overlap_and_decodes_stock(self):
        vae = FakeVAE(FakeH3Model())

        tuned = with_encoder_overlap(vae, 32)

        self.assertEqual(tuned.encode("x"), ("encoded", "x"))
        tuned.decode("z")
        self.assertEqual(tuned.first_stage_model.seen, [32, 64])
        self.assertEqual(tuned.first_stage_model.tile_overlap_min, 64)

    def test_original_vae_is_unchanged_and_weights_are_shared(self):
        vae = FakeVAE(FakeH3Model())

        tuned = with_encoder_overlap(vae, 32)
        vae.encode("x")

        self.assertEqual(vae.first_stage_model.seen, [64])
        self.assertIs(tuned.first_stage_model.weights, vae.first_stage_model.weights)
        self.assertIs(tuned.patcher, vae.patcher)

    def test_overlap_is_restored_when_encoding_fails(self):
        model = FakeH3Model()
        model.split = lambda: (_ for _ in ()).throw(RuntimeError("oom"))

        tuned = with_encoder_overlap(FakeVAE(model), 32)

        with self.assertRaises(RuntimeError):
            tuned.encode("x")
        self.assertEqual(tuned.first_stage_model.tile_overlap_min, 64)

    def test_rejects_non_h3_vae(self):
        class Other:
            pass

        with self.assertRaisesRegex(ValueError, "MiniMax H3 video VAE"):
            with_encoder_overlap(FakeVAE(Other()), 32)


if __name__ == "__main__":
    unittest.main()
