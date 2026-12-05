from __future__ import annotations

import sys
import unittest
from pathlib import Path

import nodes  # noqa: F401  this package's namespace, before ComfyUI's nodes.py can shadow it

# ComfyUI root, for comfy.samplers.
sys.path.append(str(Path(__file__).resolve().parents[3]))

from nodes.GenPipe import EditGenPipe, MakeGenPipe, UnpackGenPipe  # noqa: E402


def make(**extra):
    return MakeGenPipe().make(
        "model", "clip", "vae", "pos", "neg", 24, 4.0, "er_sde", "beta57", **extra
    )[0]


class GenPipeResampleStepsTests(unittest.TestCase):
    def test_unpack_returns_the_pipes_resample_steps_last(self):
        out = UnpackGenPipe().unpack(make(resample_steps=6))

        self.assertEqual(out[5], 24)
        self.assertEqual(out[-1], 6)
        self.assertEqual(len(out), len(UnpackGenPipe.RETURN_TYPES))

    def test_resample_steps_default_to_the_sampling_steps(self):
        self.assertEqual(UnpackGenPipe().unpack(make())[-1], 24)

    def test_pipes_built_before_resample_steps_unpack_with_sampling_steps(self):
        old = dict(make(resample_steps=6))
        del old["resample_steps"]

        self.assertEqual(UnpackGenPipe().unpack(old)[-1], 24)

    def test_edit_keeps_resample_steps(self):
        edited = EditGenPipe().edit(make(resample_steps=3), 8, 1.0, "euler", "simple")[
            0
        ]

        self.assertEqual(UnpackGenPipe().unpack(edited)[-1], 3)


if __name__ == "__main__":
    unittest.main()
