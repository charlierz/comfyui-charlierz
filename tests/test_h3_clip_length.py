from __future__ import annotations

import unittest

from nodes.H3ClipLength import DEFAULT, LABELS, H3ClipLength


class H3ClipLengthTests(unittest.TestCase):
    def test_lists_every_renderable_length_from_39_frames_to_15_s(self):
        frames = [H3ClipLength().pick(lbl)[0] for lbl in LABELS]

        self.assertEqual(frames[0], 39)
        self.assertEqual(frames[-1], 362)
        self.assertTrue(all(f % 17 == 5 for f in frames))
        self.assertEqual(
            [b - a for a, b in zip(frames, frames[1:])], [17] * (len(frames) - 1)
        )

    def test_label_shows_sampled_and_chained_lengths(self):
        self.assertIn("9.42 s (226 f, 8.50 s chained)", LABELS)
        self.assertEqual(DEFAULT, "5.17 s (124 f, 4.25 s chained)")

    def test_outputs_frames_and_seconds(self):
        self.assertEqual(
            H3ClipLength().pick("8.00 s (192 f, 7.08 s chained)"), (192, 8.0)
        )

    def test_reads_frames_from_a_label_in_an_older_format(self):
        self.assertEqual(H3ClipLength().pick("9.42 s (226 f)")[0], 226)
        self.assertIs(H3ClipLength.VALIDATE_INPUTS("9.42 s (226 f)"), True)

    def test_rejects_lengths_h3_cannot_render(self):
        self.assertIn("17n + 5", H3ClipLength.VALIDATE_INPUTS("9.50 s (228 f)"))
        self.assertIn("frame count", H3ClipLength.VALIDATE_INPUTS("9.5"))


if __name__ == "__main__":
    unittest.main()
