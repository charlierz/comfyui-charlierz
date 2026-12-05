from __future__ import annotations

import unittest

import nodes  # noqa: F401  this package's namespace, before ComfyUI's nodes.py can shadow it
import torch

from nodes.OutpaintFromBox import Box, OutpaintFromBox, boxes_from, plan_outpaint


def landed(plan, image_w, image_h, detected):
    """The detected box as fractions of the outpainted frame."""
    fw, fh = plan.extend_factor * image_w, plan.extend_factor * image_h
    return Box(
        (plan.left + detected.x) / fw,
        (plan.top + detected.y) / fh,
        detected.w / fw,
        detected.h / fh,
    )


class PlanOutpaintTests(unittest.TestCase):
    def test_subject_lands_on_a_reachable_target(self):
        detected = Box(100, 100, 200, 200)
        target = Box(0.5, 0.3, 0.1, 0.1)

        plan = plan_outpaint(1000, 1000, detected, target)
        got = landed(plan, 1000, 1000, detected)

        self.assertAlmostEqual(plan.extend_factor, 2.0)
        self.assertFalse(plan.clamped)
        for a, b in zip((got.x, got.y, got.w, got.h), (0.5, 0.3, 0.1, 0.1)):
            self.assertAlmostEqual(a, b)

    def test_horizontal_and_vertical_follow_the_finish_convention(self):
        # Subject must end up top-left: padding goes right and below.
        plan = plan_outpaint(1000, 1000, Box(0, 0, 200, 200), Box(0, 0, 0.1, 0.1))

        self.assertAlmostEqual(plan.horizontal, 1.0)  # all extra width on the right
        self.assertAlmostEqual(plan.vertical, 0.0)  # none on top

    def test_a_target_larger_than_the_subject_cannot_crop(self):
        plan = plan_outpaint(
            1000,
            1000,
            Box(450, 450, 100, 100),
            Box(0.25, 0.25, 0.5, 0.5),
            priority="size",
        )

        self.assertEqual(plan.extend_factor, 1.0)
        self.assertTrue(plan.clamped)

    def test_the_subject_cannot_move_past_the_draft_edge(self):
        # Subject at the left edge cannot be placed on the right of a frame only 2x wide.
        plan = plan_outpaint(
            1000,
            1000,
            Box(0, 450, 100, 100),
            Box(0.9, 0.45, 0.05, 0.05),
            priority="size",
        )

        self.assertAlmostEqual(plan.left, 1000)
        self.assertTrue(plan.clamped)

    def test_area_matching_uses_the_geometric_mean_scale(self):
        plan = plan_outpaint(
            1000,
            1000,
            Box(0, 0, 400, 100),
            Box(0, 0, 0.1, 0.1),
            priority="size",
            match_size="area",
        )

        self.assertAlmostEqual(plan.extend_factor, 2.0)

    def test_size_matches_the_box_width_by_default(self):
        # Box twice as tall as the subject: only the width sets the zoom.
        plan = plan_outpaint(
            1000, 1000, Box(0, 0, 200, 100), Box(0, 0, 0.1, 0.1), priority="size"
        )

        self.assertAlmostEqual(plan.extend_factor, 2.0)

    def test_height_matching_ignores_the_width(self):
        plan = plan_outpaint(
            1000,
            1000,
            Box(0, 0, 200, 100),
            Box(0, 0, 0.1, 0.1),
            priority="size",
            match_size="height",
        )

        self.assertAlmostEqual(plan.extend_factor, 1.0)

    def test_position_priority_zooms_out_until_the_centres_meet(self):
        # Same size as the subject, but centred while the subject sits low: the
        # frame must grow so there is room below the subject.
        detected = Box(450, 800, 100, 150)  # centre (0.5, 0.875)
        target = Box(0.45, 0.425, 0.1, 0.15)  # centre (0.5, 0.5)

        plan = plan_outpaint(1000, 1000, detected, target)
        got = landed(plan, 1000, 1000, detected)

        self.assertAlmostEqual(plan.extend_factor, 1.75)
        self.assertFalse(plan.clamped)
        self.assertAlmostEqual(got.x + got.w / 2, 0.5)
        self.assertAlmostEqual(got.y + got.h / 2, 0.5)
        self.assertLess(got.h, target.h)  # subject smaller than the box
        self.assertAlmostEqual(plan.size_factor, 1.0)
        self.assertAlmostEqual(plan.position_factor, 1.75)

    def test_size_priority_keeps_the_scale_and_clamps_the_position(self):
        detected = Box(450, 800, 100, 150)
        target = Box(0.45, 0.425, 0.1, 0.15)

        plan = plan_outpaint(1000, 1000, detected, target, priority="size")

        self.assertAlmostEqual(plan.extend_factor, 1.0)
        self.assertTrue(plan.clamped)


class BoundingBoxInputTests(unittest.TestCase):
    def test_reads_single_boxes_lists_and_frame_lists(self):
        box = {"x": 1, "y": 2, "width": 3, "height": 4}

        self.assertEqual(boxes_from(box), [Box(1, 2, 3, 4)])
        self.assertEqual(boxes_from([box]), [Box(1, 2, 3, 4)])
        self.assertEqual(boxes_from([[box, box]]), [Box(1, 2, 3, 4)] * 2)
        self.assertEqual(boxes_from([]), [])

    def test_node_matches_the_largest_detection_and_scales_the_target_canvas(self):
        image = torch.zeros(1, 1000, 1000, 3)
        canvas = torch.zeros(1, 500, 500, 3)
        detected = [
            [
                {"x": 0, "y": 0, "width": 10, "height": 10},
                {"x": 400, "y": 300, "width": 200, "height": 200},
            ]
        ]
        target = [[{"x": 50, "y": 250, "width": 50, "height": 50}]]

        factor, horizontal, vertical, preview, info = OutpaintFromBox().plan(
            image,
            4.0,
            priority="size",
            detected=detected,
            target=target,
            target_canvas=canvas,
        )

        self.assertAlmostEqual(factor, 2.0)
        # Target centre 0.15 of a 2000 px frame needs the subject further left than the
        # draft allows, so no padding goes left. Vertically 700 of 1000 px go on top.
        self.assertAlmostEqual(horizontal, 1.0)
        self.assertAlmostEqual(vertical, 0.7)
        self.assertEqual(tuple(preview.shape), (1, 2000, 2000, 3))
        self.assertIn("extend_factor 2.000", info)
        self.assertIn("horizontal 1.000  vertical 0.700", info)
        self.assertIn("clamped", info)  # horizontal target not reachable

    def test_reads_kjnodes_xyxy_boxes(self):
        self.assertEqual(boxes_from([(10, 20, 30, 60)]), [Box(10, 20, 20, 40)])
        self.assertEqual(boxes_from([[10, 20, 30, 60]]), [Box(10, 20, 20, 40)])
        self.assertEqual(boxes_from((10, 20, 30, 60)), [Box(10, 20, 20, 40)])

    def test_node_takes_a_points_editor_box_and_mask_canvas(self):
        image = torch.zeros(1, 1000, 1000, 3)
        mask = torch.zeros(1, 500, 500)
        detected = {"x": 100, "y": 100, "width": 200, "height": 200}
        # Target (0.5, 0.3, 0.1, 0.1) of the final frame, drawn on a 500 px canvas.
        target = [(250, 150, 300, 200)]

        factor, horizontal, vertical, _, _ = OutpaintFromBox().plan(
            image, 4.0, detected=detected, target=target, target_canvas=mask
        )

        self.assertAlmostEqual(factor, 2.0)
        self.assertAlmostEqual(horizontal, 0.1)  # 900 of 1000 px go left
        self.assertAlmostEqual(vertical, 0.5)

    def test_node_explains_an_empty_detection(self):
        with self.assertRaisesRegex(ValueError, "found nothing"):
            OutpaintFromBox().plan(
                torch.zeros(1, 64, 64, 3),
                4.0,
                detected=[[]],
                target={"x": 0, "y": 0, "width": 8, "height": 8},
                target_canvas=torch.zeros(1, 64, 64, 3),
            )


if __name__ == "__main__":
    unittest.main()
