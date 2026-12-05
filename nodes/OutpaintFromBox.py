"""Plan an outpaint so a detected subject lands on a target box.

The plan uses the extend_factor / horizontal / vertical convention of the image
workflow's Finish stage: the canvas grows by `extend_factor` on both axes,
`horizontal` is the share of the extra width added on the right and `vertical`
the share of the extra height added on top.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Box:
    x: float
    y: float
    w: float
    h: float

    @property
    def area(self) -> float:
        return self.w * self.h


@dataclass(frozen=True)
class OutpaintPlan:
    extend_factor: float
    horizontal: float
    vertical: float
    left: float
    top: float
    clamped: bool
    size_factor: float = 1.0
    position_factor: float = 1.0

    def describe(self, match_size: str) -> str:
        lines = [
            f"extend_factor {self.extend_factor:.3f}",
            f"horizontal {self.horizontal:.3f}  vertical {self.vertical:.3f}",
            f"size ({match_size}) {self.size_factor:.3f}  position {self.position_factor:.3f}",
        ]
        if self.clamped:
            lines.append("clamped: target not fully reachable")
        return "\n".join(lines)


def _is_xyxy(value) -> bool:
    return (
        isinstance(value, (list, tuple))
        and len(value) == 4
        and all(isinstance(v, (int, float)) for v in value)
    )


def _box(value) -> Box | None:
    if isinstance(value, dict):
        box = Box(
            float(value["x"]),
            float(value["y"]),
            float(value["width"]),
            float(value["height"]),
        )
    elif _is_xyxy(value):
        x1, y1, x2, y2 = (float(v) for v in value)
        box = Box(min(x1, x2), min(y1, y2), abs(x2 - x1), abs(y2 - y1))
    else:
        return None
    return box if box.w > 0 and box.h > 0 else None


def boxes_from(value) -> list[Box]:
    """Read a box, a list of boxes, or one list per frame (first frame used).

    Boxes are ComfyUI BOUNDING_BOX dicts (x, y, width, height) or KJNodes BBOX
    tuples in xyxy order.
    """
    if value is None:
        return []
    if isinstance(value, dict) or _is_xyxy(value):
        value = [value]
    if value and isinstance(value[0], list) and not _is_xyxy(value[0]):
        value = value[0]
    return [box for box in map(_box, value) if box is not None]


def largest(boxes: list[Box]) -> Box | None:
    return max(boxes, key=lambda b: b.area, default=None)


def _share(extra: float, wanted: float) -> tuple[float, bool]:
    """Clamp the padding before the subject to [0, extra]; return it and whether it was clamped."""
    placed = min(max(wanted, 0.0), extra)
    return placed, not math.isclose(placed, wanted, abs_tol=0.5)


def _factor_to_reach(subject: float, target: float) -> float:
    """Smallest extend factor that lets a centre at fraction `subject` of the image sit at
    fraction `target` of the frame (padding before it must lie in [0, (factor - 1) * size])."""
    need = 1.0
    if target > 0:
        need = max(need, subject / target)
    if target < 1:
        need = max(need, (1 - subject) / (1 - target))
    return need


def plan_outpaint(
    image_w: float,
    image_h: float,
    detected: Box,
    target: Box,
    max_extend: float = 4.0,
    priority: str = "position",
    match_size: str = "width",
) -> OutpaintPlan:
    """`detected` is in image pixels; `target` is in fractions of the final frame.

    With priority "position" the frame grows at least enough to put the centres
    together, even if the subject ends up smaller than the target box. With
    "size" the target box only sets the scale and the position is clamped.

    `match_size` picks which box dimension sets the scale: "width", "height",
    or "area" (geometric mean of both).
    """
    scale_w = detected.w / image_w / target.w
    scale_h = detected.h / image_h / target.h
    size_factor = {
        "width": scale_w,
        "height": scale_h,
        "area": math.sqrt(scale_w * scale_h),
    }[match_size]
    position_factor = max(
        _factor_to_reach(
            (detected.x + detected.w / 2) / image_w, target.x + target.w / 2
        ),
        _factor_to_reach(
            (detected.y + detected.h / 2) / image_h, target.y + target.h / 2
        ),
    )
    wanted = (
        max(size_factor, position_factor) if priority == "position" else size_factor
    )
    factor = min(max(wanted, 1.0), max_extend)
    clamped = not math.isclose(factor, wanted, rel_tol=1e-3)

    frame_w, frame_h = factor * image_w, factor * image_h
    extra_w, extra_h = frame_w - image_w, frame_h - image_h
    # Align centres: they are less sensitive to box shape than corners.
    left, cl = _share(
        extra_w, (target.x + target.w / 2) * frame_w - (detected.x + detected.w / 2)
    )
    top, ct = _share(
        extra_h, (target.y + target.h / 2) * frame_h - (detected.y + detected.h / 2)
    )
    horizontal = 1.0 - left / extra_w if extra_w > 0 else 0.5
    vertical = top / extra_h if extra_h > 0 else 0.5
    return OutpaintPlan(
        factor,
        horizontal,
        vertical,
        left,
        top,
        clamped or cl or ct,
        size_factor,
        position_factor,
    )


def render_plan(
    image: torch.Tensor, plan: OutpaintPlan, detected: Box, target: Box, text: str = ""
) -> torch.Tensor:
    """Draft placed on the planned frame; green = target box, red = where the subject lands."""
    h, w = image.shape[1], image.shape[2]
    fw, fh = round(w * plan.extend_factor), round(h * plan.extend_factor)
    canvas = Image.new("RGB", (fw, fh), (60, 60, 60))
    draft = Image.fromarray(
        (image[0, ..., :3].cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
    )
    left, top = round(plan.left), round(plan.top)
    canvas.paste(draft, (left, top))
    draw = ImageDraw.Draw(canvas)
    line = max(2, round(min(fw, fh) / 200))
    t = (
        target.x * fw,
        target.y * fh,
        (target.x + target.w) * fw,
        (target.y + target.h) * fh,
    )
    d = (
        left + detected.x,
        top + detected.y,
        left + detected.x + detected.w,
        top + detected.y + detected.h,
    )
    draw.rectangle(t, outline=(0, 220, 0), width=line)
    draw.rectangle(d, outline=(230, 30, 30), width=line)
    if text:
        size = max(14, round(min(fw, fh) / 28))
        try:
            font = ImageFont.load_default(size)
        except TypeError:
            font = ImageFont.load_default()
        pad = size // 2
        box = draw.multiline_textbbox((pad, pad), text, font=font)
        draw.rectangle((0, 0, box[2] + pad, box[3] + pad), fill=(0, 0, 0))
        draw.multiline_text((pad, pad), text, font=font, fill=(255, 255, 255))
    return torch.from_numpy(np.asarray(canvas).astype(np.float32) / 255.0)[None]


class OutpaintFromBox:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "The image to outpaint (the draft)."}),
                "max_extend": (
                    "FLOAT",
                    {"default": 4.0, "min": 1.0, "max": 10.0, "step": 0.1},
                ),
                "priority": (
                    ["position", "size"],
                    {
                        "default": "position",
                        "tooltip": "position: zoom out as far as needed to put the subject on the box. size: match the box size and move the subject only as far as that allows.",
                    },
                ),
                "match_size": (
                    ["width", "height", "area"],
                    {
                        "default": "width",
                        "tooltip": "Which box dimension sets the zoom: width, height, or area (both).",
                    },
                ),
            },
            "optional": {
                "detected": (
                    "BOUNDING_BOX",
                    {
                        "forceInput": True,
                        "tooltip": "Boxes found in the image; the largest is matched.",
                    },
                ),
                "target": (
                    "BOUNDING_BOX,BBOX",
                    {
                        "forceInput": True,
                        "tooltip": "Where the subject should be in the final frame; the largest box is used. BBOX boxes must be xyxy.",
                    },
                ),
                "target_canvas": (
                    "IMAGE,MASK",
                    {
                        "tooltip": "Image or mask the size of the canvas the target box was drawn on (for example the Points Editor bbox_mask).",
                    },
                ),
            },
        }

    RETURN_TYPES = ("FLOAT", "FLOAT", "FLOAT", "IMAGE", "STRING")
    RETURN_NAMES = ("extend_factor", "horizontal", "vertical", "preview", "info")
    FUNCTION = "plan"
    CATEGORY = "charlierz/Utils"
    DESCRIPTION = "Outpaint settings that move the largest detected box onto the target box, keeping the aspect ratio."

    def plan(
        self,
        image,
        max_extend,
        priority="position",
        match_size="width",
        detected=None,
        target=None,
        target_canvas=None,
    ):
        if target is None or target_canvas is None:
            raise ValueError("Connect a target box and the canvas it was drawn on.")
        found = largest(boxes_from(detected))
        if found is None:
            raise ValueError("The detector found nothing in the image.")
        goal = largest(boxes_from(target))
        if goal is None:
            raise ValueError("Draw a target box.")
        cw, ch = target_canvas.shape[2], target_canvas.shape[1]
        goal = Box(goal.x / cw, goal.y / ch, goal.w / cw, goal.h / ch)
        h, w = image.shape[1], image.shape[2]
        plan = plan_outpaint(w, h, found, goal, max_extend, priority, match_size)
        info = plan.describe(match_size)
        log.info("Outpaint From Box: %s", info.replace("\n", "; "))
        return (
            plan.extend_factor,
            plan.horizontal,
            plan.vertical,
            render_plan(image, plan, found, goal, info),
            info,
        )


NODE_CLASS_MAPPINGS = {"CharlierzOutpaintFromBox": OutpaintFromBox}
NODE_DISPLAY_NAME_MAPPINGS = {"CharlierzOutpaintFromBox": "Outpaint From Box"}
