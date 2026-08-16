import math

import numpy as np
import torch
import torch.nn.functional as F
from pymatting import estimate_alpha_cf, estimate_alpha_knn


class BackgroundColor:
    """
    Apply a consistent background color to a batch of images using a mask.
    Optimized for Video Matting by keeping all operations as vectorized
    PyTorch tensors on the GPU/Device.
    """

    @classmethod
    def INPUT_TYPES(s):
        return {
            "required": {
                "image": ("IMAGE",),  # [Batch, Height, Width, Channels]
                "mask": ("MASK",),  # [Batch, Height, Width]
                "red": ("INT", {"default": 0, "min": 0, "max": 255}),
                "green": ("INT", {"default": 0, "min": 0, "max": 255}),
                "blue": ("INT", {"default": 0, "min": 0, "max": 255}),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "apply_background"
    CATEGORY = "charlierz/Matting"

    def apply_background(self, image, mask, red, green, blue):
        # 1. Normalize Colors to 0-1 range and move to device
        # Shape: [1, 1, 1, 3] to broadcast over the image batch
        color = (
            torch.tensor([red, green, blue], device=image.device, dtype=image.dtype)
            / 255.0
        )
        color = color.view(1, 1, 1, 3)

        # 2. Prepare Mask
        # Standardize mask dimensions to [Batch, Height, Width]
        if mask.dim() == 2:
            mask = mask.unsqueeze(0)

        # Resize mask if it doesn't match image dimensions (common in Video workflows)
        # Expected image shape: [B, H, W, C]
        # Expected mask shape: [B, H, W]
        if mask.shape[-2:] != image.shape[1:3]:
            # Interpolate expects [Batch, Channels, Height, Width]
            mask = mask.unsqueeze(1)
            mask = F.interpolate(
                mask, size=image.shape[1:3], mode="bilinear", align_corners=False
            )
            mask = mask.squeeze(1)

        # Broadcast mask to match image channels
        # Mask: [B, H, W] -> [B, H, W, 1]
        mask = mask.unsqueeze(-1)

        # Handle batch size differences if necessary (broadcasting usually handles this,
        # but if mask batch size is 1 and image is N, or vice versa, PyTorch handles it automatically)

        # 3. Composite (Vectorized calculation)
        # result = Foreground * Mask + Background * (1 - Mask)
        inverse_mask = 1.0 - mask
        result = image * mask + color * inverse_mask

        return (result,)


def _resize_mask(mask, size):
    return F.interpolate(mask.unsqueeze(1), size=size, mode="bilinear", align_corners=False).squeeze(1)


def _box_mean(value, radius):
    value = F.pad(value, (radius, radius, radius, radius), mode="replicate")
    return F.avg_pool2d(value, kernel_size=radius * 2 + 1, stride=1)


class GuidedFilterMask:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "mask": ("MASK",),
                "radius": ("INT", {"default": 8, "min": 1, "max": 128}),
                "epsilon": (
                    "FLOAT",
                    {"default": 0.001, "min": 0.000001, "max": 1.0, "step": 0.0001},
                ),
                "strength": (
                    "FLOAT",
                    {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05},
                ),
            }
        }

    RETURN_TYPES = ("MASK",)
    FUNCTION = "refine"
    CATEGORY = "charlierz/Matting"

    def refine(self, image, mask, radius, epsilon, strength):
        if mask.dim() == 2:
            mask = mask.unsqueeze(0)
        if mask.shape[-2:] != image.shape[1:3]:
            mask = _resize_mask(mask, image.shape[1:3])
        if mask.shape[0] == 1 and image.shape[0] > 1:
            mask = mask.expand(image.shape[0], -1, -1)
        if mask.shape[0] != image.shape[0]:
            raise ValueError("Image and mask batch sizes must match")

        mask = mask.to(device=image.device, dtype=image.dtype).unsqueeze(1)
        guidance = image[..., :3].movedim(-1, 1)
        guidance = (
            guidance[:, 0:1] * 0.2126
            + guidance[:, 1:2] * 0.7152
            + guidance[:, 2:3] * 0.0722
        )

        mean_i = _box_mean(guidance, radius)
        mean_p = _box_mean(mask, radius)
        covariance = _box_mean(guidance * mask, radius) - mean_i * mean_p
        variance = _box_mean(guidance * guidance, radius) - mean_i * mean_i
        a = covariance / (variance + epsilon)
        b = mean_p - a * mean_i
        refined = _box_mean(a, radius) * guidance + _box_mean(b, radius)
        refined = mask.lerp(refined, strength).squeeze(1).clamp(0.0, 1.0)
        return (refined,)


class PyMattingRefine:
    METHODS = {"closed_form": estimate_alpha_cf, "knn": estimate_alpha_knn}

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "mask": ("MASK",),
                "method": (list(cls.METHODS),),
                "background_threshold": (
                    "FLOAT",
                    {"default": 0.1, "min": 0.0, "max": 0.49, "step": 0.01},
                ),
                "foreground_threshold": (
                    "FLOAT",
                    {"default": 0.9, "min": 0.51, "max": 1.0, "step": 0.01},
                ),
                "max_megapixels": (
                    "FLOAT",
                    {"default": 2.0, "min": 0.25, "max": 16.0, "step": 0.25},
                ),
            }
        }

    RETURN_TYPES = ("MASK",)
    FUNCTION = "refine"
    CATEGORY = "charlierz/Matting"

    def refine(
        self,
        image,
        mask,
        method,
        background_threshold,
        foreground_threshold,
        max_megapixels,
    ):
        if background_threshold >= foreground_threshold:
            raise ValueError("Background threshold must be below foreground threshold")
        if mask.dim() == 2:
            mask = mask.unsqueeze(0)
        if mask.shape[-2:] != image.shape[1:3]:
            mask = _resize_mask(mask, image.shape[1:3])
        if mask.shape[0] == 1 and image.shape[0] > 1:
            mask = mask.expand(image.shape[0], -1, -1)
        if mask.shape[0] != image.shape[0]:
            raise ValueError("Image and mask batch sizes must match")

        height, width = image.shape[1:3]
        scale = min(1.0, math.sqrt(max_megapixels * 1_000_000 / (height * width)))
        solve_size = (max(1, round(height * scale)), max(1, round(width * scale)))
        solve_image = image[..., :3].movedim(-1, 1)
        solve_mask = mask
        if solve_size != (height, width):
            solve_image = F.interpolate(
                solve_image, size=solve_size, mode="bilinear", align_corners=False
            )
            solve_mask = _resize_mask(solve_mask, solve_size)

        estimator = self.METHODS[method]
        outputs = []
        for batch_image, batch_mask in zip(solve_image, solve_mask):
            image_np = batch_image.movedim(0, -1).detach().cpu().numpy().astype(np.float64)
            mask_np = batch_mask.detach().cpu().numpy()
            trimap = np.full(mask_np.shape, 0.5, dtype=np.float64)
            trimap[mask_np <= background_threshold] = 0.0
            trimap[mask_np >= foreground_threshold] = 1.0
            if not np.any(trimap == 0.0) or not np.any(trimap == 1.0):
                raise ValueError("Mask must contain confident foreground and background")
            alpha = estimator(image_np, trimap)
            outputs.append(torch.from_numpy(alpha.astype(np.float32)))

        output = torch.stack(outputs)
        if solve_size != (height, width):
            output = _resize_mask(output, (height, width))
        return (output.clamp(0.0, 1.0),)


class SolidBackgroundUnmix:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "mask": ("MASK",),
                "background": (["auto_border", "manual"],),
                "red": ("INT", {"default": 255, "min": 0, "max": 255}),
                "green": ("INT", {"default": 255, "min": 0, "max": 255}),
                "blue": ("INT", {"default": 255, "min": 0, "max": 255}),
                "tolerance": (
                    "FLOAT",
                    {"default": 0.02, "min": 0.0, "max": 0.9, "step": 0.005},
                ),
                "feather": (
                    "INT",
                    {"default": 2, "min": 0, "max": 128, "step": 1},
                ),
                "protect_foreground_from": (
                    "FLOAT",
                    {"default": 0.8, "min": 0.0, "max": 0.99, "step": 0.01},
                ),
                "protect_foreground_at": (
                    "FLOAT",
                    {"default": 0.95, "min": 0.01, "max": 1.0, "step": 0.01},
                ),
            }
        }

    RETURN_TYPES = ("IMAGE", "MASK", "IMAGE")
    RETURN_NAMES = ("foreground", "alpha", "rgba")
    FUNCTION = "unmix"
    CATEGORY = "charlierz/Matting"

    @staticmethod
    def _border_background(image, mask):
        height, width = mask.shape
        border = max(1, round(min(height, width) * 0.02))
        border_pixels = torch.cat(
            (
                image[:border].reshape(-1, 3),
                image[-border:].reshape(-1, 3),
                image[border:-border, :border].reshape(-1, 3),
                image[border:-border, -border:].reshape(-1, 3),
            )
        )
        border_mask = torch.cat(
            (
                mask[:border].reshape(-1),
                mask[-border:].reshape(-1),
                mask[border:-border, :border].reshape(-1),
                mask[border:-border, -border:].reshape(-1),
            )
        )
        background_pixels = border_pixels[border_mask < 0.1]
        if background_pixels.shape[0] < 16:
            background_pixels = border_pixels
        median = background_pixels.median(dim=0).values
        low = torch.quantile(background_pixels, 0.05, dim=0)
        high = torch.quantile(background_pixels, 0.95, dim=0)
        return torch.where(median >= 0.5, high, low)

    def unmix(
        self,
        image,
        mask,
        background,
        red,
        green,
        blue,
        tolerance,
        feather,
        protect_foreground_from,
        protect_foreground_at,
    ):
        if protect_foreground_from >= protect_foreground_at:
            raise ValueError("Foreground protection start must be below its end")
        if mask.dim() == 2:
            mask = mask.unsqueeze(0)
        if mask.shape[-2:] != image.shape[1:3]:
            mask = _resize_mask(mask, image.shape[1:3])
        if mask.shape[0] == 1 and image.shape[0] > 1:
            mask = mask.expand(image.shape[0], -1, -1)
        if mask.shape[0] != image.shape[0]:
            raise ValueError("Image and mask batch sizes must match")

        outputs = []
        alphas = []
        for batch_image, batch_mask in zip(image[..., :3], mask):
            if background == "auto_border":
                background_color = self._border_background(batch_image, batch_mask)
            else:
                background_color = batch_image.new_tensor([red, green, blue]) / 255.0

            below = (background_color - batch_image) / background_color.clamp_min(0.05)
            above = (batch_image - background_color) / (1.0 - background_color).clamp_min(0.05)
            color_alpha = torch.maximum(below, above).amax(dim=-1).clamp(0.0, 1.0)

            protection = (
                (batch_mask - protect_foreground_from)
                / (protect_foreground_at - protect_foreground_from)
            ).clamp(0.0, 1.0)
            protection = protection * protection * (3.0 - 2.0 * protection)
            alpha = color_alpha.lerp(batch_mask, protection).clamp(0.0, 1.0)
            alpha = torch.where(alpha <= tolerance, 0.0, alpha)
            if feather > 0:
                radius = min(feather, alpha.shape[0] - 1, alpha.shape[1] - 1)
                sigma = max(radius / 3.0, 0.5)
                positions = torch.arange(
                    -radius, radius + 1, device=alpha.device, dtype=alpha.dtype
                )
                kernel = torch.exp(-(positions * positions) / (2.0 * sigma * sigma))
                kernel = kernel / kernel.sum()
                alpha_4d = alpha.unsqueeze(0).unsqueeze(0)
                alpha_4d = F.pad(alpha_4d, (radius, radius, 0, 0), mode="replicate")
                alpha_4d = F.conv2d(alpha_4d, kernel.view(1, 1, 1, -1))
                alpha_4d = F.pad(alpha_4d, (0, 0, radius, radius), mode="replicate")
                alpha = F.conv2d(alpha_4d, kernel.view(1, 1, -1, 1))[0, 0]

            safe_alpha = alpha.unsqueeze(-1).clamp_min(1.0 / 255.0)
            foreground = (
                batch_image - (1.0 - safe_alpha) * background_color.view(1, 1, 3)
            ) / safe_alpha
            foreground = foreground.clamp(0.0, 1.0)
            foreground = torch.where(alpha.unsqueeze(-1) > 0.0, foreground, batch_image)
            outputs.append(foreground)
            alphas.append(alpha)

        foreground = torch.stack(outputs)
        alpha = torch.stack(alphas)
        rgba = torch.cat((foreground, alpha.unsqueeze(-1)), dim=-1)
        return (foreground, alpha, rgba)


class SmoothBackgroundUnmix:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "mask": ("MASK",),
                "cleanup": (
                    "FLOAT",
                    {"default": 0.215, "min": 0.0, "max": 0.9, "step": 0.005},
                ),
                "protect_foreground_from": (
                    "FLOAT",
                    {"default": 0.06, "min": 0.0, "max": 0.99, "step": 0.01},
                ),
                "protect_foreground_at": (
                    "FLOAT",
                    {"default": 0.5, "min": 0.01, "max": 1.0, "step": 0.01},
                ),
                "decontamination": (
                    "FLOAT",
                    {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05},
                ),
                "edge_radius": (
                    "INT",
                    {"default": 5, "min": 1, "max": 128, "step": 1},
                ),
                "edge_strength": (
                    "FLOAT",
                    {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05},
                ),
                "background_radius": (
                    "INT",
                    {"default": 8, "min": 1, "max": 128, "step": 1},
                ),
            }
        }

    RETURN_TYPES = ("MASK", "IMAGE")
    RETURN_NAMES = ("alpha", "rgba")
    FUNCTION = "unmix"
    CATEGORY = "charlierz/Matting"

    @staticmethod
    def _local_background(image, mask, radius):
        radius = min(radius, image.shape[0] - 1, image.shape[1] - 1)
        weight = (1.0 - mask).square().unsqueeze(0).unsqueeze(0)
        image_chw = image.movedim(-1, 0).unsqueeze(0)
        local_weight = _box_mean(weight, radius)
        background = _box_mean(image_chw * weight, radius) / local_weight.clamp_min(1e-4)
        border_background = SolidBackgroundUnmix._border_background(image, mask)
        background = torch.where(
            local_weight > 1e-3,
            background,
            border_background.view(1, 3, 1, 1),
        )
        return background[0].movedim(0, -1)

    def unmix(
        self,
        image,
        mask,
        cleanup,
        protect_foreground_from,
        protect_foreground_at,
        decontamination,
        edge_radius,
        edge_strength,
        background_radius=8,
    ):
        if protect_foreground_from >= protect_foreground_at:
            raise ValueError("Foreground protection start must be below its end")
        if mask.dim() == 2:
            mask = mask.unsqueeze(0)
        if mask.shape[-2:] != image.shape[1:3]:
            mask = _resize_mask(mask, image.shape[1:3])
        if mask.shape[0] == 1 and image.shape[0] > 1:
            mask = mask.expand(image.shape[0], -1, -1)
        if mask.shape[0] != image.shape[0]:
            raise ValueError("Image and mask batch sizes must match")
        mask = mask.to(device=image.device, dtype=image.dtype)

        alphas = []
        reconstruction_alphas = []
        backgrounds = []
        for batch_image, batch_mask in zip(image[..., :3], mask):
            background = self._local_background(
                batch_image, batch_mask, background_radius
            )
            below = (background - batch_image) / background.clamp_min(0.05)
            above = (batch_image - background) / (
                1.0 - background
            ).clamp_min(0.05)
            color_alpha = torch.maximum(below, above).amax(dim=-1).clamp(0.0, 1.0)

            protection = (
                (batch_mask - protect_foreground_from)
                / (protect_foreground_at - protect_foreground_from)
            ).clamp(0.0, 1.0)
            protection = protection * protection * (3.0 - 2.0 * protection)
            alpha = color_alpha.lerp(batch_mask, protection).clamp(0.0, 1.0)
            reconstruction_alphas.append(torch.maximum(color_alpha, batch_mask))

            if cleanup > 0.0:
                gate = (alpha / cleanup).clamp(0.0, 1.0)
                gate = gate * gate * (3.0 - 2.0 * gate)
                alpha = alpha * gate
            alphas.append(alpha)
            backgrounds.append(background)

        alpha = torch.stack(alphas)
        alpha = GuidedFilterMask().refine(
            image, alpha, edge_radius, 0.001, edge_strength
        )[0]
        if cleanup > 0.0:
            gate = ((alpha - cleanup) / 0.05).clamp(0.0, 1.0)
            gate = gate * gate * (3.0 - 2.0 * gate)
            alpha = alpha * gate

        outputs = []
        for batch_image, batch_alpha, reconstruction_alpha, background in zip(
            image[..., :3], alpha, reconstruction_alphas, backgrounds
        ):
            reconstruction_alpha = reconstruction_alpha.lerp(
                batch_alpha, decontamination
            )
            safe_alpha = reconstruction_alpha.unsqueeze(-1).clamp_min(1.0 / 255.0)
            foreground = (
                batch_image
                - (1.0 - safe_alpha) * background
            ) / safe_alpha
            foreground = foreground.clamp(0.0, 1.0)
            foreground = torch.where(
                batch_alpha.unsqueeze(-1) > 1.0 / 255.0,
                foreground,
                batch_image,
            )
            outputs.append(foreground)

        foreground = torch.stack(outputs)
        rgba = torch.cat((foreground, alpha.unsqueeze(-1)), dim=-1)
        return (alpha, rgba)


NODE_CLASS_MAPPINGS = {
    "BackgroundColor": BackgroundColor,
    "GuidedFilterMask": GuidedFilterMask,
    "PyMattingRefine": PyMattingRefine,
    "SolidBackgroundUnmix": SolidBackgroundUnmix,
    "SmoothBackgroundUnmix": SmoothBackgroundUnmix,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BackgroundColor": "Background Color (Matting)",
    "GuidedFilterMask": "Guided Filter Mask",
    "PyMattingRefine": "PyMatting Refine",
    "SolidBackgroundUnmix": "Solid Background Unmix",
    "SmoothBackgroundUnmix": "Smooth Background Unmix",
}
