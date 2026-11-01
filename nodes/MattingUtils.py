import torch
import torch.nn.functional as F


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
    return F.interpolate(
        mask.unsqueeze(1), size=size, mode="bilinear", align_corners=False
    ).squeeze(1)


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


class SmoothBackgroundUnmix:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": (
                    "IMAGE",
                    {"tooltip": "Source image containing the background to remove."},
                ),
                "mask": (
                    "MASK",
                    {"tooltip": "Soft foreground mask, normally from InSPyReNet."},
                ),
                "cleanup": (
                    "FLOAT",
                    {
                        "default": 0.75,
                        "min": 0.0,
                        "max": 0.9,
                        "step": 0.005,
                        "tooltip": "Suppress low-alpha background residue. Higher values remove more residue but can erase faint hair.",
                    },
                ),
                "protect_foreground_from": (
                    "FLOAT",
                    {
                        "default": 0.1,
                        "min": 0.0,
                        "max": 0.99,
                        "step": 0.01,
                        "tooltip": "Below this mask confidence, use color unmixing. Lower values protect more faint foreground.",
                    },
                ),
                "protect_foreground_at": (
                    "FLOAT",
                    {
                        "default": 0.4,
                        "min": 0.01,
                        "max": 1.0,
                        "step": 0.01,
                        "tooltip": "At and above this mask confidence, fully trust the foreground mask.",
                    },
                ),
                "decontamination": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "Remove estimated background color from edge RGB without changing alpha. Higher values reduce white fringe.",
                    },
                ),
                "edge_radius": (
                    "INT",
                    {
                        "default": 4,
                        "min": 1,
                        "max": 128,
                        "step": 1,
                        "tooltip": "Guided-filter neighborhood radius in pixels. Larger values smooth a wider area.",
                    },
                ),
                "edge_strength": (
                    "FLOAT",
                    {
                        "default": 0.5,
                        "min": 0.0,
                        "max": 1.0,
                        "step": 0.05,
                        "tooltip": "Blend between the unrefined alpha and image-guided edge refinement.",
                    },
                ),
                "background_radius": (
                    "INT",
                    {
                        "default": 4,
                        "min": 1,
                        "max": 128,
                        "step": 1,
                        "tooltip": "Radius used to estimate the local background from low-mask pixels. Larger values are steadier but less local.",
                    },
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
        background = _box_mean(image_chw * weight, radius) / local_weight.clamp_min(
            1e-4
        )
        border_background = _border_background(image, mask)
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
        background_radius=4,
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
            above = (batch_image - background) / (1.0 - background).clamp_min(0.05)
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
            foreground = (batch_image - (1.0 - safe_alpha) * background) / safe_alpha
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
    "SmoothBackgroundUnmix": SmoothBackgroundUnmix,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "BackgroundColor": "Background Color (Matting)",
    "GuidedFilterMask": "Guided Filter Mask",
    "SmoothBackgroundUnmix": "Smooth Background Unmix",
}
