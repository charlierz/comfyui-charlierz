import math

import comfy.utils
import node_helpers


class FluxEditReferenceConditioning:
    UPSCALE_METHODS = ["nearest-exact", "bilinear", "area", "bicubic", "lanczos"]

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "positive": ("CONDITIONING",),
                "negative": ("CONDITIONING",),
                "vae": ("VAE",),
                "image": ("IMAGE",),
                "use_image_1": ("BOOLEAN", {"default": False}),
                "use_image_2": ("BOOLEAN", {"default": False}),
                "upscale_method": (cls.UPSCALE_METHODS, {"default": "nearest-exact"}),
                "megapixels": (
                    "FLOAT",
                    {"default": 1.0, "min": 0.01, "max": 16.0, "step": 0.01},
                ),
                "resolution_steps": ("INT", {"default": 1, "min": 1, "max": 256}),
            },
            "optional": {
                "image_1": ("IMAGE",),
                "image_2": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("CONDITIONING", "CONDITIONING", "IMAGE", "INT", "INT")
    RETURN_NAMES = ("positive", "negative", "image", "width", "height")
    FUNCTION = "apply"
    CATEGORY = "charlierz/conditioning"

    def _scale(self, image, upscale_method, megapixels, resolution_steps):
        samples = image.movedim(-1, 1)
        total = megapixels * 1024 * 1024
        scale_by = math.sqrt(total / (samples.shape[3] * samples.shape[2]))
        width = round(samples.shape[3] * scale_by / resolution_steps) * resolution_steps
        height = (
            round(samples.shape[2] * scale_by / resolution_steps) * resolution_steps
        )
        scaled = comfy.utils.common_upscale(
            samples, int(width), int(height), upscale_method, "disabled"
        )
        return scaled.movedim(1, -1)

    def apply(
        self,
        positive,
        negative,
        vae,
        image,
        use_image_1=False,
        use_image_2=False,
        upscale_method="nearest-exact",
        megapixels=1.0,
        resolution_steps=1,
        image_1=None,
        image_2=None,
    ):
        ref_images = [image]
        if use_image_1 and image_1 is not None:
            ref_images.append(image_1)
        if use_image_2 and image_2 is not None:
            ref_images.append(image_2)

        scaled_images = [
            self._scale(ref_image, upscale_method, megapixels, resolution_steps)
            for ref_image in ref_images
        ]
        ref_latents = [
            vae.encode(scaled_image[:, :, :, :3]) for scaled_image in scaled_images
        ]

        positive = node_helpers.conditioning_set_values(
            positive, {"reference_latents": ref_latents}, append=True
        )
        negative = node_helpers.conditioning_set_values(
            negative, {"reference_latents": ref_latents}, append=True
        )

        first_image = scaled_images[0]
        width = first_image.shape[2]
        height = first_image.shape[1]
        return (positive, negative, first_image, width, height)


NODE_CLASS_MAPPINGS = {
    "CharlierzFluxEditReferenceConditioning": FluxEditReferenceConditioning,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "CharlierzFluxEditReferenceConditioning": "Flux Edit Reference Conditioning",
}
