def _av_parts(value):
    if isinstance(value, (list, tuple)):
        parts = value
    elif bool(getattr(value, "is_nested", False)):
        parts = value.unbind()
    else:
        raise ValueError(
            "Expected a joint AV latent containing video and audio streams."
        )
    if len(parts) != 2:
        raise ValueError(f"Expected 2 AV latent streams, got {len(parts)}.")
    return parts


class SeparateAVLatent:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"av_latent": ("LATENT",)}}

    RETURN_TYPES = ("LATENT", "LATENT")
    RETURN_NAMES = ("video_latent", "audio_latent")
    FUNCTION = "separate"
    CATEGORY = "charlierz/latent"
    DESCRIPTION = "Separate list-backed or nested video/audio latents."

    def separate(self, av_latent):
        video_samples, audio_samples = _av_parts(av_latent["samples"])
        video_latent = av_latent.copy()
        audio_latent = av_latent.copy()
        video_latent["samples"] = video_samples
        audio_latent["samples"] = audio_samples

        noise_mask = av_latent.get("noise_mask")
        if noise_mask is not None:
            video_mask, audio_mask = _av_parts(noise_mask)
            video_latent["noise_mask"] = video_mask
            audio_latent["noise_mask"] = audio_mask

        return video_latent, audio_latent


class ResizeAVLatentVideo:
    """Resize only the video stream of an H3 AV latent, e.g. a saved motion context."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent": ("LATENT",),
                "width": (
                    "INT",
                    {"default": 1344, "min": 32, "max": 16384, "step": 32},
                ),
                "height": (
                    "INT",
                    {"default": 768, "min": 32, "max": 16384, "step": 32},
                ),
            },
        }

    RETURN_TYPES = ("LATENT",)
    FUNCTION = "resize"
    CATEGORY = "conditioning/minimax"
    DESCRIPTION = (
        "Resize a saved HQ H3 context latent to a lower video grid "
        "while preserving its audio latent unchanged."
    )

    def resize(self, latent, width, height):
        if latent is None:
            return (None,)
        if width % 32 or height % 32:
            raise ValueError("Resized width and height must be divisible by 32.")
        video, audio = _av_parts(latent["samples"])
        if video.ndim == 4:  # unbatched [C, T, H, W]
            video = video.unsqueeze(0)
        if video.ndim != 5:
            raise ValueError(
                f"Expected a [B, C, T, H, W] video latent, got {tuple(video.shape)}."
            )
        import comfy.utils

        video = comfy.utils.common_upscale(
            video, width // 16, height // 16, "area", "disabled"
        )
        return ({"samples": [video, audio]},)


NODE_CLASS_MAPPINGS = {
    "CharlierzSeparateAVLatent": SeparateAVLatent,
    # Keeps the type name it had in ComfyUI-H3-Motion-Context, so saved workflows still load.
    "MiniMaxH3MotionContextResizeLatent": ResizeAVLatentVideo,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "CharlierzSeparateAVLatent": "Separate AV Latent (List Compatible)",
    "MiniMaxH3MotionContextResizeLatent": "H3 Motion Context Resize Latent",
}
