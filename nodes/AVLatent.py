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


NODE_CLASS_MAPPINGS = {
    "CharlierzSeparateAVLatent": SeparateAVLatent,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "CharlierzSeparateAVLatent": "Separate AV Latent (List Compatible)",
}
