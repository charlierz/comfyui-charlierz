import copy
import types


def with_encoder_overlap(vae, overlap):
    """Copy of an H3 video VAE whose encoder tiles with `overlap` px minimum overlap.

    The MiniMax H3 VAE always encodes in 256 px spatial tiles with a 64 px minimum overlap
    (`tile_overlap_min`). The copy shares the weights and model patcher with `vae`; only its
    encoder tiling changes, and the decoder and the original VAE keep the stock overlap.
    """
    model = vae.first_stage_model
    if not (hasattr(model, "tile_overlap_min") and hasattr(model, "tiled_encode")):
        raise ValueError(
            f"H3 VAE Encoder Overlap needs a MiniMax H3 video VAE, got {type(model).__name__}."
        )
    stock_tiled_encode = type(model).tiled_encode

    def tiled_encode(self, x):
        stock_overlap = self.tile_overlap_min
        self.tile_overlap_min = overlap
        try:
            return stock_tiled_encode(self, x)
        finally:
            self.tile_overlap_min = stock_overlap

    model_copy = copy.copy(model)  # shallow: submodules, parameters and buffers stay shared
    model_copy.tiled_encode = types.MethodType(tiled_encode, model_copy)
    vae_copy = copy.copy(vae)
    vae_copy.first_stage_model = model_copy
    return vae_copy


class H3VAEEncoderOverlap:
    CATEGORY = "charlierz/h3"
    RETURN_TYPES = ("VAE",)
    FUNCTION = "apply"
    DESCRIPTION = (
        "Encode with a smaller minimum overlap between the H3 VAE's internal 256 px tiles "
        "(stock 64). 32 encodes ~25% faster. Decoding is unchanged; weights are shared."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "vae": ("VAE",),
                "overlap": ("INT", {"default": 32, "min": 16, "max": 128, "step": 16}),
            }
        }

    def apply(self, vae, overlap):
        return (with_encoder_overlap(vae, overlap),)


NODE_CLASS_MAPPINGS = {
    "CharlierzH3VAEEncoderOverlap": H3VAEEncoderOverlap,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "CharlierzH3VAEEncoderOverlap": "H3 VAE Encoder Overlap",
}
