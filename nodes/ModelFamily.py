class ModelFamily:
    """Names the architecture of a MODEL, e.g. to pick a model-specific branch."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"model": ("MODEL",)}}

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("family",)
    DESCRIPTION = (
        "Outputs the ComfyUI base model class of the MODEL, such as Anima, "
        "MOSSImage, Krea2 or SDXL. LoRAs and patches don't change it."
    )
    FUNCTION = "family"
    CATEGORY = "charlierz/pipe"

    def family(self, model):
        return (type(model.model).__name__,)


NODE_CLASS_MAPPINGS = {"CharlierzModelFamily": ModelFamily}

NODE_DISPLAY_NAME_MAPPINGS = {"CharlierzModelFamily": "Model Family"}
