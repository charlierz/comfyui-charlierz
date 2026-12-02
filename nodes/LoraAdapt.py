import logging
import os
from collections import OrderedDict

import comfy.sd
import comfy.utils
import folder_paths

from ..modules.lora_adapt import DEFAULT_ADAPT, LAYER_CHOICES, adapt_lora

ADAPT_INPUTS = {
    "layers": (
        list(LAYER_CHOICES),
        {
            "default": DEFAULT_ADAPT["layers"],
            "tooltip": "Layer categories to keep; the rest are dropped.",
        },
    ),
    "mode": (
        ["energy", "rank", "off"],
        {
            "default": DEFAULT_ADAPT["mode"],
            "tooltip": "energy: per-module rank keeping energy_threshold of the singular-value energy, within [rank_floor, max_rank]. rank: hard cap at max_rank. off: layer filter only.",
        },
    ),
    "max_rank": ("INT", {"default": DEFAULT_ADAPT["max_rank"], "min": 1, "max": 1024}),
    "rank_floor": (
        "INT",
        {"default": DEFAULT_ADAPT["rank_floor"], "min": 1, "max": 1024},
    ),
    "energy_threshold": (
        "FLOAT",
        {
            "default": DEFAULT_ADAPT["energy_threshold"],
            "min": 0.5,
            "max": 1.0,
            "step": 0.001,
        },
    ),
}
DESCRIPTION = (
    "Keeps only some layer categories of a LoRA and re-ranks it by SVD at load time, "
    "like TenStrip's MLP energy patches for H3 merges (mlp, energy 0.995, rank 4-8)."
)

_cache: OrderedDict = OrderedDict()  # adapted LoRAs are small (tens of MB at rank 8)
_CACHE_SIZE = 16


def adapted_lora(lora_name, settings):
    """Adapted state dict for `lora_name`; `settings` holds the ADAPT_INPUTS values."""
    path = folder_paths.get_full_path_or_raise("loras", lora_name)
    key = (path, os.path.getmtime(path), *(settings[k] for k in ADAPT_INPUTS))
    if key in _cache:
        _cache.move_to_end(key)
        return _cache[key]
    sd = comfy.utils.load_torch_file(path, safe_load=True)
    lora, report = adapt_lora(
        sd,
        LAYER_CHOICES[settings["layers"]],
        settings["mode"],
        settings["max_rank"],
        settings["rank_floor"],
        settings["energy_threshold"],
    )
    logging.info(f"[comfyui-charlierz] Adapted {lora_name}: {report.summary()}")
    _cache[key] = lora
    while len(_cache) > _CACHE_SIZE:
        _cache.popitem(last=False)
    return lora


def load_adapted(model, clip, lora_name, strength_model, strength_clip, settings):
    lora = adapted_lora(lora_name, settings)
    return comfy.sd.load_lora_for_models(
        model, clip, lora, strength_model, strength_clip
    )


class LoraLoaderAdapted:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "lora_name": (folder_paths.get_filename_list("loras"),),
                "strength": (
                    "FLOAT",
                    {"default": 1.0, "min": -10.0, "max": 10.0, "step": 0.01},
                ),
                **ADAPT_INPUTS,
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "load"
    CATEGORY = "charlierz/loaders"
    DESCRIPTION = DESCRIPTION

    def load(self, model, lora_name, strength, **settings):
        if strength == 0:
            return (model,)
        model, _ = load_adapted(model, None, lora_name, strength, 0, settings)
        return (model,)


class AdaptLoraStack:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"lora_stack": ("LORA_STACK",), **ADAPT_INPUTS}}

    RETURN_TYPES = ("LORA_STACK",)
    RETURN_NAMES = ("lora_stack",)
    FUNCTION = "adapt"
    CATEGORY = "charlierz/loaders"
    DESCRIPTION = (
        DESCRIPTION
        + " Marks every entry of the incoming stack; Apply Lora Stack loads marked entries adapted."
    )

    def adapt(self, lora_stack, **settings):
        return (adapt_stack(lora_stack, settings),)


class LoraAdaptSettings:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": dict(ADAPT_INPUTS)}

    RETURN_TYPES = ("LORA_ADAPT",)
    RETURN_NAMES = ("adapt_settings",)
    FUNCTION = "settings"
    CATEGORY = "charlierz/loaders"
    DESCRIPTION = "Adapt settings for the rows marked adapt in a Power Lora Stack."

    def settings(self, **settings):
        return (settings,)


def adapt_stack(lora_stack, settings):
    """Copy of a LORA_STACK with `settings` attached to every entry.

    Tuples become (name, model_strength, clip_strength, settings); dicts get an "adapt" key.
    """
    out = []
    for entry in lora_stack or []:
        if isinstance(entry, dict):
            entry = {**entry, "adapt": dict(settings)}
        elif isinstance(entry, (list, tuple)) and len(entry) >= 3:
            entry = (*entry[:3], dict(settings))
        out.append(entry)
    return out or None


NODE_CLASS_MAPPINGS = {
    "CharlierzLoraLoaderAdapted": LoraLoaderAdapted,
    "CharlierzAdaptLoraStack": AdaptLoraStack,
    "CharlierzLoraAdaptSettings": LoraAdaptSettings,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "CharlierzLoraAdaptSettings": "Lora Adapt Settings",
    "CharlierzLoraLoaderAdapted": "Lora Loader (adapted)",
    "CharlierzAdaptLoraStack": "Adapt Lora Stack",
}
