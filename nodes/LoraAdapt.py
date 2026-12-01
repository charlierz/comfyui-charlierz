import logging
import os
from collections import OrderedDict

import comfy.sd
import comfy.utils
import folder_paths

from ..modules.lora_adapt import adapt_lora

LAYER_CHOICES = {
    "mlp": ("mlp",),
    "mlp+attn": ("mlp", "attn"),
    "attn": ("attn",),
    "all": None,
}

_cache: OrderedDict = OrderedDict()  # adapted LoRAs are small (tens of MB at rank 8)
_CACHE_SIZE = 16


def _adapted(lora_name, layers, mode, max_rank, rank_floor, energy_threshold):
    path = folder_paths.get_full_path_or_raise("loras", lora_name)
    key = (
        path,
        os.path.getmtime(path),
        layers,
        mode,
        max_rank,
        rank_floor,
        energy_threshold,
    )
    if key in _cache:
        _cache.move_to_end(key)
        return _cache[key]
    sd = comfy.utils.load_torch_file(path, safe_load=True)
    lora, report = adapt_lora(
        sd, LAYER_CHOICES[layers], mode, max_rank, rank_floor, energy_threshold
    )
    logging.info(f"[comfyui-charlierz] Adapted {lora_name}: {report.summary()}")
    _cache[key] = lora
    while len(_cache) > _CACHE_SIZE:
        _cache.popitem(last=False)
    return lora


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
                "layers": (
                    list(LAYER_CHOICES),
                    {
                        "default": "mlp",
                        "tooltip": "Layer categories to keep; the rest are dropped.",
                    },
                ),
                "mode": (
                    ["energy", "rank", "off"],
                    {
                        "default": "energy",
                        "tooltip": "energy: per-module rank keeping energy_threshold of the singular-value energy, within [rank_floor, max_rank]. rank: hard cap at max_rank. off: layer filter only.",
                    },
                ),
                "max_rank": ("INT", {"default": 8, "min": 1, "max": 1024}),
                "rank_floor": ("INT", {"default": 4, "min": 1, "max": 1024}),
                "energy_threshold": (
                    "FLOAT",
                    {"default": 0.995, "min": 0.5, "max": 1.0, "step": 0.001},
                ),
            }
        }

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "load"
    CATEGORY = "charlierz/loaders"
    DESCRIPTION = (
        "Loads a LoRA after keeping only some layer categories and re-ranking it by SVD, "
        "like TenStrip's MLP energy patches for H3 merges (mlp, energy 0.995, rank 4-8)."
    )

    def load(
        self,
        model,
        lora_name,
        strength,
        layers,
        mode,
        max_rank,
        rank_floor,
        energy_threshold,
    ):
        if strength == 0:
            return (model,)
        lora = _adapted(lora_name, layers, mode, max_rank, rank_floor, energy_threshold)
        model, _ = comfy.sd.load_lora_for_models(model, None, lora, strength, 0)
        return (model,)


NODE_CLASS_MAPPINGS = {"CharlierzLoraLoaderAdapted": LoraLoaderAdapted}
NODE_DISPLAY_NAME_MAPPINGS = {"CharlierzLoraLoaderAdapted": "Lora Loader (adapted)"}
