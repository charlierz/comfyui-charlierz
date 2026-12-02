"""Build a filename prefix from the model and LoRAs a queued prompt uses."""

from __future__ import annotations

import hashlib
import re
from pathlib import PurePosixPath
from typing import Any

try:
    from ..modules.lora_adapt import DEFAULT_ADAPT, adapt_tag
except ImportError:
    from modules.lora_adapt import DEFAULT_ADAPT, adapt_tag

MODEL_INPUTS = ("unet_name", "ckpt_name")
DROPPED_TOKENS = {"minimax", "h3", "mmh3"}
PART_LIMIT = 48
LABEL_LIMIT = 180


class RunFilename:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "folder": ("STRING", {"default": "models"}),
            },
            "hidden": {"prompt": "PROMPT"},
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("filename_prefix",)
    FUNCTION = "build"
    CATEGORY = "charlierz/Utils"

    @classmethod
    def IS_CHANGED(cls, **_kwargs):
        # ComfyUI hides the prompt from IS_CHANGED, so the name can't be cached.
        return float("nan")

    def build(self, folder, prompt=None):
        return (run_filename(prompt or {}, folder),)


def run_filename(prompt: dict[str, Any], folder: str = "") -> str:
    """Return `folder/model__lora-strength+lora-strength` for an API prompt."""
    models: list[str] = []
    loras: list[str] = []
    tags = _adapt_tags(prompt)
    for node_id in sorted(prompt, key=_node_order):
        node = prompt[node_id]
        inputs = node.get("inputs", {})
        for key in MODEL_INPUTS:
            name = _literal(prompt, inputs.get(key))
            if isinstance(name, str) and name and name != "None":
                _append_unique(models, short_name(name))
        class_type = node.get("class_type", "")
        for name, strength, row_adapt in _node_loras(prompt, class_type, inputs):
            # Adapt Lora Stack downstream overrides the stack's own per-row settings.
            tag = tags.get(node_id) or (_row_tag(prompt, inputs) if row_adapt else None)
            suffix = f"-{tag}" if tag else ""
            _append_unique(loras, f"{short_name(name)}-{strength:g}{suffix}")

    parts = [*models, "+".join(loras)] if loras else models
    label = "__".join(part for part in parts if part) or "run"
    if len(label) > LABEL_LIMIT:
        label = _truncate(label, LABEL_LIMIT)
    folder = folder.strip().strip("/")
    return f"{folder}/{label}" if folder else label


def short_name(path: str) -> str:
    """File stem without generic MiniMax H3 tokens, capped at PART_LIMIT."""
    stem = PurePosixPath(path.replace("\\", "/")).name
    stem = re.sub(
        r"\.(safetensors|ckpt|pt|pth|bin|gguf|sft)$", "", stem, flags=re.IGNORECASE
    )
    tokens = [
        t for t in re.split(r"[_\s]+", stem) if t and t.lower() not in DROPPED_TOKENS
    ]
    name = re.sub(r"[^A-Za-z0-9.+\-_]", "_", "_".join(tokens) or stem)
    return _truncate(name, PART_LIMIT) if len(name) > PART_LIMIT else name


def _node_loras(prompt: dict[str, Any], class_type: str, inputs: dict[str, Any]):
    if class_type == "CharlierzPowerLoraStack":
        for key, value in inputs.items():
            if not key.startswith("lora_") or not isinstance(value, dict):
                continue
            name = value.get("lora")
            strength = _float(value.get("strength", 1.0))
            if value.get("on", True) and name and name != "None" and strength:
                yield name, strength, bool(value.get("adapt"))
        return
    name = _literal(prompt, inputs.get("lora_name"))
    raw = inputs.get("strength_model", inputs.get("strength"))
    strength = _float(_literal(prompt, raw)) if raw is not None else None
    if isinstance(name, str) and name and name != "None" and strength:
        yield name, strength, False


def _settings_tag(prompt: dict[str, Any], inputs: dict[str, Any]) -> str:
    settings = {k: _literal(prompt, inputs.get(k)) for k in DEFAULT_ADAPT}
    try:
        return adapt_tag(**settings)
    except (AttributeError, TypeError):
        return "adapted"


def _row_tag(prompt: dict[str, Any], stack_inputs: dict[str, Any]) -> str:
    """Tag for a stack row marked adapt: from its Lora Adapt Settings input, else the defaults."""
    link = stack_inputs.get("adapt_settings")
    if isinstance(link, list) and len(link) == 2:
        return _settings_tag(prompt, prompt.get(str(link[0]), {}).get("inputs", {}))
    return adapt_tag(**DEFAULT_ADAPT)


def _adapt_tags(prompt: dict[str, Any]) -> dict[str, str]:
    """Adapt label per node whose LoRAs load adapted: adapted loaders and stacks feeding Adapt Lora Stack."""
    tags: dict[str, str] = {}
    for node_id, node in prompt.items():
        class_type = node.get("class_type")
        if class_type not in ("CharlierzAdaptLoraStack", "CharlierzLoraLoaderAdapted"):
            continue
        inputs = node.get("inputs", {})
        tag = _settings_tag(prompt, inputs)
        if class_type == "CharlierzLoraLoaderAdapted":
            tags[node_id] = tag
            continue
        pending = [inputs.get("lora_stack")]
        while pending:
            link = pending.pop()
            if not (isinstance(link, list) and len(link) == 2):
                continue
            source_id = str(link[0])
            source = prompt.get(source_id, {})
            if source.get("class_type") == "CharlierzPowerLoraStack":
                tags[source_id] = tag
            pending.extend(source.get("inputs", {}).values())
    return tags


def _literal(prompt: dict[str, Any], value: Any) -> Any:
    """Follow a link to a primitive node's `value`; return other links as None."""
    for _ in range(8):
        if not (isinstance(value, list) and len(value) == 2):
            return value
        source = prompt.get(str(value[0]), {}).get("inputs", {})
        if "value" not in source:
            return None
        value = source["value"]
    return None


def _float(value: Any) -> float:
    try:
        return float(value or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _truncate(text: str, limit: int) -> str:
    digest = hashlib.sha1(text.encode()).hexdigest()[:4]
    return f"{text[: limit - 5]}~{digest}"


def _append_unique(items: list[str], item: str) -> None:
    if item not in items:
        items.append(item)


def _node_order(node_id: str) -> list[int]:
    return [int(p) if p.isdigit() else 0 for p in str(node_id).split(":")]


NODE_CLASS_MAPPINGS = {"CharlierzRunFilename": RunFilename}

NODE_DISPLAY_NAME_MAPPINGS = {"CharlierzRunFilename": "Run Filename"}
