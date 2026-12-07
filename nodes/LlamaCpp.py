import base64
import io
import json
from typing import Any

from PIL import Image

try:
    from ..modules.llama_cpp_client import (
        BACKENDS,
        LLAMA_CPP,
        TABBYAPI,
        get_json,
        load_tabby_model,
        normalize_server_url,
        post_json,
        unload_model,
        unload_tabby_model,
    )
except ImportError:
    from modules.llama_cpp_client import (
        BACKENDS,
        LLAMA_CPP,
        TABBYAPI,
        get_json,
        load_tabby_model,
        normalize_server_url,
        post_json,
        unload_model,
        unload_tabby_model,
    )


class LlamaCppChat:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "server_url": (
                    "STRING",
                    {"default": "http://127.0.0.1:8080"},
                ),
                "model": ([""],),
                "system_prompt": (
                    "STRING",
                    {"multiline": True, "default": ""},
                ),
                "user_prompt": (
                    "STRING",
                    {"multiline": True, "default": ""},
                ),
                "reasoning": (
                    "BOOLEAN",
                    {"default": False},
                ),
                "seed": (
                    "INT",
                    {"default": -1, "min": -1, "max": 0xFFFFFFFF},
                ),
                "timeout_seconds": (
                    "INT",
                    {"default": 120, "min": 1, "max": 3600},
                ),
                "unload_after_run": (
                    "BOOLEAN",
                    {"default": False},
                ),
            },
            "optional": {
                "json_schema": (
                    "STRING",
                    {
                        "forceInput": True,
                        "tooltip": "JSON Schema for the reply; the server constrains output to it.",
                    },
                ),
                "backend": (
                    list(BACKENDS),
                    {
                        "default": LLAMA_CPP,
                        "tooltip": "tabbyapi loads the model before the request; with "
                        "unload_after_run it fails unless the model's VRAM is released.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("response", "usage_json")
    FUNCTION = "chat"
    CATEGORY = "charlierz/LLM"

    @classmethod
    def VALIDATE_INPUTS(cls, model=None):
        if model is not None and not str(model).strip():
            return "model is required"
        return True

    def chat(
        self,
        server_url,
        model,
        system_prompt,
        user_prompt,
        reasoning,
        seed,
        timeout_seconds,
        unload_after_run,
        json_schema="",
        backend=LLAMA_CPP,
    ):
        server_url = normalize_server_url(server_url)
        model = model.strip()
        if not model:
            raise ValueError("model is required")

        messages: list[dict[str, Any]] = []
        if system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})

        payload = _build_chat_payload(
            model=model,
            messages=messages,
            reasoning=reasoning,
            seed=seed,
            json_schema=json_schema,
            backend=backend,
        )
        if backend == TABBYAPI:
            return _tabby_chat(server_url, model, payload, timeout_seconds, unload_after_run)

        try:
            response = post_json(
                f"{server_url}/v1/chat/completions",
                payload,
                timeout_seconds,
            )
            content = _extract_chat_content(response)
            usage = _extract_usage(response)
            return (content, json.dumps(usage, ensure_ascii=False, indent=2))
        finally:
            if unload_after_run:
                unload_model(server_url, model, min(timeout_seconds, 60))


def _tabby_chat(server_url, model, payload, timeout_seconds, unload_after_run):
    """Load, chat, and with unload_after_run fail unless TabbyAPI released the model."""
    unload_timeout = min(timeout_seconds, 60)

    try:
        load_tabby_model(server_url, model, timeout_seconds)
        response = post_json(
            f"{server_url}/v1/chat/completions",
            payload,
            timeout_seconds,
        )
        content = _extract_chat_content(response)
        usage = _extract_usage(response)
    except Exception:
        if unload_after_run:
            try:
                unload_tabby_model(server_url, unload_timeout)
            except Exception as exc:
                print(f"[charlierz] Failed to unload TabbyAPI model {model}: {exc}")
        raise

    # A model left resident would starve the next ComfyUI model of VRAM
    if unload_after_run:
        unload_tabby_model(server_url, unload_timeout)
    return (content, json.dumps(usage, ensure_ascii=False, indent=2))


class LlamaCppVisionChat:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "server_url": (
                    "STRING",
                    {"default": "http://127.0.0.1:8080"},
                ),
                "model": ([""],),
                "system_prompt": (
                    "STRING",
                    {"multiline": True, "default": ""},
                ),
                "user_prompt": (
                    "STRING",
                    {"multiline": True, "default": "Describe this image."},
                ),
                "reasoning": (
                    "BOOLEAN",
                    {"default": False},
                ),
                "seed": (
                    "INT",
                    {"default": -1, "min": -1, "max": 0xFFFFFFFF},
                ),
                "timeout_seconds": (
                    "INT",
                    {"default": 120, "min": 1, "max": 3600},
                ),
                "unload_after_run": (
                    "BOOLEAN",
                    {"default": False},
                ),
            },
            "optional": {
                "json_schema": (
                    "STRING",
                    {
                        "forceInput": True,
                        "tooltip": "JSON Schema for the reply; the server constrains output to it.",
                    },
                ),
            },
        }

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("response", "usage_json")
    FUNCTION = "chat"
    CATEGORY = "charlierz/LLM"

    @classmethod
    def VALIDATE_INPUTS(cls, model=None):
        if model is not None and not str(model).strip():
            return "model is required"
        return True

    def chat(
        self,
        image,
        server_url,
        model,
        system_prompt,
        user_prompt,
        reasoning,
        seed,
        timeout_seconds,
        unload_after_run,
        json_schema="",
    ):
        server_url = normalize_server_url(server_url)
        model = model.strip()
        if not model:
            raise ValueError("model is required")

        _validate_model_supports_image(
            server_url,
            model,
            min(timeout_seconds, 30),
        )
        image_url = _image_to_png_data_url(image)

        messages: list[dict[str, Any]] = []
        if system_prompt.strip():
            messages.append({"role": "system", "content": system_prompt})
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_url}},
                    {"type": "text", "text": user_prompt},
                ],
            }
        )

        payload = _build_chat_payload(
            model=model,
            messages=messages,
            reasoning=reasoning,
            seed=seed,
            json_schema=json_schema,
        )

        try:
            response = post_json(
                f"{server_url}/v1/chat/completions",
                payload,
                timeout_seconds,
            )
            content = _extract_chat_content(response)
            usage = _extract_usage(response)
            return (content, json.dumps(usage, ensure_ascii=False, indent=2))
        finally:
            if unload_after_run:
                unload_model(server_url, model, min(timeout_seconds, 60))


def _build_chat_payload(
    model: str,
    messages: list[dict[str, Any]],
    reasoning: bool,
    seed: int,
    json_schema: str = "",
    backend: str = LLAMA_CPP,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "chat_template_kwargs": {"enable_thinking": reasoning},
    }
    # TabbyAPI rejects llama.cpp's reasoning field; the template flag covers it
    if backend != TABBYAPI:
        payload["reasoning"] = "on" if reasoning else "off"

    if seed >= 0:
        payload["seed"] = seed
    if json_schema and json_schema.strip():
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "response", "strict": True, "schema": json.loads(json_schema)},
        }
    return payload


def _image_to_png_data_url(image: Any) -> str:
    if len(image.shape) != 4:
        raise ValueError(
            "Expected IMAGE tensor shape [batch, height, width, channels], "
            f"got {tuple(image.shape)}"
        )

    first_image = image[0].detach().cpu().clamp(0, 1)
    array = (first_image.numpy() * 255.0).round().astype("uint8")

    if array.shape[-1] == 1:
        pil_image = Image.fromarray(array[..., 0], mode="L")
    elif array.shape[-1] == 4:
        pil_image = Image.fromarray(array, mode="RGBA")
    else:
        pil_image = Image.fromarray(array[..., :3], mode="RGB")

    buffer = io.BytesIO()
    pil_image.save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _get_llama_models_data(server_url: str, timeout_seconds: int) -> list[dict[str, Any]]:
    response = get_json(f"{server_url}/models", timeout_seconds)
    if isinstance(response, dict):
        data = response.get("data", response.get("models", []))
    else:
        data = response
    if not isinstance(data, list):
        return []
    return [item for item in data if isinstance(item, dict)]


def _get_model_name(model_info: dict[str, Any]) -> str:
    for key in ("id", "model", "name"):
        value = model_info.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _get_model_lookup_names(model_info: dict[str, Any]) -> list[str]:
    names = [_get_model_name(model_info)]
    aliases = model_info.get("aliases")
    if isinstance(aliases, list):
        names.extend(alias.strip() for alias in aliases if isinstance(alias, str))
    return [name for name in names if name]


def _validate_model_supports_image(
    server_url: str,
    model: str,
    timeout_seconds: int,
) -> None:
    models = _get_llama_models_data(server_url, timeout_seconds)
    model_names = {
        name: item for item in models for name in _get_model_lookup_names(item)
    }
    model_info = model_names.get(model)

    if model_info is None:
        available = ", ".join(model_names.keys())
        raise ValueError(
            f"Selected model '{model}' was not found in llama.cpp /models metadata. "
            f"Available models and aliases: {available or '(none)'}"
        )

    architecture = model_info.get("architecture")
    modalities = (
        architecture.get("input_modalities") if isinstance(architecture, dict) else None
    )
    if not isinstance(modalities, list) or "image" not in modalities:
        canonical_name = _get_model_name(model_info)
        alias_note = f" alias '{model}' resolves to '{canonical_name}', which"
        if model == canonical_name:
            alias_note = f" '{model}'"
        raise ValueError(
            f"Selected model{alias_note} does not advertise image input support in "
            f"/models architecture.input_modalities. Found: {modalities!r}"
        )


def _extract_usage(response: Any) -> dict[str, Any]:
    usage = response.get("usage", {}) if isinstance(response, dict) else {}
    return usage if isinstance(usage, dict) else {}


def _extract_chat_content(response: Any) -> str:
    try:
        content = response["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as e:
        raise RuntimeError(
            "llama.cpp response did not include choices[0].message.content: "
            f"{json.dumps(response, ensure_ascii=False)}"
        ) from e

    if isinstance(content, str):
        return content
    return json.dumps(content, ensure_ascii=False)


NODE_CLASS_MAPPINGS = {
    "LlamaCppChat": LlamaCppChat,
    "LlamaCppVisionChat": LlamaCppVisionChat,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LlamaCppChat": "Llama.cpp Chat",
    "LlamaCppVisionChat": "Llama.cpp Vision Chat",
}
