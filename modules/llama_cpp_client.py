from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any

LLAMA_CPP = "llama.cpp"
TABBYAPI = "tabbyapi"
BACKENDS = (LLAMA_CPP, TABBYAPI)


def normalize_server_url(server_url: str) -> str:
    server_url = server_url.strip().rstrip("/")
    if not server_url:
        raise ValueError("server_url is required")
    return server_url


def get_json(url: str, timeout_seconds: int = 10) -> Any:
    try:
        with urllib.request.urlopen(url, timeout=timeout_seconds) as response:
            text = response.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"llama.cpp server returned HTTP {e.code}: {body}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"Failed to reach llama.cpp server: {e.reason}") from e

    if not text:
        return {}
    return json.loads(text)


def post_json(url: str, payload: dict[str, Any], timeout_seconds: int = 60) -> Any:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            text = response.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"llama.cpp server returned HTTP {e.code}: {body}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"Failed to reach llama.cpp server: {e.reason}") from e

    if not text:
        return {}
    return json.loads(text)


def unload_model(server_url: str, model: str, timeout_seconds: int = 60) -> Any:
    """Unload a model, swallowing errors so they don't mask the original call."""
    try:
        return post_json(
            f"{normalize_server_url(server_url)}/models/unload",
            {"model": model},
            timeout_seconds,
        )
    except Exception as exc:
        print(f"[charlierz] Failed to unload model {model}: {exc}")
        return None


def list_models(server_url: str, backend: str = LLAMA_CPP, timeout_seconds: int = 10) -> Any:
    path = "/v1/models" if backend == TABBYAPI else "/models"
    return get_json(f"{normalize_server_url(server_url)}{path}", timeout_seconds)


def load_tabby_model(server_url: str, model: str, timeout_seconds: int = 300) -> None:
    """Load a model on TabbyAPI and wait until its load stream reports finished.

    Load options (context, cache) come from the model folder's tabby_config.yml.
    """
    request = urllib.request.Request(
        f"{normalize_server_url(server_url)}/v1/model/load",
        data=json.dumps({"model_name": model}).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )
    finished = False
    try:
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            for raw in response:
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                event = json.loads(line[5:])
                if event.get("error"):
                    raise RuntimeError(f"TabbyAPI failed to load {model}: {event['error']}")
                finished = finished or event.get("status") == "finished"
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"TabbyAPI load returned HTTP {e.code}: {body}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"Failed to reach TabbyAPI: {e.reason}") from e
    if not finished:
        raise RuntimeError(f"TabbyAPI load of {model} ended without finishing")


def unload_tabby_model(server_url: str, timeout_seconds: int = 60) -> None:
    """Unload TabbyAPI's model and confirm none is resident, so its VRAM is free."""
    server_url = normalize_server_url(server_url)
    if tabby_loaded_model(server_url, timeout_seconds) is None:
        return
    post_json(f"{server_url}/v1/model/unload", {}, timeout_seconds)
    remaining = tabby_loaded_model(server_url, timeout_seconds)
    if remaining is not None:
        raise RuntimeError(f"TabbyAPI still has {remaining} loaded after unload")


def tabby_loaded_model(server_url: str, timeout_seconds: int = 10) -> str | None:
    """Return the loaded model's name, or None when TabbyAPI has no model."""
    try:
        with urllib.request.urlopen(
            f"{normalize_server_url(server_url)}/v1/model", timeout=timeout_seconds
        ) as response:
            return json.loads(response.read().decode("utf-8")).get("id", "")
    except urllib.error.HTTPError as e:
        if e.code == 503:
            return None
        raise RuntimeError(f"TabbyAPI returned HTTP {e.code} for /v1/model") from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"Failed to reach TabbyAPI: {e.reason}") from e
