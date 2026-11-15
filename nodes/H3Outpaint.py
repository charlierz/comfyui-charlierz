"""MiniMax H3 four-sided video outpaint producing a wide layer.

The source frames are shrunk to ``source_size`` and centred on a square
``canvas_size`` canvas. H3 fills the bands in sequential temporal windows
(sampler from TwoAbove/ComfyUI-H3VideoOutpaint, see ``h3_outpaint_core``).
Outputs the canvas at sampling resolution, trimmed to the source frame count,
the input audio unchanged, and the geometry as JSON.
"""

from __future__ import annotations

import gc
import inspect
import json
import logging

import torch

from .h3_outpaint_geometry import outpaint_geometry, pad_frames, window_stride

WINDOW_CHOICES = ["56", "73", "90", "107", "124", "141", "158", "175", "192", "global"]
AUDIO_SAMPLE_RATE = 32000


def _require_positioned_keyframes():
    import comfy.ldm.minimax.model as minimax_model

    if "latent_y" not in inspect.getsource(minimax_model):
        raise RuntimeError(
            "ComfyUI lacks positioned FL2VA keyframes (Comfy-Org/ComfyUI#16184); "
            "apply that patch before using H3 Four-Side Outpaint."
        )


def _shrink(images, size, method):
    import comfy.utils

    out = torch.empty((images.shape[0], size, size, 3), dtype=torch.uint8)
    for start in range(0, images.shape[0], 16):
        chunk = images[start : start + 16, ..., :3].movedim(-1, 1)
        chunk = comfy.utils.common_upscale(chunk, size, size, method, "disabled")
        out[start : start + chunk.shape[0]] = (
            chunk.movedim(1, -1).mul(255).round().clamp(0, 255).to(torch.uint8).cpu()
        )
    return out


def _audio_latent(audio_vae, audio, frame_count, fps):
    import comfy.audio

    from .h3_outpaint_core import _fit_waveform

    waveform = audio["waveform"][:1].to(torch.float32)
    if audio["sample_rate"] != AUDIO_SAMPLE_RATE:
        waveform = comfy.audio.resample(
            waveform, audio["sample_rate"], AUDIO_SAMPLE_RATE
        )
    if waveform.shape[1] == 1:
        waveform = waveform.repeat(1, 2, 1)
    waveform = waveform[:, :2]
    waveform = _fit_waveform(waveform, round(frame_count / fps * AUDIO_SAMPLE_RATE))
    return audio_vae.encode(waveform.movedim(1, -1))


class H3FourSideOutpaint:
    @classmethod
    def INPUT_TYPES(cls):
        import comfy.samplers

        return {
            "required": {
                "model": ("MODEL",),
                "clip": ("CLIP",),
                "video_vae": ("VAE",),
                "audio_vae": ("VAE",),
                "images": ("IMAGE", {"tooltip": "Square source frames at 24 fps."}),
                "canvas_size": (
                    "INT",
                    {"default": 1152, "min": 256, "max": 4096, "step": 32},
                ),
                "source_size": (
                    "INT",
                    {
                        "default": 768,
                        "min": 128,
                        "max": 4096,
                        "step": 16,
                        "tooltip": "Side of the shrunk, centred source inside the canvas.",
                    },
                ),
                "resize_method": (
                    ["lanczos", "area", "bicubic"],
                    {"default": "lanczos"},
                ),
                "temporal_window_frames": (WINDOW_CHOICES, {"default": "56"}),
                "window_overlap_frames": (
                    "INT",
                    {
                        "default": 22,
                        "min": 5,
                        "max": 175,
                        "step": 17,
                        "tooltip": "Frames each window re-reads from the previous one; the stride is window minus overlap. 22 matches upstream at 56-frame windows.",
                    },
                ),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                "steps": ("INT", {"default": 20, "min": 1, "max": 100}),
                "sampler_name": (
                    comfy.samplers.KSampler.SAMPLERS,
                    {"default": "res_multistep"},
                ),
                "scheduler": (
                    comfy.samplers.KSampler.SCHEDULERS,
                    {"default": "simple"},
                ),
                "prompt": ("STRING", {"default": "", "multiline": True}),
            },
            "optional": {
                "audio": (
                    "AUDIO",
                    {
                        "tooltip": "Source audio: H3 context and passed through unchanged."
                    },
                ),
            },
        }

    RETURN_TYPES = ("IMAGE", "AUDIO", "STRING")
    RETURN_NAMES = ("wide_layer", "audio", "geometry")
    FUNCTION = "outpaint"
    CATEGORY = "charlierz/video"
    DESCRIPTION = "Shrink a square video into a larger square canvas and let MiniMax H3 fill all four bands."

    def outpaint(
        self,
        model,
        clip,
        video_vae,
        audio_vae,
        images,
        canvas_size,
        source_size,
        resize_method,
        temporal_window_frames,
        seed,
        steps,
        sampler_name,
        scheduler,
        prompt,
        audio=None,
        window_overlap_frames=22,
    ):
        import comfy.model_management
        from comfy_extras.nodes_minimax_h3 import FPS, temporal_shape

        from .h3_outpaint_core import (
            _assemble_global_latent,
            _global_window_starts,
            _sample_sliding_latent,
            _spatial_generation_mask,
        )

        _require_positioned_keyframes()
        if images.shape[1] != images.shape[2]:
            raise ValueError(
                f"source frames must be square, got {images.shape[2]}x{images.shape[1]}"
            )
        geometry = outpaint_geometry(canvas_size, source_size, resize_method)
        band = geometry.band
        frame_count = int(images.shape[0])
        aligned_count = temporal_shape(frame_count)[0]

        frames = pad_frames(_shrink(images, source_size, resize_method), aligned_count)

        source_audio_latent = None
        if audio is not None:
            source_audio_latent = _audio_latent(audio_vae, audio, frame_count, FPS)

        window = (
            aligned_count
            if temporal_window_frames == "global"
            else min(int(temporal_window_frames), aligned_count)
        )
        stride = (
            window_stride(window, int(window_overlap_frames))
            if window < aligned_count
            else window
        )
        device = comfy.model_management.intermediate_device()
        spatial_mask = _spatial_generation_mask(
            canvas_size // 16,
            canvas_size // 16,
            source_size,
            source_size,
            band,
            band,
            device,
        )
        latent, window_shapes, window_specs = _assemble_global_latent(
            frames,
            frame_count,
            video_vae,
            band,
            band,
            band,
            band,
            spatial_mask,
            source_audio_latent,
            window,
            stride,
        )
        # fl2va shows each window's opening source frame to Qwen as <Picture 1>.
        conditionings = []
        for start in _global_window_starts(aligned_count, window, stride):
            frame = frames[start : start + 1].to(torch.float32).div_(255.0)
            conditionings.append(
                clip.encode_from_tokens_scheduled(clip.tokenize(prompt, images=[frame]))
            )
        sampled = _sample_sliding_latent(
            model.clone(),
            conditionings,
            latent,
            window_shapes,
            window_specs,
            video_vae,
            int(seed),
            int(steps),
            sampler_name,
            scheduler,
        )
        sampled_video, _ = sampled["samples"].unbind()
        del sampled, latent, spatial_mask, source_audio_latent, conditionings
        comfy.model_management.unload_all_models()
        gc.collect()
        comfy.model_management.soft_empty_cache()

        decoded = video_vae.decode(sampled_video)[0]
        if decoded.shape[0] != aligned_count:
            raise RuntimeError(
                f"H3 VAE decoded {decoded.shape[0]} frames; expected {aligned_count}"
            )
        wide = decoded[:frame_count].to(device="cpu", dtype=torch.float32).clamp_(0, 1)

        info = geometry.as_dict()
        info.update(
            frames=frame_count,
            aligned_frames=aligned_count,
            window_frames=window,
            window_stride=stride,
            windows=len(window_specs),
            seed=int(seed),
            steps=int(steps),
            sampler=sampler_name,
            scheduler=scheduler,
            prompt=prompt,
        )
        logging.info("[H3FourSideOutpaint] %s", json.dumps(info))
        return (wide, audio, json.dumps(info))


NODE_CLASS_MAPPINGS = {"H3FourSideOutpaint": H3FourSideOutpaint}
NODE_DISPLAY_NAME_MAPPINGS = {"H3FourSideOutpaint": "H3 Four-Side Outpaint"}
