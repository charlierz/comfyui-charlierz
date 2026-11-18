"""MiniMax H3 four-sided video outpaint producing a wide layer.

The source frames are shrunk to ``source_size`` and centred on a square
``canvas_size`` canvas. H3 fills the bands in sequential temporal windows
(sampler from TwoAbove/ComfyUI-H3VideoOutpaint, see ``h3_outpaint_core``).

Two-stage use: run H3FourSideOutpaint at a low canvas and review its decoded
preview; pass or save its video latent, upscale it with
MinimaxH3LatentUpscaler3D to the final canvas, then H3OutpaintRefine pins the
full-resolution source in the centre and partially re-noises the bands.
"""

from __future__ import annotations

import contextlib
import gc
import inspect
import json
import logging
import os

import torch

from .h3_outpaint_geometry import (
    outpaint_geometry,
    pad_frames,
    vertical_bands,
    window_stride,
    without_reencode,
)

WINDOW_CHOICES = ["56", "73", "90", "107", "124", "141", "158", "175", "192", "global"]
AUDIO_SAMPLE_RATE = 32000
REFERENCE_MODES = ["after_window_frame", "references_only"]
REFERENCE_MULTIPLE = 32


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


def context_tokens(frames):
    """Latent tokens covering ``frames`` context frames (1 + 4k)."""
    if frames < 1 or (frames - 1) % 4:
        raise ValueError(f"context_frames must be 1 + 4k frames, got {frames}")
    return 1 + (frames - 1) // 4


def pin_context(video, mask, context):
    """Segment carry-over: the first tokens take the previous segment's encoded
    canvas and are pinned (mask 0), as the core pins committed windows."""
    count = context.shape[2]
    if tuple(context.shape[:2]) + tuple(context.shape[3:]) != tuple(
        video.shape[:2]
    ) + tuple(video.shape[3:]):
        raise ValueError(
            f"context latent {tuple(context.shape)} does not match the canvas latent {tuple(video.shape)}"
        )
    video = video.clone()
    mask = mask.clone()
    video[:, :, :count] = context.to(video)
    mask[:, :, :count] = 0.0
    return video, mask


def reference_size(width, height, canvas_size, multiple=REFERENCE_MULTIPLE):
    """Reference picture size: scaled down (never up) to the canvas pixel area,
    keeping its aspect, on the H3 canvas grid (as ref2va's 'match')."""
    scale = min(1.0, (canvas_size * canvas_size / (width * height)) ** 0.5)
    return tuple(
        max(multiple, round(side * scale / multiple) * multiple)
        for side in (width, height)
    )


def window_pictures(window_frame, references, mode):
    """Pictures Qwen sees for one window, in <Picture i> order.

    after_window_frame: the window's opening frame stays <Picture 1> (fl2va)
    and the references follow as <Picture 2...>. references_only: the
    references are <Picture 1...>; the source still conditions as keyframes.
    """
    if mode not in REFERENCE_MODES:
        raise ValueError(
            f"reference_mode must be one of {REFERENCE_MODES}, got {mode!r}"
        )
    if mode == "references_only" and references:
        return list(references)
    return [window_frame, *references]


def with_references(conditioning, blocks):
    """Attach encoded reference blocks (DiT ref tokens) to every conditioning entry."""
    if not blocks:
        return conditioning
    return [[c[0], {**c[1], "minimax_refs": list(blocks)}] for c in conditioning]


def _encode_references(video_vae, references, canvas_size):
    """Resize each reference picture once; return (pictures, ref blocks)."""
    import comfy.utils

    pictures, blocks = [], []
    if references is None:
        return pictures, blocks
    for image in references:
        height, width = int(image.shape[0]), int(image.shape[1])
        tw, th = reference_size(width, height, canvas_size)
        resized = (
            comfy.utils.common_upscale(
                image[None, ..., :3].movedim(-1, 1), tw, th, "lanczos", "disabled"
            )
            .movedim(1, -1)
            .clamp(0, 1)
        )
        pictures.append(resized)
        blocks.append(
            {
                "kind": "image",
                "latent_h": th // 16,
                "latent_w": tw // 16,
                "latent": video_vae.encode(resized),
            }
        )
    return pictures, blocks


def fill_masked(video, mask, init):
    """Where the noise mask is free (> 0), take ``init``; keep pinned source tokens."""
    if tuple(init.shape) != tuple(video.shape):
        raise ValueError(
            f"init latent {tuple(init.shape)} does not match the canvas latent "
            f"{tuple(video.shape)}; upscale stage 1 to canvas_size first"
        )
    return torch.where(mask > 0, init.to(video), video)


def _run_outpaint(
    model,
    clip,
    video_vae,
    audio_vae,
    images,
    audio,
    canvas_size,
    source_size,
    resize_method,
    temporal_window_frames,
    window_overlap_frames,
    seed,
    steps,
    sampler_name,
    scheduler,
    prompt,
    init_video=None,
    denoise=1.0,
    context_frames=None,
    source_offset_y=0,
    reference_images=None,
    reference_mode="after_window_frame",
    reencode=True,
):
    """Shared sampler for both stages. Returns (wide frames, video latent, info).

    ``context_frames``: the previous segment's last canvas frames (1 + 4k),
    which must equal this segment's first frames; they are encoded and pinned
    so the segment continues the previous one.

    ``reference_images``: ref2va pictures (e.g. a character sheet) shown to
    Qwen and attached as reference tokens to every window; needs a hybrid
    fl2va/ref2va model. See ``window_pictures`` for ``reference_mode``.
    """
    import comfy.model_management
    import comfy.nested_tensor
    from comfy_extras.nodes_minimax_h3 import FPS, temporal_shape

    from . import h3_outpaint_core
    from .h3_outpaint_core import (
        _assemble_global_latent,
        _global_window_starts,
        _spatial_generation_mask,
    )

    _require_positioned_keyframes()
    if images.shape[1] != images.shape[2]:
        raise ValueError(
            f"source frames must be square, got {images.shape[2]}x{images.shape[1]}"
        )
    geometry = outpaint_geometry(canvas_size, source_size, resize_method)
    band = geometry.band
    top, bottom = vertical_bands(band, int(source_offset_y))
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
        top,
        device,
    )
    latent, window_shapes, window_specs = _assemble_global_latent(
        frames,
        frame_count,
        video_vae,
        band,
        top,
        band,
        bottom,
        spatial_mask,
        source_audio_latent,
        window,
        stride,
    )
    if init_video is not None:
        video, audio_latent = latent["samples"].unbind()
        video_mask, _ = latent["noise_mask"].unbind()
        video = fill_masked(video, video_mask, init_video)
        latent["samples"] = comfy.nested_tensor.NestedTensor((video, audio_latent))
    if context_frames is not None:
        count = int(context_frames.shape[0])
        if count > frame_count:
            raise ValueError(
                f"context_frames {count} exceed the segment's {frame_count} frames"
            )
        if tuple(context_frames.shape[1:3]) != (canvas_size, canvas_size):
            raise ValueError(
                f"context frames must be {canvas_size}^2 canvas frames, got {tuple(context_frames.shape[1:3])}"
            )
        tokens = context_tokens(count)
        encoded = video_vae.encode(context_frames[..., :3].to(torch.float32))[
            :, :, :tokens
        ]
        video, audio_latent = latent["samples"].unbind()
        video_mask, audio_mask = latent["noise_mask"].unbind()
        video, video_mask = pin_context(video, video_mask, encoded)
        latent["samples"] = comfy.nested_tensor.NestedTensor((video, audio_latent))
        latent["noise_mask"] = comfy.nested_tensor.NestedTensor(
            (video_mask, audio_mask)
        )
    # fl2va shows each window's opening source frame to Qwen as <Picture 1>.
    ref_pictures, ref_blocks = _encode_references(
        video_vae, reference_images, canvas_size
    )
    conditionings = []
    for start in _global_window_starts(aligned_count, window, stride):
        frame = frames[start : start + 1].to(torch.float32).div_(255.0)
        pictures = window_pictures(frame, ref_pictures, reference_mode)
        conditionings.append(
            with_references(
                clip.encode_from_tokens_scheduled(
                    clip.tokenize(prompt, images=pictures)
                ),
                ref_blocks,
            )
        )
    skip = contextlib.nullcontext() if reencode else without_reencode(h3_outpaint_core)
    with skip:
        sampled = h3_outpaint_core._sample_sliding_latent(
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
            float(denoise),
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
        context_frames=0 if context_frames is None else int(context_frames.shape[0]),
        source_offset_y=int(source_offset_y),
        references=len(ref_blocks),
        reference_mode=reference_mode if ref_blocks else None,
        reencode=bool(reencode),
        band_top=top,
        band_bottom=bottom,
        window_frames=window,
        window_stride=stride,
        windows=len(window_specs),
        seed=int(seed),
        steps=int(steps),
        denoise=float(denoise),
        sampler=sampler_name,
        scheduler=scheduler,
        prompt=prompt,
    )
    return wide, sampled_video.to("cpu"), info


def _save_latent(video_latent, info, prefix):
    import folder_paths
    import safetensors.torch

    full_dir, name, counter, subfolder, _ = folder_paths.get_save_image_path(
        prefix, folder_paths.get_output_directory()
    )
    path = os.path.join(full_dir, f"{name}_{counter:05}.safetensors")
    safetensors.torch.save_file(
        {"latent": video_latent.contiguous()},
        path,
        metadata={"h3_outpaint": json.dumps(info)},
    )
    return os.path.relpath(path, folder_paths.get_output_directory())


def _common_inputs():
    import comfy.samplers

    return {
        "model": ("MODEL",),
        "clip": ("CLIP",),
        "video_vae": ("VAE",),
        "audio_vae": ("VAE",),
        "images": ("IMAGE", {"tooltip": "Square source frames at 24 fps."}),
        "canvas_size": ("INT", {"default": 1152, "min": 256, "max": 4096, "step": 32}),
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
        "resize_method": (["lanczos", "area", "bicubic"], {"default": "lanczos"}),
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
        "scheduler": (comfy.samplers.KSampler.SCHEDULERS, {"default": "simple"}),
        "prompt": ("STRING", {"default": "", "multiline": True}),
    }


OFFSET_INPUT = (
    "INT",
    {
        "default": 0,
        "min": -2048,
        "max": 2048,
        "step": 16,
        "tooltip": "Asymmetric placement: source centre this many px below the canvas centre (negative: above). Refine: use stage-1 offset x canvas ratio.",
    },
)

CONTEXT_INPUT = (
    "IMAGE",
    {
        "tooltip": "Segmented runs: the previous segment's last canvas frames (1 + 4k, e.g. 21), equal to this segment's first frames. They are pinned so the segment continues it.",
    },
)

AUDIO_INPUT = (
    "AUDIO",
    {"tooltip": "Source audio: H3 context and passed through unchanged."},
)

REFERENCE_INPUTS = {
    "reference_images": (
        "IMAGE",
        {
            "tooltip": "ref2va pictures (batch), e.g. a character sheet, attached to every window. Needs a hybrid fl2va/ref2va model; cite them in the prompt as <Picture i>.",
        },
    ),
    "reference_mode": (
        REFERENCE_MODES,
        {
            "default": "after_window_frame",
            "tooltip": "after_window_frame: window frame is <Picture 1>, references <Picture 2...>. references_only: references are <Picture 1...>.",
        },
    ),
}


REENCODE_INPUT = (
    "BOOLEAN",
    {
        "default": True,
        "tooltip": "Round-trip each window's generated tokens through the VAE before committing (upstream). Off skips it: faster, one lossy round trip fewer, may drift.",
    },
)


class H3FourSideOutpaint:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": _common_inputs(),
            "optional": {
                "audio": AUDIO_INPUT,
                "latent_prefix": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "If set, also save the video latent under the output directory for a later H3 Outpaint Refine run.",
                    },
                ),
                "context_frames": CONTEXT_INPUT,
                "source_offset_y": OFFSET_INPUT,
                **REFERENCE_INPUTS,
                "reencode_windows": REENCODE_INPUT,
            },
        }

    RETURN_TYPES = ("IMAGE", "AUDIO", "STRING", "LATENT")
    RETURN_NAMES = ("wide_layer", "audio", "geometry", "video_latent")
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
        latent_prefix="",
        context_frames=None,
        source_offset_y=0,
        reference_images=None,
        reference_mode="after_window_frame",
        reencode_windows=True,
    ):
        wide, video_latent, info = _run_outpaint(
            model,
            clip,
            video_vae,
            audio_vae,
            images,
            audio,
            canvas_size,
            source_size,
            resize_method,
            temporal_window_frames,
            window_overlap_frames,
            seed,
            steps,
            sampler_name,
            scheduler,
            prompt,
            context_frames=context_frames,
            source_offset_y=source_offset_y,
            reference_images=reference_images,
            reference_mode=reference_mode,
            reencode=reencode_windows,
        )
        if latent_prefix:
            info["latent_file"] = _save_latent(video_latent, info, latent_prefix)
        logging.info("[H3FourSideOutpaint] %s", json.dumps(info))
        return (wide, audio, json.dumps(info), {"samples": video_latent})


class H3OutpaintRefine:
    @classmethod
    def INPUT_TYPES(cls):
        inputs = _common_inputs()
        inputs["steps"] = ("INT", {"default": 8, "min": 1, "max": 100})
        inputs["upscaled_latent"] = (
            "LATENT",
            {
                "tooltip": "Stage-1 video latent upscaled to canvas_size (MinimaxH3LatentUpscaler3D)."
            },
        )
        inputs["denoise"] = (
            "FLOAT",
            {"default": 0.5, "min": 0.05, "max": 1.0, "step": 0.05},
        )
        return {
            "required": inputs,
            "optional": {
                "audio": AUDIO_INPUT,
                "context_frames": CONTEXT_INPUT,
                "source_offset_y": OFFSET_INPUT,
                **REFERENCE_INPUTS,
                "reencode_windows": REENCODE_INPUT,
            },
        }

    RETURN_TYPES = ("IMAGE", "AUDIO", "STRING")
    RETURN_NAMES = ("wide_layer", "audio", "geometry")
    FUNCTION = "refine"
    CATEGORY = "charlierz/video"
    DESCRIPTION = "Refine an upscaled stage-1 outpaint latent at full canvas, re-pinning the full-resolution source in the centre."

    def refine(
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
        window_overlap_frames,
        seed,
        steps,
        sampler_name,
        scheduler,
        prompt,
        upscaled_latent,
        denoise,
        audio=None,
        context_frames=None,
        source_offset_y=0,
        reference_images=None,
        reference_mode="after_window_frame",
        reencode_windows=True,
    ):
        wide, _, info = _run_outpaint(
            model,
            clip,
            video_vae,
            audio_vae,
            images,
            audio,
            canvas_size,
            source_size,
            resize_method,
            temporal_window_frames,
            window_overlap_frames,
            seed,
            steps,
            sampler_name,
            scheduler,
            prompt,
            init_video=upscaled_latent["samples"],
            denoise=denoise,
            context_frames=context_frames,
            source_offset_y=source_offset_y,
            reference_images=reference_images,
            reference_mode=reference_mode,
            reencode=reencode_windows,
        )
        logging.info("[H3OutpaintRefine] %s", json.dumps(info))
        return (wide, audio, json.dumps(info))


class H3OutpaintLoadLatent:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "latent_file": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "Path relative to the output directory, as reported in stage-1 geometry.",
                    },
                )
            }
        }

    RETURN_TYPES = ("LATENT", "STRING")
    RETURN_NAMES = ("video_latent", "geometry")
    FUNCTION = "load"
    CATEGORY = "charlierz/video"

    def load(self, latent_file):
        import folder_paths
        import safetensors

        path = os.path.join(folder_paths.get_output_directory(), latent_file)
        with safetensors.safe_open(path, framework="pt") as f:
            video = f.get_tensor("latent")
            meta = (f.metadata() or {}).get("h3_outpaint", "{}")
        return ({"samples": video}, meta)


NODE_CLASS_MAPPINGS = {
    "H3FourSideOutpaint": H3FourSideOutpaint,
    "H3OutpaintRefine": H3OutpaintRefine,
    "H3OutpaintLoadLatent": H3OutpaintLoadLatent,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "H3FourSideOutpaint": "H3 Four-Side Outpaint",
    "H3OutpaintRefine": "H3 Outpaint Refine",
    "H3OutpaintLoadLatent": "H3 Outpaint Load Latent",
}
