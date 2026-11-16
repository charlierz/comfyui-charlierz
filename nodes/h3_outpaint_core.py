"""H3 sliding-window outpaint sampling, derived from TwoAbove/ComfyUI-H3VideoOutpaint.

Upstream commit 59b51eff76e58ff06e9908c98d1d2df22c465a1e (nodes.py), functions
copied verbatim except two changes: the window stride is a parameter
(upstream fixes it at 34 frames), threaded through the three window helpers,
and _sample_sliding_latent takes a denoise (upstream always samples at 1.0)
so a refine pass can partially re-noise an upscaled latent.
Not auto-formatted, to keep diffs against upstream minimal. Requires Comfy-Org/ComfyUI#16184 (positioned keyframes).

Upstream license:

    MIT License

    Copyright (c) 2026

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.
"""

import comfy.ldm.minimax.model
import comfy.model_management
import comfy.nested_tensor
import comfy.sample
import node_helpers
import torch
from comfy_extras.nodes_minimax_h3 import AUDIO_LATENT_FPS, FPS, temporal_shape

CONTEXT_FRAMES = 17
CONTEXT_LATENT_T = 5
WINDOW_STRIDE_FRAMES = 2 * CONTEXT_FRAMES
SEAM_TONE_ROWS = 4


def _fit_waveform(waveform, sample_count):
    if waveform.shape[-1] == sample_count:
        return waveform
    fitted = waveform.new_zeros((*waveform.shape[:-1], sample_count))
    copied = min(waveform.shape[-1], sample_count)
    fitted[..., :copied].copy_(waveform[..., :copied])
    return fitted


def _global_window_starts(frame_count, window_frames, stride=WINDOW_STRIDE_FRAMES):
    if frame_count == window_frames:
        return [0]
    if window_frames <= stride or stride % CONTEXT_FRAMES:
        raise ValueError(
            f"H3 window size {window_frames} cannot preserve temporal overlap."
        )
    final_start = frame_count - window_frames
    if final_start < 0 or final_start % CONTEXT_FRAMES:
        raise ValueError(
            f"H3 global frame count {frame_count} cannot be covered by "
            f"{window_frames}-frame phase-aligned windows."
        )
    return sorted(
        {0, final_start, *range(0, final_start + 1, stride)}
    )


def _global_window_specs(frame_count, window_frames, stride=WINDOW_STRIDE_FRAMES):
    _, window_video_t, window_audio_t = temporal_shape(window_frames)
    _, _, global_audio_t = temporal_shape(frame_count)
    final_start = frame_count - window_frames
    specs = []
    for frame_start in _global_window_starts(frame_count, window_frames, stride):
        video_start = frame_start // CONTEXT_FRAMES * CONTEXT_LATENT_T
        audio_start = (
            global_audio_t - window_audio_t
            if frame_start == final_start
            else round(frame_start / FPS * AUDIO_LATENT_FPS)
        )
        specs.append((frame_start, video_start, audio_start))
    return specs, window_video_t, window_audio_t


def _pinned_span(offset, source_tokens, latent_tokens):
    # The encoder folds whatever lies past the source edge into the outermost
    # latent row, so pinning a band-facing edge row makes the model render that
    # context (a border, or replicated rows). Leave it free; its real pixels
    # are feathered back after decode.
    start = offset + (offset > 0)
    stop = offset + source_tokens - (offset + source_tokens < latent_tokens)
    return start, stop


def _spatial_generation_mask(latent_h, latent_w, source_h, source_w, left, top, device):
    mask = torch.ones((1, 1, latent_h, latent_w), dtype=torch.float32, device=device)
    y0, y1 = _pinned_span(top // 16, source_h // 16, latent_h)
    x0, x1 = _pinned_span(left // 16, source_w // 16, latent_w)
    mask[:, :, y0:y1, x0:x1] = 0.0
    return mask


def _seam_offset(generated, source):
    # One RGB correction per frame; column-wise offsets imprint seam detail
    # through the band as stripes.
    return generated.mean((1, 2), keepdim=True) - source.mean((1, 2), keepdim=True)


def _match_band_tone(frames, source, start, stop, free_start, free_stop, axis):
    # The model renders each band with its own tone. Measure the step between
    # the real source rows and the generated rows across the seam and ramp it
    # out of the band; the free rows are corrected in full since the feathered
    # composite hands over to them.
    f = frames.movedim(axis, 1)
    s = source.movedim(axis, 1)
    rows = SEAM_TONE_ROWS
    if start > 0:
        offset = _seam_offset(f[:, start - rows : start], s[:, :rows])
        ramp = torch.cat(
            (torch.arange(1, start + 1, dtype=f.dtype).div_(start), torch.ones(free_start))
        )
        f[:, : start + free_start].sub_(offset * ramp.view(1, -1, 1, 1))
    tail = f.shape[1] - stop
    if tail > 0:
        offset = _seam_offset(f[:, stop : stop + rows], s[:, -rows:])
        ramp = torch.cat(
            (torch.ones(free_stop), torch.arange(tail, 0, -1, dtype=f.dtype).div_(tail))
        )
        f[:, stop - free_stop :].sub_(offset * ramp.view(1, -1, 1, 1))


def _source_weight(height, width, top, bottom, left, right):
    # Real source pixels replace the decode, except on the free rows facing a
    # band, where they fade into the decode so the seam stays a single
    # decoder-continuous image.
    rows = torch.ones(height)
    cols = torch.ones(width)
    if top:
        rows[:top] = torch.linspace(0, 1, top)
    if bottom:
        rows[-bottom:] = torch.linspace(1, 0, bottom)
    if left:
        cols[:left] = torch.linspace(0, 1, left)
    if right:
        cols[-right:] = torch.linspace(1, 0, right)
    rows = rows.square() * (3 - 2 * rows)
    cols = cols.square() * (3 - 2 * cols)
    return (rows.view(-1, 1) * cols.view(1, -1)).unsqueeze(-1)


def _observed_video_tokens(frame_count, latent_t):
    observed_frames = 0
    for token_index in range(latent_t):
        span = comfy.ldm.minimax.model.FRAME_PER_TOKEN[
            token_index % len(comfy.ldm.minimax.model.FRAME_PER_TOKEN)
        ]
        if observed_frames + span > frame_count:
            return token_index
        observed_frames += span
    return latent_t


def _assemble_global_latent(
    source_frames,
    source_frame_count,
    video_vae,
    left,
    top,
    right,
    bottom,
    spatial_mask,
    source_audio_latent,
    denoise_window_frames,
    stride=WINDOW_STRIDE_FRAMES,
):
    aligned_count = int(source_frames.shape[0])
    _, global_video_t, global_audio_t = temporal_shape(aligned_count)
    specs, window_video_t, window_audio_t = _global_window_specs(
        aligned_count, denoise_window_frames, stride
    )
    latent_height = (source_frames.shape[1] + top + bottom) // 16
    latent_width = (source_frames.shape[2] + left + right) // 16
    video_shape = (1, 24, global_video_t, latent_height, latent_width)
    audio_shape = (1, 32, 2, global_audio_t)
    window_shapes = [
        (1, 24, window_video_t, latent_height, latent_width),
        (1, 32, 2, window_audio_t),
    ]
    accumulate_device = comfy.model_management.intermediate_device()

    source_y = top // 16
    source_x = left // 16
    source_input = source_frames.to(torch.float32).div_(255.0)
    source_latent = video_vae.encode(source_input)
    del source_input

    observed_video_t = _observed_video_tokens(source_frame_count, global_video_t)
    source_shape = (
        1,
        24,
        global_video_t,
        source_frames.shape[1] // 16,
        source_frames.shape[2] // 16,
    )
    if tuple(source_latent.shape) != source_shape:
        raise RuntimeError(
            f"H3 source VAE produced {tuple(source_latent.shape)}, "
            f"expected {source_shape}."
        )
    source_latent = source_latent.to(accumulate_device)
    video = source_latent.new_zeros(video_shape)
    video[
        :,
        :,
        :,
        source_y : source_y + source_latent.shape[-2],
        source_x : source_x + source_latent.shape[-1],
    ].copy_(source_latent)

    audio = torch.zeros(audio_shape, dtype=torch.float32, device=accumulate_device)
    source_audio_condition = None
    observed_audio_t = 0
    if source_audio_latent is not None:
        if tuple(source_audio_latent.shape[:-1]) != audio_shape[:-1]:
            raise RuntimeError(
                f"H3 audio VAE produced {tuple(source_audio_latent.shape)}, "
                f"expected [1, 32, 2, T]."
            )
        observed_audio_t = min(source_audio_latent.shape[-1], global_audio_t)
        audio[..., :observed_audio_t].copy_(
            source_audio_latent[..., :observed_audio_t].to(accumulate_device)
        )
        source_audio_condition = source_audio_latent[
            ..., :observed_audio_t
        ].to(accumulate_device)

    def temporal_mask(mask):
        mask = (
            mask.to(accumulate_device)
            .unsqueeze(2)
            .expand(1, 1, global_video_t, -1, -1)
            .clone()
        )
        mask[:, :, observed_video_t:] = 1.0
        return mask

    audio_mask = torch.ones(
        (1, 1, 2, global_audio_t),
        dtype=torch.float32,
        device=accumulate_device,
    )
    audio_mask[..., :observed_audio_t] = 0.0
    # The DiT patchifies 2x2 latent tokens, so the keyframe is the
    # patch-aligned interior of the pinned source rows.
    y0, y1 = _pinned_span(source_y, source_latent.shape[-2], latent_height)
    x0, x1 = _pinned_span(source_x, source_latent.shape[-1], latent_width)
    key_y0 = (y0 + 1) // 2 * 2 - source_y
    key_x0 = (x0 + 1) // 2 * 2 - source_x
    key_y1 = y1 // 2 * 2 - source_y
    key_x1 = x1 // 2 * 2 - source_x
    latent = {
        "samples": comfy.nested_tensor.NestedTensor((video, audio)),
        "noise_mask": comfy.nested_tensor.NestedTensor(
            (temporal_mask(spatial_mask), audio_mask)
        ),
        "source_keyframe": {
            "latent": source_latent[
                :, :, :observed_video_t, key_y0:key_y1, key_x0:key_x1
            ].contiguous(),
            "audio_latent": source_audio_condition,
            "latent_y": source_y + key_y0,
            "latent_x": source_x + key_x0,
            "resolved_frame_index": 0,
        },
    }
    return latent, window_shapes, specs


def _reencode_generated(video_vae, sampled_video, window_video_mask):
    # Committed latents feed the next window as hard ground truth. Model
    # output drifts off the encoder manifold and that drift compounds window
    # to window, so round-trip the generated tokens through the VAE first.
    frames = video_vae.decode(sampled_video)[0]
    clean = video_vae.encode(frames).to(
        device=sampled_video.device, dtype=sampled_video.dtype
    )
    return torch.where(window_video_mask > 0, clean, sampled_video)


def _sample_sliding_latent(
    model,
    conditionings,
    latent,
    window_shapes,
    window_specs,
    video_vae,
    seed,
    steps,
    sampler_name,
    scheduler,
    denoise=1.0,
):
    global_video, global_audio = latent["samples"].unbind()
    global_video_mask, global_audio_mask = latent["noise_mask"].unbind()
    global_video_noise, global_audio_noise = comfy.sample.prepare_noise(
        latent["samples"], seed
    ).unbind()
    source_keyframe = latent["source_keyframe"]
    source_video = source_keyframe["latent"]
    source_audio = source_keyframe["audio_latent"]
    window_video_t = window_shapes[0][2]
    window_audio_t = window_shapes[1][3]
    committed_video_stop = 0
    committed_audio_stop = 0

    for conditioning, (_, video_start, audio_start) in zip(
        conditionings, window_specs, strict=True
    ):
        video_stop = video_start + window_video_t
        audio_stop = audio_start + window_audio_t
        video_overlap = max(0, committed_video_stop - video_start)
        audio_overlap = max(0, committed_audio_stop - audio_start)
        source_video_stop = min(video_stop, source_video.shape[2])
        source_audio_stop = (
            min(audio_stop, source_audio.shape[-1])
            if source_audio is not None else audio_start
        )
        window_video = global_video[:, :, video_start:video_stop].contiguous()
        window_audio = global_audio[..., audio_start:audio_stop].contiguous()
        window_video_mask = global_video_mask[:, :, video_start:video_stop].clone()
        window_audio_mask = global_audio_mask[..., audio_start:audio_stop].clone()
        window_noise = comfy.nested_tensor.NestedTensor(
            (
                global_video_noise[:, :, video_start:video_stop].contiguous(),
                global_audio_noise[..., audio_start:audio_stop].contiguous(),
            )
        )
        keyframes = []
        if video_start < source_video_stop or (
            source_audio is not None and audio_start < source_audio_stop
        ):
            keyframes.append(
                {
                    "latent": source_video[:, :, video_start:source_video_stop].contiguous()
                    if video_start < source_video_stop else None,
                    "audio_latent": source_audio[..., audio_start:source_audio_stop].contiguous()
                    if source_audio is not None and audio_start < source_audio_stop
                    else None,
                    "latent_y": source_keyframe["latent_y"],
                    "latent_x": source_keyframe["latent_x"],
                    "resolved_frame_index": 0,
                }
            )
        if video_overlap or audio_overlap:
            window_video_mask[:, :, :video_overlap] = 0.0
            window_audio_mask[..., :audio_overlap] = 0.0
            keyframes.append(
                {
                    "latent": global_video[
                        :, :, video_start:committed_video_stop
                    ].contiguous(),
                    "audio_latent": global_audio[
                        ..., audio_start:committed_audio_stop
                    ].contiguous(),
                    "resolved_frame_index": 0,
                }
            )
        conditioned = node_helpers.conditioning_set_values(
            conditioning, {"minimax_keyframes": keyframes}
        )
        sampled = comfy.sample.sample(
            model,
            window_noise,
            steps,
            1.0,
            sampler_name,
            scheduler,
            conditioned,
            conditioned,
            comfy.nested_tensor.NestedTensor((window_video, window_audio)),
            denoise=denoise,
            noise_mask=comfy.nested_tensor.NestedTensor(
                (window_video_mask, window_audio_mask)
            ),
            seed=seed,
        )
        sampled_video, sampled_audio = sampled.unbind()
        sampled_video = _reencode_generated(
            video_vae, sampled_video, window_video_mask
        )
        commit_video_start = max(committed_video_stop, video_start)
        commit_audio_start = max(committed_audio_stop, audio_start)
        global_video[:, :, commit_video_start:video_stop].copy_(
            sampled_video[:, :, commit_video_start - video_start:]
        )
        global_audio[..., commit_audio_start:audio_stop].copy_(
            sampled_audio[..., commit_audio_start - audio_start:]
        )
        committed_video_stop = video_stop
        committed_audio_stop = audio_stop

    return {
        "samples": comfy.nested_tensor.NestedTensor(
            (global_video, global_audio)
        )
    }
