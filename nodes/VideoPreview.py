from ..modules import video_preview


class CharlierzVideoPreview:
    """Shows IMAGE frames as a looping video on the node, with audio on hover. Nothing is saved to disk."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "frame_rate": ("FLOAT", {"default": 24.0, "min": 1.0, "max": 240.0, "step": 1.0}),
            },
            "optional": {"audio": ("AUDIO",)},
        }

    RETURN_TYPES = ()
    FUNCTION = "preview"
    OUTPUT_NODE = True
    CATEGORY = "charlierz/video"

    def preview(self, images, frame_rate, audio=None):
        frames = ((f * 255).round().clamp(0, 255).byte().cpu().numpy() for f in images)
        track = None
        if audio is not None:
            samples = audio["waveform"][0].float().cpu().numpy().T  # (channels, T) -> (T, channels)
            track = (samples, int(audio["sample_rate"]))
        key = video_preview.put(video_preview.encode_mp4(frames, frame_rate, track))
        return {"ui": {"charlierz_video": [{"id": key}]}}


try:
    import server
    from aiohttp import web

    @server.PromptServer.instance.routes.get("/charlierz/video_preview/{key}")
    async def _serve_preview(request):
        data = video_preview.get(request.match_info["key"])
        if data is None:
            return web.Response(status=404)
        headers = {"Accept-Ranges": "bytes", "Cache-Control": "no-store"}
        try:
            span = video_preview.byte_range(request.headers.get("Range"), len(data))
        except ValueError:
            return web.Response(status=416, headers={"Content-Range": f"bytes */{len(data)}"})
        if span is None:
            return web.Response(body=data, content_type="video/mp4", headers=headers)
        start, end = span
        headers["Content-Range"] = f"bytes {start}-{end}/{len(data)}"
        return web.Response(status=206, body=data[start:end + 1], content_type="video/mp4", headers=headers)
except (ImportError, AttributeError):  # outside a running ComfyUI server (tests)
    pass


NODE_CLASS_MAPPINGS = {"CharlierzVideoPreview": CharlierzVideoPreview}
NODE_DISPLAY_NAME_MAPPINGS = {"CharlierzVideoPreview": "Video Preview (in memory)"}
