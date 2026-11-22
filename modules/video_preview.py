"""In-memory video previews: frames (and audio) encoded to MP4 bytes held in RAM, never written to disk."""

import os
import re
import subprocess
import threading
import uuid
from collections import OrderedDict

MAX_PREVIEWS = 8  # older previews are dropped; a 124-frame 768² clip is a few MB

_store: "OrderedDict[str, bytes]" = OrderedDict()
_lock = threading.Lock()


def put(data: bytes) -> str:
    key = uuid.uuid4().hex
    with _lock:
        _store[key] = data
        while len(_store) > MAX_PREVIEWS:
            _store.popitem(last=False)
    return key


def get(key: str) -> bytes | None:
    with _lock:
        return _store.get(key)


def byte_range(header: str | None, size: int) -> tuple[int, int] | None:
    """Inclusive (start, end) for a single-range `Range: bytes=...` header, or None to send the whole body.

    Raises ValueError for a range that cannot be satisfied.
    """
    m = re.fullmatch(r"bytes=(\d*)-(\d*)", (header or "").strip())
    if not m or m.groups() == ("", ""):
        return None
    first, last = m.groups()
    if first == "":
        start, end = max(size - int(last), 0), size - 1
    else:
        start, end = int(first), min(int(last), size - 1) if last else size - 1
    if start >= size or start > end:
        raise ValueError(f"range {header!r} outside {size} bytes")
    return start, end


def encode_mp4(frames, fps: float, audio=None, crf: int = 20) -> bytes:
    """Encode `frames` (iterable of HxWx3 uint8 arrays) to fragmented H.264 MP4 bytes in memory.

    `audio` is (samples, sample_rate) with samples a float32 (T, channels) array, muxed as AAC. CPU encoder
    (libx264), so it never competes with a model for VRAM. No B-frames: with them the fragmented MP4 starts the
    video two frames late and audio leads by ~60 ms.
    """
    frames = iter(frames)
    first = next(frames)
    h, w = first.shape[:2]
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
           "-r", f"{fps}", "-i", "pipe:0"]
    audio_r = audio_w = None
    samples = None
    if audio is not None:
        samples, rate = audio
        audio_r, audio_w = os.pipe()
        cmd += ["-f", "f32le", "-ar", str(rate), "-ac", str(samples.shape[1]), "-i", f"pipe:{audio_r}",
                "-c:a", "aac", "-b:a", "192k", "-shortest"]
    cmd += ["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-preset", "veryfast", "-bf", "0", "-crf", str(crf),
            "-pix_fmt", "yuv420p", "-movflags", "frag_keyframe+empty_moov+default_base_moof", "-f", "mp4", "pipe:1"]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            pass_fds=(audio_r,) if audio_r is not None else ())
    if audio_r is not None:
        os.close(audio_r)
    stdin, stdout, stderr = proc.stdin, proc.stdout, proc.stderr
    assert stdin and stdout and stderr
    out, err = [], []
    readers = [threading.Thread(target=lambda: out.append(stdout.read())),
               threading.Thread(target=lambda: err.append(stderr.read()))]
    if audio_w is not None and samples is not None:
        def feed_audio():
            with os.fdopen(audio_w, "wb") as f:
                try:
                    f.write(samples.astype("<f4", copy=False).tobytes())
                except BrokenPipeError:
                    pass
        readers.append(threading.Thread(target=feed_audio))
    for t in readers:
        t.start()
    try:
        stdin.write(first.tobytes())
        for frame in frames:
            stdin.write(frame.tobytes())
        stdin.close()
    except BrokenPipeError:
        pass
    for t in readers:
        t.join()
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed: {err[0].decode(errors='replace')[-2000:]}")
    return out[0]
