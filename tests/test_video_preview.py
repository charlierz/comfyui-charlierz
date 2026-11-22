from __future__ import annotations

import json
import subprocess
import tempfile
import unittest

import numpy as np

from modules import video_preview as vp


def probe(data: bytes) -> dict:
    with tempfile.NamedTemporaryFile(suffix=".mp4") as f:  # test-only: ffprobe reads a file
        f.write(data)
        f.flush()
        out = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-show_entries",
                              "stream=codec_type,width,height,nb_read_frames,sample_rate,channels", "-of", "json",
                              f.name], capture_output=True, text=True, check=True).stdout
    return {s["codec_type"]: s for s in json.loads(out)["streams"]}


class EncodeTest(unittest.TestCase):
    def test_video_only_keeps_every_frame_and_pads_odd_size(self):
        frames = [np.full((63, 81, 3), i * 20, np.uint8) for i in range(12)]
        streams = probe(vp.encode_mp4(frames, 24))
        self.assertEqual(set(streams), {"video"})
        self.assertEqual((streams["video"]["width"], streams["video"]["height"]), (82, 64))
        self.assertEqual(int(streams["video"]["nb_read_frames"]), 12)

    def test_audio_is_muxed(self):
        frames = [np.zeros((64, 64, 3), np.uint8)] * 24
        t = np.arange(44100, dtype=np.float32) / 44100
        stereo = np.stack([np.sin(2 * np.pi * 440 * t)] * 2, axis=1) * 0.5
        streams = probe(vp.encode_mp4(frames, 24, (stereo, 44100)))
        self.assertEqual(streams["audio"]["channels"], 2)
        self.assertEqual(int(streams["video"]["nb_read_frames"]), 24)


def decode(data: bytes, *args: str) -> bytes:
    with tempfile.NamedTemporaryFile(suffix=".mp4") as f:
        f.write(data)
        f.flush()
        return subprocess.run(["ffmpeg", "-v", "error", "-i", f.name, *args, "-"], capture_output=True, check=True).stdout


class SyncTest(unittest.TestCase):
    def test_click_and_flash_play_together(self):
        fps, rate = 24, 48000
        frames = [np.full((64, 64, 3), 255 if i == 12 else 0, np.uint8) for i in range(48)]  # flash at 0.5 s
        audio = np.zeros((rate * 2, 2), np.float32)
        audio[rate // 2: rate // 2 + 48] = 0.9  # click at 0.5 s
        data = vp.encode_mp4(frames, fps, (audio, rate))
        with tempfile.NamedTemporaryFile(suffix=".mp4") as f:
            f.write(data)
            f.flush()
            pts = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "frame=pts_time",
                                  "-of", "csv=p=0", f.name], capture_output=True, text=True, check=True).stdout.split()
            audio_start = float(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries",
                                                "stream=start_time", "-of", "csv=p=0", f.name],
                                               capture_output=True, text=True, check=True).stdout)
        luma = np.frombuffer(decode(data, "-map", "0:v", "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt",
                                    "gray"), np.uint8).reshape(-1, 64 * 64).mean(1)
        sound = np.abs(np.frombuffer(decode(data, "-map", "0:a", "-f", "f32le", "-ac", "1", "-ar", str(rate)),
                                     np.float32))
        flash = float(pts[int(np.argmax(luma))])
        click = audio_start + int(np.argmax(sound > 0.3)) / rate
        self.assertLess(abs(click - flash), 0.005)


class StoreTest(unittest.TestCase):
    def test_keeps_only_the_newest_previews(self):
        keys = [vp.put(bytes([i])) for i in range(vp.MAX_PREVIEWS + 2)]
        self.assertIsNone(vp.get(keys[0]))
        self.assertIsNone(vp.get(keys[1]))
        self.assertEqual(vp.get(keys[-1]), bytes([vp.MAX_PREVIEWS + 1]))


class RangeTest(unittest.TestCase):
    def test_ranges(self):
        self.assertIsNone(vp.byte_range(None, 100))
        self.assertIsNone(vp.byte_range("bytes=-", 100))
        self.assertEqual(vp.byte_range("bytes=0-", 100), (0, 99))
        self.assertEqual(vp.byte_range("bytes=10-19", 100), (10, 19))
        self.assertEqual(vp.byte_range("bytes=90-500", 100), (90, 99))
        self.assertEqual(vp.byte_range("bytes=-30", 100), (70, 99))
        with self.assertRaises(ValueError):
            vp.byte_range("bytes=100-", 100)


if __name__ == "__main__":
    unittest.main()
