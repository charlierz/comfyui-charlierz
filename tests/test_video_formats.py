from __future__ import annotations

import json
import unittest

from modules.video_formats import FOLDER_NAME, FORMATS_DIR, register_video_formats


class VideoFormatsTest(unittest.TestCase):
    def test_extends_the_entry_videohelpersuite_registered_first(self):
        folders = {FOLDER_NAME: ((), {".json"})}
        register_video_formats(folders)
        register_video_formats(folders)
        self.assertEqual(folders[FOLDER_NAME], ([str(FORMATS_DIR)], {".json"}))

    def test_registers_before_videohelpersuite(self):
        folders = {}
        register_video_formats(folders)
        self.assertEqual(folders[FOLDER_NAME], ([str(FORMATS_DIR)], {".json"}))

    def test_ffv1_format_tags_bt709_limited_range(self):
        spec = json.loads((FORMATS_DIR / "ffv1-bt709-mkv.json").read_text())
        args = spec["main_pass"]
        for flag, value in [
            ("-colorspace", "bt709"),
            ("-color_range", "tv"),
            ("-color_trc", "bt709"),
        ]:
            self.assertEqual(args[args.index(flag) + 1], value)
        self.assertEqual(spec["extension"], "mkv")


if __name__ == "__main__":
    unittest.main()
