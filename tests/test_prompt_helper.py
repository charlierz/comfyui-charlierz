from __future__ import annotations

import json
import os
import tempfile
import unittest
from unittest.mock import patch

from nodes.PromptHelper import PromptHelperFillRequest, _read_category_tags


class PromptHelperCategoryTagTests(unittest.TestCase):
    def test_reads_category_tags_from_configured_tag_pool_source(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            self._write(temp_dir, "appearance/hair/color.tsv", "tag\tcount\nblue_hair\t10\nred hair\t5\n")
            with patch("nodes.PromptHelper.TAG_POOLS_DIR", temp_dir):
                tags = _read_category_tags("appearance", 1)

        self.assertEqual(tags, ["blue hair"])

    def test_fill_request_can_include_category_tags_from_configured_sources(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            self._write(temp_dir, "appearance/hair/color.tsv", "tag\tcount\nblue_hair\t10\n")
            with patch("nodes.PromptHelper.TAG_POOLS_DIR", temp_dir):
                prompt, _schema = PromptHelperFillRequest().build(
                    structured_prompt="{}",
                    fill_appearance=True,
                    clear_selected_categories=False,
                    include_category_tags=True,
                    max_tags_per_category=5,
                    user_prompt="",
                )

        self.assertIn("appearance:", prompt)
        self.assertIn("blue hair", prompt)

    def test_fill_request_outputs_schema_for_selected_categories(self):
        _prompt, schema = PromptHelperFillRequest().build(
            structured_prompt="{}",
            fill_pose=True,
            fill_scene=True,
            clear_selected_categories=False,
            include_category_tags=False,
            max_tags_per_category=0,
            user_prompt="",
        )

        self.assertEqual(
            json.loads(schema),
            {
                "type": "object",
                "properties": {"pose": {"type": "string"}, "scene": {"type": "string"}},
                "required": ["pose", "scene"],
                "additionalProperties": False,
            },
        )

    def _write(self, root: str, rel_path: str, content: str) -> None:
        path = os.path.join(root, rel_path)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)


if __name__ == "__main__":
    unittest.main()
