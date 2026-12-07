from __future__ import annotations

import types
import unittest

from modules.filename_sort import install_natural_sort, natural_key


class NaturalKeyTest(unittest.TestCase):
    def test_ignores_case(self):
        names = ["Zeta.safetensors", "alpha.safetensors", "Beta.safetensors"]
        self.assertEqual(
            sorted(names, key=natural_key),
            ["alpha.safetensors", "Beta.safetensors", "Zeta.safetensors"],
        )

    def test_orders_numbers_by_value(self):
        names = [
            "style_v10.safetensors",
            "style_v2.safetensors",
            "style_v1.safetensors",
        ]
        self.assertEqual(
            sorted(names, key=natural_key),
            ["style_v1.safetensors", "style_v2.safetensors", "style_v10.safetensors"],
        )

    def test_keeps_subfolders_together_regardless_of_case(self):
        names = [
            "wan/b.safetensors",
            "Anima/z.safetensors",
            "anima/a.safetensors",
            "Wan/a.safetensors",
        ]
        self.assertEqual(
            sorted(names, key=natural_key),
            [
                "anima/a.safetensors",
                "Anima/z.safetensors",
                "Wan/a.safetensors",
                "wan/b.safetensors",
            ],
        )

    def test_lists_folders_before_files_at_each_level(self):
        names = [
            "anima-turbo.safetensors",
            "anima/zeta.safetensors",
            "anima/char/frieren.safetensors",
            "Zimage/style.safetensors",
            "Hyper-SDXL.safetensors",
        ]
        self.assertEqual(
            sorted(names, key=natural_key),
            [
                "anima/char/frieren.safetensors",
                "anima/zeta.safetensors",
                "Zimage/style.safetensors",
                "anima-turbo.safetensors",
                "Hyper-SDXL.safetensors",
            ],
        )

    def test_names_differing_only_in_case_sort_deterministically(self):
        self.assertEqual(
            sorted(["lora.pt", "LORA.pt"], key=natural_key), ["LORA.pt", "lora.pt"]
        )
        self.assertEqual(
            sorted(["LORA.pt", "lora.pt"], key=natural_key), ["LORA.pt", "lora.pt"]
        )


class InstallTest(unittest.TestCase):
    def make_folder_paths(self):
        module = types.SimpleNamespace()
        module.filename_list_cache = {"loras": (["stale"], {}, 0.0)}
        module.get_filename_list_ = lambda folder: (
            ["b10", "B2", "a"],
            {"dir": 1.0},
            5.0,
        )
        return module

    def test_reorders_lists_and_keeps_other_fields(self):
        module = self.make_folder_paths()
        install_natural_sort(module)  # pyright: ignore[reportArgumentType]
        self.assertEqual(
            module.get_filename_list_("loras"), (["a", "B2", "b10"], {"dir": 1.0}, 5.0)
        )

    def test_clears_lists_cached_before_install(self):
        module = self.make_folder_paths()
        install_natural_sort(module)  # pyright: ignore[reportArgumentType]
        self.assertEqual(module.filename_list_cache, {})

    def test_installing_twice_wraps_once(self):
        module = self.make_folder_paths()
        install_natural_sort(module)  # pyright: ignore[reportArgumentType]
        wrapped = module.get_filename_list_
        install_natural_sort(module)  # pyright: ignore[reportArgumentType]
        self.assertIs(module.get_filename_list_, wrapped)


if __name__ == "__main__":
    unittest.main()
