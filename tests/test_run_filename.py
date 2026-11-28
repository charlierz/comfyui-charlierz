from __future__ import annotations

import unittest

from nodes.RunFilename import RunFilename, run_filename

UNET = "h3/dasiwa_minimax_h3_ref2va_v5xs_pruned_graviton_int8_row-wise_convrot_runtime_mixed.safetensors"
LIGHTX2V = "h3_turbo/minimax_h3_fl2v_lightx2v_v0.1_dareties_v4_step600_comfy_fro_rev2_pruned.safetensors"


def h3_prompt(turbo_strength=0.0, stack_on=True):
    return {
        "5:452": {
            "class_type": "UNETLoader",
            "inputs": {"unet_name": UNET, "weight_dtype": "default"},
        },
        "5:596": {
            "class_type": "MiniMaxH3TurboLoRA",
            "inputs": {
                "lora_name": "h3_turbo/minimax_h3_turbo_v4_step600_ema.safetensors",
                "strength": turbo_strength,
                "model": ["5:498", 0],
            },
        },
        "603": {
            "class_type": "CharlierzPowerLoraStack",
            "inputs": {
                "lora_1": {
                    "on": stack_on,
                    "lora": LIGHTX2V,
                    "strength": 1,
                    "strengthTwo": None,
                },
                "lora_2": {
                    "on": False,
                    "lora": "h3_turbo/hyperflow.safetensors",
                    "strength": 1,
                },
                "optional_lora_stack": ["605", 0],
            },
        },
        "605": {
            "class_type": "CharlierzPowerLoraStack",
            "inputs": {
                "lora_1": {
                    "on": True,
                    "lora": "h3/0_general/Motion.safetensors",
                    "strength": 0.7,
                }
            },
        },
        "9": {"class_type": "VHS_VideoCombine", "inputs": {"filename_prefix": "x"}},
    }


class RunFilenameTests(unittest.TestCase):
    def test_names_model_and_enabled_loras_with_strengths(self):
        self.assertRegex(
            run_filename(h3_prompt(), "models"),
            r"^models/dasiwa_ref2va_v5xs_pruned_graviton_int8_row~[0-9a-f]{4}"
            r"__fl2v_lightx2v_v0\.1_dareties_v4_step600_comf~[0-9a-f]{4}-1"
            r"\+Motion-0\.7$",
        )

    def test_includes_builtin_turbo_lora_only_when_its_strength_is_nonzero(self):
        self.assertNotIn("turbo_v4", run_filename(h3_prompt(turbo_strength=0)))
        self.assertIn(
            "turbo_v4_step600_ema-0.8", run_filename(h3_prompt(turbo_strength=0.8))
        )

    def test_distinguishes_models_that_differ_only_after_the_length_cap(self):
        a = run_filename(
            {
                "1": {
                    "class_type": "UNETLoader",
                    "inputs": {"unet_name": "x" * 60 + "_a.safetensors"},
                }
            }
        )
        b = run_filename(
            {
                "1": {
                    "class_type": "UNETLoader",
                    "inputs": {"unet_name": "x" * 60 + "_b.safetensors"},
                }
            }
        )
        self.assertNotEqual(a, b)
        self.assertLessEqual(len(a), 48)

    def test_reads_strength_through_a_primitive_node(self):
        prompt = {
            "1": {
                "class_type": "LoraLoaderModelOnly",
                "inputs": {
                    "lora_name": "speed.safetensors",
                    "strength_model": ["2", 0],
                },
            },
            "2": {"class_type": "PrimitiveFloat", "inputs": {"value": 0.5}},
        }
        self.assertEqual(run_filename(prompt), "speed-0.5")

    def test_caps_total_length_for_long_lora_lists(self):
        prompt = {
            "1": {
                "class_type": "CharlierzPowerLoraStack",
                "inputs": {
                    f"lora_{i}": {
                        "on": True,
                        "lora": f"lora_number_{i}_" + "y" * 40,
                        "strength": 1,
                    }
                    for i in range(10)
                },
            }
        }
        self.assertLessEqual(len(run_filename(prompt, "models")), len("models/") + 180)

    def test_node_returns_prefix_and_always_reruns(self):
        self.assertEqual(
            RunFilename()
            .build("tests/", prompt=h3_prompt(stack_on=False))[0]
            .split("/")[0],
            "tests",
        )
        changed = RunFilename.IS_CHANGED(folder="tests")
        self.assertNotEqual(changed, changed)


if __name__ == "__main__":
    unittest.main()
