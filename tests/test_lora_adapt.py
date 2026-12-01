from __future__ import annotations

import unittest

import torch

from modules.lora_adapt import adapt_lora, adapt_tag, classify


def lora_module(
    prefix, out_dim, in_dim, singular_values, alpha=None, peft=True, seed=0
):
    """LoRA tensors whose effective delta has exactly the given singular values."""
    g = torch.Generator().manual_seed(seed)
    r = len(singular_values)
    U, _ = torch.linalg.qr(torch.randn(out_dim, r, generator=g))
    V, _ = torch.linalg.qr(torch.randn(in_dim, r, generator=g))
    S = torch.tensor(singular_values)
    scale = (alpha / r) if alpha is not None else 1.0
    up, down = U * S / scale, V.T.clone()
    names = (
        (".lora_B.weight", ".lora_A.weight")
        if peft
        else (".lora_up.weight", ".lora_down.weight")
    )
    sd = {prefix + names[0]: up, prefix + names[1]: down}
    if alpha is not None:
        sd[prefix + ".alpha"] = torch.tensor(float(alpha))
    return sd


def delta(sd, prefix):
    for up_s, down_s in (
        (".lora_up.weight", ".lora_down.weight"),
        (".lora_B.weight", ".lora_A.weight"),
    ):
        if prefix + up_s in sd:
            up, down = sd[prefix + up_s], sd[prefix + down_s]
            alpha = sd.get(prefix + ".alpha")
            return (float(alpha) / down.shape[0] if alpha is not None else 1.0) * (
                up @ down
            )
    raise KeyError(prefix)


MLP = "diffusion_model.blocks.3.mlp.fc1"
ATTN = "diffusion_model.blocks.3.attn.qkv_proj"


class LoraAdaptTests(unittest.TestCase):
    def test_keeps_only_requested_layer_categories(self):
        sd = {
            **lora_module(MLP, 48, 32, [3.0, 2.0]),
            **lora_module(ATTN, 96, 32, [3.0, 2.0]),
        }

        out, report = adapt_lora(sd, layers=("mlp",), mode="off")

        self.assertTrue(all(k.startswith(MLP) for k in out))
        self.assertTrue(torch.equal(delta(out, MLP), delta(sd, MLP)))
        self.assertEqual((report.kept, report.dropped), (1, 1))

    def test_classifies_kohya_underscore_names(self):
        self.assertEqual(classify("lora_unet_blocks_3_mlp_fc1"), "mlp")
        self.assertEqual(classify("lora_unet_blocks_3_attn_out_proj"), "attn")
        self.assertEqual(classify("diffusion_model.adaln_proj"), "adaln")
        self.assertEqual(classify("diffusion_model.something_else"), "other")

    def test_energy_mode_keeps_fewest_singular_values_reaching_threshold(self):
        # energies 100, 16, 1, 0.01: 99.5% of 117.01 needs the first three
        sd = lora_module(MLP, 64, 40, [10.0, 4.0, 1.0, 0.1], alpha=2.0)

        out, report = adapt_lora(
            sd, mode="energy", max_rank=8, rank_floor=1, energy_threshold=0.995
        )

        self.assertEqual(out[MLP + ".lora_down.weight"].shape[0], 3)
        U, S, Vh = torch.linalg.svd(delta(sd, MLP))
        best_rank3 = U[:, :3] * S[:3] @ Vh[:3]
        torch.testing.assert_close(delta(out, MLP), best_rank3, atol=1e-5, rtol=1e-4)
        self.assertAlmostEqual(report.retained[0], 117.0 / 117.01, places=5)

    def test_energy_rank_is_clamped_to_floor_and_ceiling(self):
        sd = lora_module(MLP, 64, 40, [10.0, 0.1, 0.1, 0.1, 0.1, 0.1])

        floored, _ = adapt_lora(sd, max_rank=8, rank_floor=4)
        capped, _ = adapt_lora(
            lora_module(MLP, 64, 40, [1.0] * 6), max_rank=2, rank_floor=1
        )

        self.assertEqual(floored[MLP + ".lora_down.weight"].shape[0], 4)
        self.assertEqual(capped[MLP + ".lora_down.weight"].shape[0], 2)

    def test_lossless_settings_preserve_the_effective_delta(self):
        sd = lora_module(MLP, 64, 40, [5.0, 3.0, 2.0, 1.0], alpha=16.0, peft=False)

        out, _ = adapt_lora(
            sd, mode="energy", max_rank=64, rank_floor=1, energy_threshold=1.0
        )

        torch.testing.assert_close(
            delta(out, MLP), delta(sd, MLP), atol=1e-5, rtol=1e-4
        )

    def test_rank_mode_leaves_modules_at_or_below_the_cap_untouched(self):
        sd = lora_module(MLP, 64, 40, [5.0, 3.0], alpha=1.0)

        out, _ = adapt_lora(sd, mode="rank", max_rank=4)

        self.assertEqual(out.keys(), sd.keys())

    def test_tag_follows_tenstrip_file_naming(self):
        self.assertEqual(adapt_tag("mlp", "energy", 8, 4, 0.995), "mlp_e995_r8")
        self.assertEqual(adapt_tag("all", "off", 8, 4, 0.995), "all")

    def test_non_lora_pair_modules_pass_through(self):
        lokr = {MLP + ".lokr_w1": torch.ones(2, 2), MLP + ".lokr_w2": torch.ones(3, 3)}

        out, report = adapt_lora(lokr, max_rank=1)

        self.assertEqual(out.keys(), lokr.keys())
        self.assertEqual(report.passthrough, 1)


if __name__ == "__main__":
    unittest.main()
