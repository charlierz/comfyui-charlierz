"""Adapt a LoRA state dict in memory: keep only some layer categories and re-rank by SVD.

Mirrors TenStrip's `resize_lora.py` energy mode, used for the "MLP energy patches" made for
10Eros / Sulphur3 H3 merges: https://huggingface.co/TenStrip/MMH3_Sulphur3Eros_Loras-MLP-energy-patches

Per kept module the effective delta `alpha/rank * up @ down` is factored again with the
fewest singular values holding `energy_threshold` of the squared singular-value energy,
clamped to [rank_floor, max_rank]. The new alpha equals the new rank, so the scale is 1.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch

CATEGORY_PATTERNS = {
    "attn": ("attn.",),
    "mlp": ("mlp.", "ffn."),
    "adaln": ("adaln.proj", "adaln.t.table"),
    "final": ("final.layer",),
    "tr": ("token.refiner",),
    "patch": ("patch.proj",),
}
CATEGORIES = (*CATEGORY_PATTERNS, "other")
LAYER_CHOICES = {
    "mlp": ("mlp",),
    "mlp+attn": ("mlp", "attn"),
    "attn": ("attn",),
    "all": None,
}
DEFAULT_ADAPT = {
    "layers": "mlp",
    "mode": "energy",
    "max_rank": 8,
    "rank_floor": 4,
    "energy_threshold": 0.995,
}

# (down suffix, up suffix) pairs, longest first so ".lora_A.default.weight" wins over ".lora_A".
_PAIR_SUFFIXES = (
    (".lora_A.default.weight", ".lora_B.default.weight"),
    (".lora_down.weight", ".lora_up.weight"),
    (".lora_A.weight", ".lora_B.weight"),
    (".lora_A", ".lora_B"),
)


def classify(prefix: str) -> str:
    """Layer category of a LoRA module prefix, e.g. `blocks.3.mlp.fc1` -> `mlp`."""
    name = prefix.lower().replace("_", ".")
    for category, patterns in CATEGORY_PATTERNS.items():
        if any(p in name for p in patterns):
            return category
    return "other"


@dataclass
class AdaptReport:
    kept: int = 0
    dropped: int = 0
    passthrough: int = 0
    ranks: list[tuple[str, int, int]] = field(
        default_factory=list
    )  # (prefix, old, new)
    retained: list[float] = field(default_factory=list)

    def summary(self) -> str:
        if not self.ranks:
            return f"kept {self.kept}, dropped {self.dropped}, passthrough {self.passthrough}"
        new = [r[2] for r in self.ranks]
        energy = sum(self.retained) / len(self.retained)
        return (
            f"kept {self.kept}, dropped {self.dropped}, passthrough {self.passthrough}; "
            f"rank {min(new)}-{max(new)} (avg {sum(new) / len(new):.1f}), "
            f"energy retained avg {energy:.1%}"
        )


def adapt_tag(layers, mode, max_rank, rank_floor, energy_threshold) -> str:
    """Short label in TenStrip's file naming, e.g. `mlp_e995_r8`."""
    if mode == "energy":
        size = f"e{energy_threshold * 1000:g}_r{max_rank}"
    elif mode == "rank":
        size = f"r{max_rank}"
    else:
        size = ""
    return "_".join(p for p in (layers.replace("+", ""), size) if p)


def _module_prefix(key: str) -> str:
    for down, up in _PAIR_SUFFIXES:
        for suffix in (down, up):
            if key.endswith(suffix):
                return key[: -len(suffix)]
    return key.rsplit(".", 1)[0] if "." in key else key


def energy_rank(S: torch.Tensor, threshold: float, floor: int, ceil: int) -> int:
    """Smallest k with cumsum(S^2)/sum(S^2) >= threshold, clamped to [floor, ceil]."""
    energy = S.double().pow(2)
    total = energy.sum()
    if total <= 0:
        return max(1, min(floor, ceil))
    cumulative = torch.cumsum(energy, 0) / total
    k = (
        int(
            torch.searchsorted(
                cumulative, torch.tensor(threshold, dtype=cumulative.dtype)
            )
        )
        + 1
    )
    return max(floor, min(k, ceil, S.numel()))


def rerank(up: torch.Tensor, down: torch.Tensor, scale: float, k_select, device=None):
    """Re-factor `scale * up @ down` (both 2D) at rank `k_select(S)`.

    Uses thin QRs and an SVD of the rank x rank core, which gives the same singular
    values and vectors as a full SVD of the product without building it.
    Returns (new_up, new_down, retained_energy).
    """
    up = up.to(device=device, dtype=torch.float32)
    down = down.to(device=device, dtype=torch.float32)
    Qu, Ru = torch.linalg.qr(up)
    Qd, Rd = torch.linalg.qr(down.T)
    U, S, Vh = torch.linalg.svd(scale * (Ru @ Rd.T), full_matrices=False)
    k = k_select(S)
    sqrt_S = S[:k].clamp(min=0).sqrt()
    new_up = (Qu @ U[:, :k]) * sqrt_S
    new_down = sqrt_S[:, None] * (Vh[:k] @ Qd.T)
    total = S.double().pow(2).sum().item()
    retained = S[:k].double().pow(2).sum().item() / total if total > 0 else 1.0
    return new_up, new_down, retained


def adapt_lora(
    sd: dict,
    layers=("mlp",),
    mode: str = "energy",
    max_rank: int = 8,
    rank_floor: int = 4,
    energy_threshold: float = 0.995,
    device=None,
):
    """Return (new_state_dict, AdaptReport).

    layers: categories to keep (see CATEGORIES); None keeps all.
    mode: "energy" (adaptive rank), "rank" (hard cap at max_rank) or "off" (filter only).
    Tensors of non-pair modules (LoKr, LoHa, diff) in kept categories pass through unchanged.
    """
    if mode not in ("energy", "rank", "off"):
        raise ValueError(f"unknown mode {mode!r}")
    keep = None if layers is None else set(layers)
    if keep is not None and not keep <= set(CATEGORIES):
        raise ValueError(f"unknown categories {sorted(keep - set(CATEGORIES))}")

    groups: dict[str, list[str]] = {}
    for key in sd:
        groups.setdefault(_module_prefix(key), []).append(key)

    out = {}
    report = AdaptReport()
    for prefix, keys in groups.items():
        if keep is not None and classify(prefix) not in keep:
            report.dropped += 1
            continue
        pair = next(
            (
                (prefix + d, prefix + u)
                for d, u in _PAIR_SUFFIXES
                if prefix + d in sd and prefix + u in sd
            ),
            None,
        )
        down = up = None
        if pair is not None:
            down, up = sd[pair[0]], sd[pair[1]]
        extra = {k for k in keys if pair is None or k not in pair} - {prefix + ".alpha"}
        reshapeable = down is not None and down.ndim == 2 and up.ndim == 2 and not extra
        if mode == "off" or not reshapeable:
            out.update({k: sd[k] for k in keys})
            report.kept += 1
            report.passthrough += mode != "off"
            continue

        rank_old = down.shape[0]
        alpha = sd.get(prefix + ".alpha")
        scale = (float(alpha) / rank_old) if alpha is not None else 1.0
        if mode == "rank" and max_rank >= rank_old:
            out.update({k: sd[k] for k in keys})
            report.kept += 1
            report.ranks.append((prefix, rank_old, rank_old))
            report.retained.append(1.0)
            continue
        ceil = min(max_rank, rank_old, *up.shape[:1], *down.shape[1:])
        if mode == "energy":
            floor = max(1, min(rank_floor, ceil))
            pick = lambda S: energy_rank(S, energy_threshold, floor, ceil)
        else:
            pick = lambda S: min(ceil, S.numel())
        new_up, new_down, retained = rerank(up, down, scale, pick, device)
        k = new_down.shape[0]
        dtype = up.dtype if up.is_floating_point() else torch.float32
        out[prefix + ".lora_up.weight"] = new_up.to("cpu", dtype).contiguous()
        out[prefix + ".lora_down.weight"] = new_down.to("cpu", dtype).contiguous()
        out[prefix + ".alpha"] = torch.tensor(float(k))
        report.kept += 1
        report.ranks.append((prefix, rank_old, k))
        report.retained.append(retained)
    return out, report
