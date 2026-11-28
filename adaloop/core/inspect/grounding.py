"""Grounding of one attention map on the image patches: sinks, attention-in-region (AIR), lift and alignment."""
import torch
from torch.nn import functional as F


def sink_positions(maps: torch.Tensor, mult: float, item_frac: float) -> torch.Tensor:
    """(n_vis,) bool: positions holding more than `mult` / n_vis of the image attention in >= `item_frac` of `maps`.

    `maps` (M, n_vis) are maps of OTHER images on the same patch grid, so what is high in them is not their content.
    """
    share = maps / maps.sum(dim=1, keepdim=True)  # (M, n_vis)
    high = share > mult / maps.shape[1]
    return high.float().mean(dim=0) >= item_frac


def region_scores(attn: torch.Tensor, gold: torch.Tensor, sinks: torch.Tensor | None = None) -> tuple[float, float]:
    """(AIR, lift) of `attn` (n_vis,) for the region `gold` (n_vis,) bool, over the patches that are not `sinks`.

    AIR = attention in the region / attention on the image. lift = AIR / (share of patches in the region); 1 = chance.
    Both NaN when the region or the image has no patch left.
    """
    assert attn.shape == gold.shape, f"{tuple(attn.shape)} attention values for {tuple(gold.shape)} patches"
    keep = torch.ones_like(gold) if sinks is None else ~sinks
    region = gold & keep
    total = float(attn[keep].sum())
    if not region.any() or total <= 0:
        return float("nan"), float("nan")
    air = float(attn[region].sum()) / total
    return air, air / (int(region.sum()) / int(keep.sum()))


def align_score(h: torch.Tensor, z_gold: torch.Tensor, z_rest: torch.Tensor) -> float:
    """cos(h, mean state of the region patches) - cos(h, mean state of the others); NaN when one side is empty."""
    return float(F.cosine_similarity(h, z_gold, dim=0) - F.cosine_similarity(h, z_rest, dim=0))
