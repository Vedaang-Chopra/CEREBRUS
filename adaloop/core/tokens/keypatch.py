"""Map-guided patch selection: keep what the model attends to, without the patches it attends to under any question."""
from collections.abc import Sequence

import torch


def sink_patches(probe_maps: Sequence[torch.Tensor], top_frac: float) -> torch.Tensor:
    """(N,) bool: patches among the top `top_frac` of every map in `probe_maps` (each (N,))."""
    if not probe_maps:
        raise ValueError("the sink rule needs at least one probe map")
    N = len(probe_maps[0])
    m = max(1, int(N * top_frac))
    sinks = torch.ones(N, dtype=torch.bool)
    for scores in probe_maps:
        top = torch.zeros(N, dtype=torch.bool)
        top[scores.topk(m).indices] = True
        sinks &= top
    return sinks


def keypatch_select(scores: torch.Tensor, sinks: torch.Tensor, n_keep: int) -> torch.Tensor:
    """Sorted indices of the `n_keep` highest `scores` (N,) among the patches that are not sinks."""
    available = int((~sinks).sum())
    if not 0 < n_keep <= available:
        raise ValueError(f"cannot keep {n_keep} of {available} non-sink patches")
    return scores.masked_fill(sinks, float("-inf")).topk(n_keep).indices.sort().values
