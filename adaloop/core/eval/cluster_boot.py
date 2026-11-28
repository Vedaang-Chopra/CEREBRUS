"""Percentile bootstrap that resamples whole clusters (items, or episodes) inside each stratum (task)."""
from collections.abc import Callable

import numpy as np


def cluster_bootstrap(stat: Callable[[np.ndarray], float], strata: np.ndarray, clusters: np.ndarray,
                      n_boot: int, seed: int) -> tuple[float, float]:
    """(2.5th, 97.5th percentile) of `stat(row indices)` over resamples; NaN draws are left out.

    `strata` and `clusters` give each row's task and cluster. A task keeps its number of clusters in every draw.
    """
    groups = []
    for stratum in np.unique(strata):
        rows = np.flatnonzero(strata == stratum)
        groups.append([rows[clusters[rows] == c] for c in np.unique(clusters[rows])])
    rng = np.random.default_rng(seed)
    values = np.empty(n_boot)
    for b in range(n_boot):
        picks = [group[i] for group in groups for i in rng.integers(0, len(group), len(group))]
        values[b] = stat(np.concatenate(picks))
    if np.isnan(values).all():
        return float("nan"), float("nan")
    low, high = np.nanpercentile(values, [2.5, 97.5])
    return float(low), float(high)
