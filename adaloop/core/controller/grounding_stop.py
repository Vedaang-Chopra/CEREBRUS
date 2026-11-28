"""Stop at the first pass whose grounding value reaches a threshold; the threshold is set on other items."""
import numpy as np


def stop_passes(values: np.ndarray, threshold: float) -> np.ndarray:
    """(N,) stopping pass 1..P: the first pass with `values` (N, P) >= threshold, else P. NaN never stops."""
    reached = values[:, :-1] >= threshold
    return np.where(reached.any(axis=1), reached.argmax(axis=1) + 1, values.shape[1])


def fit_threshold(values: np.ndarray, target_passes: float) -> float:
    """The threshold whose mean stopping pass on `values` is closest to `target_passes`. Uses no labels."""
    seen = values[:, :-1][np.isfinite(values[:, :-1])]
    candidates = np.concatenate([[-np.inf], np.unique(seen), [np.inf]])
    gaps = [abs(stop_passes(values, t).mean() - target_passes) for t in candidates]
    return float(candidates[int(np.argmin(gaps))])


def cross_fit_stops(values: np.ndarray, clusters: np.ndarray, target: float | np.ndarray) -> np.ndarray:
    """(N,) stopping passes with each cluster held out of its own threshold.

    `target`: the wanted mean passes, or (N,) another rule's stopping passes (its mean over the other items is used).
    """
    out = np.zeros(len(values), dtype=int)
    for cluster in np.unique(clusters):
        held = clusters == cluster
        if held.all():
            raise ValueError("one cluster only: nothing left to set the threshold on")
        wanted = float(target) if np.isscalar(target) else float(np.asarray(target)[~held].mean())
        out[held] = stop_passes(values[held], fit_threshold(values[~held], wanted))
    return out


def fixed_mix(correct: np.ndarray, mean_passes: float) -> np.ndarray:
    """(N,) per item accuracy of the mix of the two fixed R around `mean_passes` that costs the same on average."""
    low = min(int(np.floor(mean_passes)), correct.shape[1] - 1)
    weight = mean_passes - low
    return (1 - weight) * correct[:, low - 1] + weight * correct[:, low]
