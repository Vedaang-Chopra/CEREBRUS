"""Stop / loop gate: image-safe splits, task weights, the simple stopping rules and matched-cost comparisons.

Shapes: N items, R passes. An "exit" is the 0-based pass index an item stops at.
"""
import random
from dataclasses import replace

import numpy as np
import pandas as pd

from adaloop.core.controller.curves import interpolation_weights
from adaloop.schemas.runs import TreeData

NODE_ARRAYS = ("correct", "flops_cell", "flops_discarded", "flops_readout", "flops_state", "kept_frac", "spent_frac")


def split_by_group(groups: pd.Series, fracs: dict[str, float], seed: int) -> pd.Series:
    """The part of every item; items of one group (image) always land in the same part.

    Groups are shuffled (seeded), then taken largest first, each to the part furthest below its share of the items.
    """
    sizes = groups.value_counts()
    names = sorted(sizes.index, key=str)
    random.Random(seed).shuffle(names)
    names.sort(key=lambda g: -sizes[g])  # stable: equal sizes keep the shuffled order
    filled, part_of = {part: 0 for part in fracs}, {}
    for group in names:
        part = max(fracs, key=lambda p: fracs[p] * len(groups) - filled[p])
        part_of[group] = part
        filled[part] += int(sizes[group])
    return groups.map(part_of)


def task_weights(tasks: pd.Series) -> np.ndarray:
    """(N,) weights with mean 1 that give every task the same total."""
    w = 1.0 / tasks.map(tasks.value_counts()).to_numpy(dtype=float)
    return (w * len(w) / w.sum()).astype(np.float32)


def first_branch(data: TreeData) -> TreeData:
    """Only branch 0 (the passes at k0, no LOOK): a (N, 1, R) tree."""
    R_max = data.correct.shape[2]
    cut = {name: getattr(data, name)[:, :1] for name in NODE_ARRAYS}
    return replace(data, h=data.h[:, :R_max], h_index=data.h_index[:1], raw={n: a[:, :1] for n, a in data.raw.items()},
                   **cut)


def take_items(data: TreeData, mask: np.ndarray) -> TreeData:
    """The items where `mask` (N,) is True."""
    cut = {name: getattr(data, name)[mask] for name in (*NODE_ARRAYS, "h", "cost_ref")}
    return replace(data, keys=data.keys[mask].reset_index(drop=True), raw={n: a[mask] for n, a in data.raw.items()},
                   **cut)


def first_repeat(same: np.ndarray) -> np.ndarray:
    """(N,) exit of "stop when the answer repeats": the first pass p >= 2 with same[:, p] True, else the last pass.

    same: (N, R) bool, answer of pass p equals the one of pass p-1 (column 0 is ignored).
    """
    hit = same.copy()
    hit[:, 0] = False
    return np.where(hit.any(axis=1), hit.argmax(axis=1), same.shape[1] - 1)


def best_pass(correct: np.ndarray, cost: np.ndarray, weights: np.ndarray, lam: float) -> int:
    """The one pass for every item with the highest weighted mean of correct - lam * cost (ties: cheaper)."""
    reward = np.average(correct - lam * cost, axis=0, weights=weights)  # (R,)
    return int(np.flatnonzero(reward >= reward.max() - 1e-12)[0])  # passes are ordered by cost


def oracle_exits(correct: np.ndarray, cost: np.ndarray, lam: float) -> np.ndarray:
    """(N,) hindsight exit of every item: the highest correct - lam * cost; ties: the earliest pass."""
    reward = correct - lam * cost  # (N, R)
    return (reward >= reward.max(axis=1, keepdims=True) - 1e-12).argmax(axis=1)


def at_matched_cost(scores: np.ndarray, costs: np.ndarray, weights: np.ndarray, target: float) -> np.ndarray | None:
    """Per-item scores (N,) of a curve read at mean cost `target`; None when the curve does not reach it.

    scores, costs: (points, N). weights: (N,) item weights of the mean. Linear between the two neighbouring points.
    """
    w = weights / weights.sum()
    mix = interpolation_weights(costs @ w, target)
    return None if mix is None else mix @ scores


def macro_bootstrap_ci(diff: np.ndarray, tasks: np.ndarray, n_boot: int, seed: int) -> tuple[float, float, float]:
    """(mean over tasks of the per-task mean of diff, 2.5th, 97.5th percentile); items are resampled within tasks."""
    rng = np.random.default_rng(seed)
    names = np.unique(tasks)
    point, boot = 0.0, np.zeros(n_boot)
    for task in names:
        part = diff[tasks == task]
        point += part.mean()
        boot += part[rng.integers(0, len(part), size=(n_boot, len(part)))].mean(axis=1)
    low, high = np.percentile(boot / len(names), [2.5, 97.5])
    return float(point / len(names)), float(low), float(high)


def exit_shares(exits: np.ndarray, R_max: int) -> dict[str, float]:
    """% of items stopping at each pass (stop1..), the mean stop pass and the share of the most common one."""
    share = np.bincount(exits, minlength=R_max) / len(exits)
    out = {f"stop{r + 1}": 100.0 * share[r] for r in range(R_max)}
    out.update(mean_pass=float(exits.mean() + 1), top_share=100.0 * share.max())
    return out
