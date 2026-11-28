"""What would fix an item run at a low keep fraction k0: more loop passes, all the tokens, both, or neither.

From the k x R grid of one item. L: right at k0 with some R > 1 (more passes help). V: right at k = 1 with some R
(all tokens help). In this order of precedence:
    already_right    right at (k0, R = 1)
    both             wrong there, L and V
    loop_only        wrong there, L and not V
    vision_limited   wrong there, V and not L: wrong at k0 for every R, right with all tokens
    neither          wrong at k0 for every R and at k = 1 for every R
"loop_fixable" = loop_only + both. "Right for some R" is a max over passes, so it also counts lucky flips.
"""
import numpy as np
import pandas as pd

from adaloop.core.controller.stop_gate import split_by_group
from adaloop.core.signals.probe import auroc, fit_logistic

LABELS = ("already_right", "both", "loop_only", "vision_limited", "neither")


def look_labels(low: np.ndarray, full: np.ndarray) -> np.ndarray:
    """(N,) label of every item from its (N, R) scores at k0 and at k = 1; a score >= 0.5 counts as right."""
    low, full = low >= 0.5, full >= 0.5
    loop, vision = low[:, 1:].any(axis=1), full.any(axis=1)
    return np.select([low[:, 0], loop & vision, loop, vision], LABELS[:4], default=LABELS[4])


def group_cv_scores(X: np.ndarray, y: np.ndarray, groups: pd.Series, folds: int, c: float, max_iter: int,
                    seed: int) -> np.ndarray:
    """(N,) out-of-fold logistic scores; the items of one group (image) are in one fold.

    Standardized with the training folds only. NaN where the training folds have one class.
    """
    fold = split_by_group(groups, {f: 1.0 / folds for f in range(folds)}, seed).to_numpy()
    score = np.full(len(y), np.nan)
    for f in range(folds):
        test, train = fold == f, fold != f
        if not test.any() or y[train].all() or not y[train].any():
            continue
        mean, std = X[train].mean(axis=0), X[train].std(axis=0)
        Z = (X - mean) / np.where(std > 1e-6, std, 1.0)
        w, b = fit_logistic(Z[train], y[train], c, max_iter)
        score[test] = Z[test] @ w + b
    return score


def cv_auroc(X: np.ndarray, y: np.ndarray, groups: pd.Series, probe: dict) -> float:
    """AUROC of the out-of-fold scores; NaN when a class has fewer than `min_per_class` items."""
    if min(y.sum(), (~y).sum()) < probe["min_per_class"]:
        return float("nan")
    score = group_cv_scores(X, y, groups, probe["folds"], probe["c"], probe["max_iter"], probe["seed"])
    seen = ~np.isnan(score)
    return auroc(score[seen], y[seen])
