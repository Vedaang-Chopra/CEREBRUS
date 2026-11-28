"""A low-capacity stop gate on a probe score (post-hoc, added after the first stop-gate result was seen).

p_hat(p): a ridge linear probe's estimate, from h_last(p), that the answer after pass p is right. The decision reads
either [p_hat, answer-changed, pass index] through a linear policy, or p_hat against one threshold per pass.
"""
import numpy as np
import pandas as pd
import torch
from torch import nn

from adaloop.core.controller.objectives import expected_reward_loss
from adaloop.core.controller.stop_gate import split_by_group
from adaloop.core.controller.tree import EXIT, LOOP, action_mask, walk


def ridge_scores(X: np.ndarray, y: np.ndarray, weights: np.ndarray, fit: np.ndarray, use: np.ndarray,
                 alpha: float) -> np.ndarray:
    """Scores of the `use` rows from a weighted ridge regression of y on X fit on the `fit` rows (dual form).

    X is standardized with the fit rows; the intercept is the weighted mean of y and is not penalized.
    """
    w = weights[fit] / weights[fit].mean()
    mean, std = X[fit].mean(axis=0), X[fit].std(axis=0)
    Z = (X - mean) / np.where(std > 1e-6, std, 1.0)
    center = np.average(Z[fit], axis=0, weights=w)
    A = (Z[fit] - center) * np.sqrt(w)[:, None]  # (n, d)
    level = np.average(y[fit], weights=w)
    dual = np.linalg.solve(A @ A.T + alpha * np.eye(len(A)), (y[fit] - level) * np.sqrt(w))
    return (Z[use] - center) @ (A.T @ dual) + level


def cross_fitted_scores(h: np.ndarray, correct: np.ndarray, train: np.ndarray, groups: pd.Series, weights: np.ndarray,
                        alpha: float, folds: int, seed: int) -> np.ndarray:
    """(N, R) p_hat of every item and pass; one probe per pass.

    A training item is scored by a probe fit without its image's fold; every other item by the probe fit on all
    training items. h: (N, R, d); correct: (N, R); weights: (N,), read on training items only.
    """
    fold = np.full(len(train), -1)
    fold[train] = split_by_group(groups[train], {f: 1.0 / folds for f in range(folds)}, seed).to_numpy()
    out = np.zeros(correct.shape)
    for p in range(correct.shape[1]):
        X = h[:, p].astype(np.float64)
        out[~train, p] = ridge_scores(X, correct[:, p], weights, train, ~train, alpha)
        for f in range(folds):
            held = fold == f
            if held.any():
                out[held, p] = ridge_scores(X, correct[:, p], weights, train & ~held, held, alpha)
    return out


def threshold_exits(p_hat: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """(N,) exit: the first pass whose p_hat reaches its threshold, else the last pass. thresholds: (R - 1,)."""
    stop = np.concatenate([p_hat[:, :-1] >= thresholds, np.ones((len(p_hat), 1), bool)], axis=1)
    return stop.argmax(axis=1)


def fit_thresholds(p_hat: np.ndarray, reward: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """(R - 1,) thresholds chosen from the last decision back, each maximizing the weighted mean reward given the
    later ones. Candidates: every 2% quantile of that pass's p_hat, plus "never stop"."""
    R_max = p_hat.shape[1]
    later = reward[:, -1].copy()  # (N,) reward of an item that reaches the next pass
    thresholds = np.full(R_max - 1, np.inf)
    for p in reversed(range(R_max - 1)):
        candidates = np.append(np.unique(np.quantile(p_hat[:, p], np.linspace(0, 1, 51))), np.inf)
        values = [np.average(np.where(p_hat[:, p] >= t, reward[:, p], later), weights=weights) for t in candidates]
        thresholds[p] = candidates[int(np.argmax(values))]
        later = np.where(p_hat[:, p] >= thresholds[p], reward[:, p], later)
    return thresholds


def probe_features(p_hat: np.ndarray, changed: np.ndarray) -> np.ndarray:
    """(N, R, 3): p_hat, answer-changed (0 at pass 1, which has no earlier answer), pass index / R."""
    index = np.broadcast_to(np.arange(1, p_hat.shape[1] + 1) / p_hat.shape[1], p_hat.shape)
    return np.stack([p_hat, np.nan_to_num(changed), index], axis=-1).astype(np.float32)


def linear_exits(model: nn.Linear, x: torch.Tensor) -> np.ndarray:
    """(N,) exit of the linear policy taking its most likely allowed action at every pass."""
    mask = torch.from_numpy(action_mask(1, x.shape[1]))
    with torch.no_grad():
        logits = model(x)[:, None]  # (N, 1, R, 3)
    return walk(logits.masked_fill(~mask, float("-inf")).argmax(dim=-1).numpy())[1]


def fit_linear_stop(x: np.ndarray, reward: np.ndarray, weights: np.ndarray, x_val: np.ndarray,
                    reward_val: np.ndarray, weights_val: np.ndarray, lr: float, steps: int) -> tuple[nn.Linear, float]:
    """(policy, val reward): logistic STOP / LOOP on 3 features, trained with the expected-reward loss (full batch,
    zero init); the step with the best val reward is kept."""
    model = nn.Linear(x.shape[-1], 3)
    nn.init.zeros_(model.weight)
    nn.init.zeros_(model.bias)
    inputs, held = torch.from_numpy(x), torch.from_numpy(x_val)
    rewards = torch.from_numpy(reward).float()[:, None]  # (N, 1, R)
    w = torch.from_numpy(weights / weights.mean()).float()
    mask = torch.from_numpy(action_mask(1, x.shape[1]))
    assert mask[..., EXIT].all() and mask[0, :-1, LOOP].all()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    best = (-np.inf, None)
    for _ in range(steps):
        loss = expected_reward_loss(model(inputs)[:, None], rewards, mask, 0.0, item_weight=w)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        exits = linear_exits(model, held)
        value = float(np.average(reward_val[np.arange(len(exits)), exits], weights=weights_val))
        if value > best[0] + 1e-9:
            best = (value, {name: t.clone() for name, t in model.state_dict().items()})
    model.load_state_dict(best[1])
    return model, best[0]
