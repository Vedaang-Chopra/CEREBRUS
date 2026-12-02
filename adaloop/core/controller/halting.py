"""Learned stopping probabilities and CPU policy comparisons."""
from collections.abc import Sequence

import numpy as np
import pandas as pd
import torch
from torch import nn


class HaltGate(nn.Module):
    """Shared linear gate with one prior-initialized bias per optional pass."""

    def __init__(self, hidden: int, R_max: int, prior: Sequence[float] | None = None):
        super().__init__()
        if hidden < 1 or R_max < 2:
            raise ValueError("hidden must be positive and R_max at least 2")
        mass = torch.as_tensor(prior if prior is not None else [1 / R_max] * R_max, dtype=torch.float32)
        if mass.shape != (R_max,) or (mass <= 0).any() or not torch.isclose(mass.sum(), mass.new_tensor(1.0)):
            raise ValueError("prior must be a positive normalized R_max-vector")
        conditional = mass[:-1] / mass.flip(0).cumsum(0).flip(0)[:-1]
        self.weight = nn.Parameter(torch.zeros(hidden))
        self.bias = nn.Parameter(torch.logit(conditional))

    def forward(self, h: torch.Tensor, r: int) -> torch.Tensor:
        """Return the conditional probability of exiting after one-indexed pass r."""
        if not 1 <= r <= self.bias.numel():
            raise ValueError("r must select an optional exit pass")
        x = h.float()
        x = x / x.square().mean(dim=-1, keepdim=True).clamp_min(1e-12).sqrt()
        return torch.sigmoid(x @ self.weight + self.bias[r - 1])


def exit_distribution(p: torch.Tensor) -> torch.Tensor:
    """Convert conditional exit probabilities into a forced-final exit distribution."""
    if p.ndim != 2 or not torch.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        raise ValueError("p must be a finite (batch, passes - 1) probability tensor")
    survival = torch.cat((torch.ones_like(p[:, :1]), (1 - p).cumprod(dim=1)), dim=1)
    q = torch.cat((survival[:, :-1] * p, survival[:, -1:]), dim=1)
    assert torch.allclose(q.sum(dim=1), torch.ones_like(q[:, 0]), atol=1e-6), "exit probabilities must sum to one"
    return q


def halting_losses(q: torch.Tensor, ce: torch.Tensor, cost: torch.Tensor, lam: float, beta: float,
                   prior: torch.Tensor) -> dict:
    """Return gate objective, expected CE and cost, KL, and exit histogram."""
    ce = ce.detach().to(q)
    cost = torch.as_tensor(cost, device=q.device, dtype=q.dtype)
    prior = torch.as_tensor(prior, device=q.device, dtype=q.dtype)
    if q.ndim != 2 or ce.shape != q.shape or cost.shape not in (q.shape, q.shape[1:]) or prior.shape != q.shape[1:]:
        raise ValueError("incompatible q, ce, cost or prior shapes")
    if (prior <= 0).any() or not torch.isclose(prior.sum(), prior.new_tensor(1.0)):
        raise ValueError("prior must be positive and normalized")
    exp_ce = (q * ce).sum(dim=1).mean()
    exp_cost = (q * cost).sum(dim=1).mean()
    kl = torch.special.xlogy(q, q / prior).sum(dim=1).mean()
    return {"gate": exp_ce + lam * exp_cost + beta * kl, "exp_ce": exp_ce,
            "exp_cost": exp_cost, "kl": kl, "exit_histogram": q.mean(dim=0)}


def policy_tables(p: torch.Tensor | np.ndarray, correct: torch.Tensor | np.ndarray,
                  cost: torch.Tensor | np.ndarray, taus: Sequence[float]) -> pd.DataFrame:
    """Compare simulated early exit policies; wall-clock latency is not measured."""
    probs = torch.as_tensor(p, dtype=torch.float64).detach().cpu()
    q = exit_distribution(probs).numpy()
    correct = np.asarray(torch.as_tensor(correct).detach().cpu(), dtype=float)
    cost = np.asarray(torch.as_tensor(cost).detach().cpu(), dtype=float)
    if correct.shape != q.shape or cost.shape not in (q.shape, q.shape[1:]) or not len(q):
        raise ValueError("correct and cost must match the item and depth dimensions")
    cost = np.broadcast_to(cost, q.shape)
    n, depth = q.shape
    indices = np.arange(n)
    rows = []

    def add(policy: str, choices: np.ndarray, tau: float | None = None) -> None:
        rows.append({"policy": policy, "tau": tau, "accuracy": float(correct[indices, choices].mean()),
                     "cost": float(cost[indices, choices].mean())})

    for tau in taus:
        hit = probs.numpy() > tau
        choices = np.where(hit.any(axis=1), hit.argmax(axis=1), depth - 1)
        add("threshold", choices, float(tau))
    rows.append({"policy": "probabilistic", "tau": None, "accuracy": float((q * correct).sum(axis=1).mean()),
                 "cost": float((q * cost).sum(axis=1).mean())})
    for r in range(depth):
        add(f"fixed_R{r + 1}", np.full(n, r))
    hit = correct > 0
    cheapest = np.where(hit, cost, np.inf).argmin(axis=1)
    add("oracle", np.where(hit.any(axis=1), cheapest, depth - 1))
    return pd.DataFrame(rows)


def calibrate_tau(p: torch.Tensor | np.ndarray, correct: torch.Tensor | np.ndarray,
                  cost: torch.Tensor | np.ndarray, lam: float, taus: Sequence[float]) -> float:
    """Select validation threshold maximizing accuracy minus cost, breaking ties upward."""
    rows = policy_tables(p, correct, cost, taus)
    rows = rows[rows.policy == "threshold"]
    if rows.empty:
        raise ValueError("at least one threshold is required")
    return float(max(((row.accuracy - lam * row.cost, row.tau) for row in rows.itertuples()))[1])
