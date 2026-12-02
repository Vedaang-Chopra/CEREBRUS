"""Tables and plots for simulated early exit; no latency is measured."""
from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from adaloop.core.controller.halting import policy_tables
from adaloop.core.eval.bootstrap import paired_bootstrap_ci
from adaloop.orchestration.halt_sft import halt_policy_inputs


def halting_policy_table(rows: Sequence[dict], R_max: int, taus: Sequence[float]) -> pd.DataFrame:
    """Compare simulated early exit costs and accuracy; latency is not measured."""
    p, correct, cost = halt_policy_inputs(rows, R_max)
    return policy_tables(p, correct, cost, taus).assign(cost_kind="simulated early exit")


def halting_comparison(rows: Sequence[dict], R_max: int, tau: float, n_boot: int, seed: int) -> pd.DataFrame:
    """Paired accuracy differences against R3 and the best fixed depth under the mean-cost cap."""
    p, correct, cost = halt_policy_inputs(rows, R_max)
    hit = p > tau
    choice = np.where(hit.any(axis=1), hit.argmax(axis=1), R_max - 1)
    ids = np.arange(len(choice))
    selected = correct[ids, choice]
    mean_cost = cost[ids, choice].mean()
    feasible = [r for r in range(R_max) if cost[:, r].mean() <= mean_cost]
    if not feasible:
        raise ValueError("no fixed depth fits the simulated cost cap")
    best = max(feasible, key=lambda r: (correct[:, r].mean(), -r))
    result = []
    for label, r in (("fixed R3", 2), ("best fixed at or below cost", best)):
        diff, low, high = paired_bootstrap_ci(selected, correct[:, r], n_boot, seed)
        result.append({"comparison": label, "fixed_R": r + 1, "accuracy_difference": diff,
                       "ci_low": low, "ci_high": high, "simulated_cost": mean_cost,
                       "fixed_simulated_cost": cost[:, r].mean(), "cost_kind": "simulated early exit"})
    return pd.DataFrame(result)


def plot_halt_history(history: pd.DataFrame, prefix: str, R_max: int):
    """Plot one history series per depth."""
    fig, ax = plt.subplots()
    for r in range(1, R_max + 1):
        key = f"{prefix}_{r}"
        if key in history:
            ax.plot(history["step"], history[key], label=f"R{r}")
    ax.set(xlabel="Step", ylabel=prefix)
    ax.legend()
    return fig


def plot_halt_policies(table: pd.DataFrame):
    """Plot accuracy against simulated early-exit FLOPs; latency is not measured."""
    fig, ax = plt.subplots()
    for name, group in table.groupby("policy"):
        ax.scatter(group["cost"], group["accuracy"], label=name)
        if name == "threshold":
            ax.plot(group["cost"], group["accuracy"])
    ax.set(xlabel="Simulated early-exit FLOPs / R_max FLOPs", ylabel="Accuracy")
    ax.legend()
    return fig
