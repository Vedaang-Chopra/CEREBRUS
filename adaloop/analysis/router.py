"""Plots of saved compute-router accuracy and FLOPs curves."""
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure


def plot_router_curves(table: pd.DataFrame, rows: pd.DataFrame | None = None, split: str = "dev") -> Figure:
    """Plot seed-mean accuracy against FLOPs for each lambda-swept method."""
    required = {"method", "split", "lam", "accuracy", "cost_frac"}
    missing = required - set(table.columns)
    if missing:
        raise ValueError(f"lambda table lacks columns: {sorted(missing)}")
    fig, ax = plt.subplots(layout="constrained")
    for method, part in table[table.split == split].groupby("method"):
        curve = part.groupby("lam", as_index=False)[["cost_frac", "accuracy"]].mean().sort_values("cost_frac")
        ax.plot(curve.cost_frac, curve.accuracy, marker="o", markersize=3, label=method.replace("_", " "))
    if rows is not None:
        fixed = rows[(rows.split == split) & rows.cap_frac.notna()]
        for method, part in fixed.groupby("method"):
            curve = part.groupby("cap_frac", as_index=False).agg(
                accuracy=("correct", "mean"), cost=("flops_total", "mean"), ref=("cost_ref", "mean"))
            curve = curve.sort_values("cost")
            ax.plot(curve.cost / curve.ref, 100 * curve.accuracy, marker=".", linestyle="--", label=method)
    ax.set_xlabel("mean FLOPs (x cost_ref)")
    ax.set_ylabel("accuracy (%)")
    ax.legend()
    return fig
