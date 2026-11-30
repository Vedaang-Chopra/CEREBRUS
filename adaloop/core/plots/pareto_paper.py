"""Paper-focused Pareto and retention figures."""
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure

from adaloop.core.eval.pareto import pareto_front
from adaloop.core.plots.colors import METHOD_COLORS
from adaloop.core.plots.style import ONE_COLUMN_WIDTH_IN


def plot_pareto_panels(table: pd.DataFrame) -> Figure:
    """F06/F08: accuracy against visual tokens, vision FLOPs, total FLOPs, and latency."""
    costs = [("n_vis", "visual tokens"), ("flops_vit", "vision FLOPs"),
             ("flops_total", "total FLOPs"), ("latency_s", "latency (s)")]
    available = [(column, label) for column, label in costs if column in table]
    if not available:
        raise ValueError("Pareto table has no supported cost columns")
    aggregate = ["accuracy", *[column for column, _ in available]]
    table = table.groupby(["method", "k"], as_index=False)[aggregate].mean()
    fig, axes = plt.subplots(1, len(available), figsize=(ONE_COLUMN_WIDTH_IN * len(available), 2.6),
                             squeeze=False, layout="constrained")
    for ax, (column, label) in zip(axes[0], available):
        for method, group in table.groupby("method", sort=True):
            ax.plot(group[column], group["accuracy"], marker="o", label=method,
                    color=METHOD_COLORS.get(method, None))
        valid = table.dropna(subset=[column, "accuracy"])
        front = valid[pareto_front(valid[column].to_list(), valid["accuracy"].to_list())]
        ax.scatter(front[column], front["accuracy"], facecolors="none", edgecolors="black",
                   linewidths=0.8, s=48, label="Pareto front")
        ax.set_xlabel(label)
    axes[0, 0].set_ylabel("accuracy (%)")
    axes[0, -1].legend()
    return fig


def plot_retention_scatter(table: pd.DataFrame) -> Figure:
    """Plot baseline accuracy difference against vision-FLOPs reduction."""
    required = {"accuracy_diff", "vision_flops_reduction", "method"}
    missing = required - set(table.columns)
    if missing:
        raise ValueError(f"retention table lacks columns: {sorted(missing)}")
    fig, ax = plt.subplots(figsize=(ONE_COLUMN_WIDTH_IN, 2.6), layout="constrained")
    for method, group in table.groupby("method", sort=True):
        ax.scatter(group["vision_flops_reduction"], 100 * group["accuracy_diff"], label=method,
                   color=METHOD_COLORS.get(method, None))
    ax.axhline(0, color="black", linewidth=0.6)
    ax.set_xlabel("vision-FLOPs reduction")
    ax.set_ylabel("accuracy difference (points)")
    ax.legend()
    return fig
