"""Paper plots for exploratory adaptive-loop controller tables."""
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure


def plot_controller_policies(table: pd.DataFrame, k: float = 1.0) -> Figure:
    """F10-style policy accuracy against mean compute from `controller_tables`."""
    part = table[table["k"] == k].copy()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for _, row in part.iterrows():
        ax.scatter(row["mean_gflops"], row["accuracy"], label=row["policy"])
        ax.annotate(row["policy"], (row["mean_gflops"], row["accuracy"]), fontsize=7)
    ax.set(xlabel="mean GFLOPs", ylabel="accuracy (%)", title=f"Adaptive policies (k={k:g}, exploratory)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    return fig


def plot_controller_signals(table: pd.DataFrame, k: float = 1.0) -> Figure:
    """AUROC bars comparing current-correctness and later-fix signals."""
    part = table[(table["k"] == k) & (table["task"] == "pooled")]
    wide = part.pivot_table(index="feature", columns="target", values="auroc", aggfunc="mean")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    wide.plot.bar(ax=ax)
    ax.axhline(0.5, color="black", linewidth=0.8, linestyle=":")
    ax.set(ylabel="AUROC", title=f"Signal AUROC (k={k:g}, exploratory)")
    fig.tight_layout()
    return fig
