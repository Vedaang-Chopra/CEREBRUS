"""Transition-matrix and headroom paper figures."""
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure

from adaloop.core.plots.style import ONE_COLUMN_WIDTH_IN


def plot_transitions(table: pd.DataFrame) -> Figure:
    """Plot transition counts as a four-state matrix for each dataset and loop pair."""
    states = ["right_right", "wrong_right", "right_wrong", "wrong_wrong"]
    missing = set(states) - set(table.columns)
    if missing:
        raise ValueError(f"transition table lacks columns: {sorted(missing)}")
    values = table[["right_right", "right_wrong", "wrong_right", "wrong_wrong"]].sum().to_numpy().reshape(2, 2)
    fig, ax = plt.subplots(figsize=(ONE_COLUMN_WIDTH_IN, 2.4), layout="constrained")
    image = ax.imshow(values, cmap="Blues")
    ax.set_xticks([0, 1], ["right", "wrong"])
    ax.set_yticks([0, 1], ["right", "wrong"])
    ax.set_xlabel("next pass")
    ax.set_ylabel("previous pass")
    for row in range(2):
        for col in range(2):
            ax.text(col, row, int(values[row, col]), ha="center", va="center")
    fig.colorbar(image, ax=ax, label="items")
    return fig


def plot_headroom_paper(table: pd.DataFrame) -> Figure:
    """Plot oracle allocation headroom by FLOPs cap."""
    required = {"flops_cap", "headroom"}
    missing = required - set(table.columns)
    if missing:
        raise ValueError(f"headroom table lacks columns: {sorted(missing)}")
    fig, ax = plt.subplots(figsize=(ONE_COLUMN_WIDTH_IN, 2.5), layout="constrained")
    for dataset, group in table.groupby("dataset", sort=True):
        group = group.sort_values("flops_cap")
        ax.plot(group["flops_cap"], group["headroom"], marker="o", label=dataset)
    ax.set_xlabel("FLOPs cap")
    ax.set_ylabel("oracle headroom")
    ax.legend()
    return fig
