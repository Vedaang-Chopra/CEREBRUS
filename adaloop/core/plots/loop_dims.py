"""nb14 figures: the hidden dimensions pass by pass, and right minus wrong."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure


def plot_state_values(h: np.ndarray, bins: int = 100) -> Figure:
    """Histogram of all h values at each pass (log counts); h: (N, P, d). The tails beyond 99.9% are cut off."""
    edge = np.quantile(np.abs(h), 0.999)
    fig, ax = plt.subplots(figsize=(6.5, 3.2), layout="constrained")
    colors = plt.get_cmap("viridis")(np.linspace(0, 0.95, h.shape[1]))
    for p, color in enumerate(colors):
        ax.hist(h[:, p].ravel(), bins=bins, range=(-edge, edge), histtype="step", color=color, label=f"R={p + 1}")
    ax.set(yscale="log", xlabel="h value", ylabel="count (items x dimensions)")
    ax.legend()
    return fig


def plot_changing_dims(change: pd.DataFrame, top: int) -> Figure:
    """Heatmap of mean |h_R - h_{R-1}| of the `top` most changing dimensions, and the curve over all of them."""
    head = change.head(top).drop(columns="mean")
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.5), layout="constrained")
    image = left.imshow(head.to_numpy(), aspect="auto", cmap="viridis")
    left.set(xticks=range(head.shape[1]), xticklabels=head.columns, yticks=range(len(head)),
             yticklabels=head.index, ylabel="dimension", title=f"mean |change|, top {len(head)} dimensions")
    fig.colorbar(image, ax=left)
    right.plot(np.arange(1, len(change) + 1), change["mean"].to_numpy())
    right.set(xscale="log", yscale="log", xlabel="dimension rank", ylabel="mean |change|", title="all dimensions")
    return fig


def plot_right_wrong_diff(diff: np.ndarray) -> Figure:
    """mean h(right) - mean h(wrong) over the dimensions, one panel per pass; diff: (P, d)."""
    fig, axes = plt.subplots(len(diff), 1, figsize=(10, 1.5 * len(diff)), sharex=True, sharey=True,
                             layout="constrained")
    for p, (ax, row) in enumerate(zip(np.atleast_1d(axes), diff)):
        ax.vlines(np.arange(len(row)), 0, row, linewidth=0.6)
        ax.set_ylabel(f"R={p + 1}")
    ax.set_xlabel("dimension")
    fig.suptitle("mean h (right) - mean h (wrong)")
    return fig
