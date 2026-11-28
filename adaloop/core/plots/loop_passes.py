"""nb14 figures: per-pass feature distributions and the 2-D view of the pass states."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from adaloop.core.plots.colors import OKABE_ITO
from adaloop.core.signals.patterns import PATTERNS

PATTERN_COLORS = dict(zip(PATTERNS, [OKABE_ITO[c] for c in
                                     ("bluish_green", "vermillion", "blue", "orange", "reddish_purple")]))
RIGHT_COLORS = {True: OKABE_ITO["bluish_green"], False: OKABE_ITO["vermillion"]}
# heavy-tailed features: linear up to this value, log above
SYMLOG = {"entropy": 1e-3, "kl_prev": 1e-4}


def plot_pass_distributions(table: pd.DataFrame, by: str) -> Figure:
    """Box plots per pass of every feature of `pass_feature_table`, split by `by`: 'pattern' or 'correct'."""
    colors = PATTERN_COLORS if by == "pattern" else RIGHT_COLORS
    names = {key: key if by == "pattern" else ("right" if key else "wrong") for key in colors}
    features = ["delta_norm", "kl_prev", "top1_prob", "entropy", "vis_attn_mass",
                *[c for c in table.columns if c.startswith("cos_to_")]]
    Rs = sorted(table["R"].unique())
    fig, axes = plt.subplots(2, 4, figsize=(13, 6), layout="constrained")
    width = 0.8 / len(colors)
    for ax, feature in zip(axes.flat, features):
        for g, (key, color) in enumerate(colors.items()):
            values = [table.loc[(table["R"] == R) & (table[by] == key), feature].dropna() for R in Rs]
            at = [R - 0.4 + width * (g + 0.5) for R, v in zip(Rs, values) if len(v)]
            if at:
                boxes = ax.boxplot([v for v in values if len(v)], positions=at, widths=width * 0.9,
                                   showfliers=False, patch_artist=True, manage_ticks=False,
                                   medianprops={"color": "black"})
                for box in boxes["boxes"]:
                    box.set(facecolor=color, linewidth=0.5)
        if feature in SYMLOG:
            ax.set_yscale("symlog", linthresh=SYMLOG[feature])
        ax.set(title=feature, xlabel="R", xticks=Rs)
    for ax in axes.flat[len(features):]:
        ax.axis("off")
    first = table[table["R"] == Rs[0]]
    # right / wrong membership changes with R, so only the pattern counts are fixed
    labels = [f"{names[k]} (n={(first[by] == k).sum()})" if by == "pattern" else names[k] for k in colors]
    axes.flat[-1].legend([Patch(color=c) for c in colors.values()], labels, loc="center", title=by)
    return fig


def plot_pass_embedding(points: np.ndarray, table: pd.DataFrame, trajectories: np.ndarray,
                        method: str = "PCA") -> Figure:
    """All items x passes in 2-D, coloured by pass, right / wrong and pattern; lines for the `trajectories` rows.

    points: (N, P, 2); table: `pass_feature_table` (pass by pass, items in the order of `points`).
    """
    n, P, _ = points.shape
    flat = points.transpose(1, 0, 2).reshape(n * P, 2)  # the row order of `table`
    pattern = table["pattern"].to_numpy()[:n]
    pass_colors = plt.get_cmap("viridis")(np.linspace(0, 0.95, P))
    fig, axes = plt.subplots(2, 2, figsize=(11, 9), layout="constrained")
    views = [("pass", [pass_colors[R - 1] for R in table["R"]], {f"R={p + 1}": pass_colors[p] for p in range(P)}),
             ("right / wrong", [RIGHT_COLORS[c] for c in table["correct"]],
              {"right": RIGHT_COLORS[True], "wrong": RIGHT_COLORS[False]}),
             ("pattern", [PATTERN_COLORS[p] for p in table["pattern"]], PATTERN_COLORS)]
    order = np.random.default_rng(0).permutation(len(flat))  # so no group is always drawn on top
    for ax, (title, colors, legend) in zip(axes.flat, views):
        ax.scatter(*flat[order].T, c=[colors[i] for i in order], s=3, alpha=0.5, linewidths=0)
        ax.legend([Line2D([], [], marker="o", ls="", color=c) for c in legend.values()], list(legend))
        ax.set_title(f"{method}: {title}")
    ax = axes.flat[3]
    ax.scatter(*flat.T, c="#DDDDDD", s=3, linewidths=0)
    for i in trajectories:
        ax.plot(*points[i].T, color=PATTERN_COLORS[pattern[i]], marker="o", markersize=3)
        ax.annotate(f"{pattern[i]} R1", points[i, 0], fontsize=6)
    ax.set_title(f"{method}: {len(trajectories)} items, R=1 -> R={P} (colour = pattern)")
    return fig
