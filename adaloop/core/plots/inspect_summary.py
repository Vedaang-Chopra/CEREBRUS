"""Loop-inspection figures over many items: the summary set by benchmark, and one line per task."""
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure


def plot_inspect_summary(table: pd.DataFrame) -> Figure:
    """Mean per pass over the summary items, one line per benchmark (`summary_table`)."""
    names = ["vis_mass", "attn_entropy", "entropy", "kl_prev", "kl_last", "patch_change_rel"]
    means = table.groupby(["benchmark", "pass"])[names].mean()
    fig, axes = plt.subplots(2, 3, figsize=(8.5, 4.6), layout="constrained")
    for ax, name in zip(axes.flat, names):
        for benchmark, rows in means[name].groupby(level="benchmark"):
            ax.plot(rows.index.get_level_values("pass"), rows.to_numpy(), marker="o", label=benchmark)
        ax.set(title=name, xlabel="pass", xticks=sorted(table["pass"].unique()))
    axes.flat[0].legend()
    return fig


def plot_task_signals(table: pd.DataFrame) -> Figure:
    """Image attention mass, patch change and readout KL per pass: a line per task, the summary set in black."""
    names = {"vis_mass": "attention mass on image", "patch_change_rel": "patch change (relative)",
             "kl_prev": "readout KL(p || p-1)", "kl_last": "readout KL(p || last)"}
    means = table.groupby(["group", "pass"], sort=False)[list(names)].mean()
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 5.6), layout="constrained")
    colors = plt.get_cmap("tab20")
    groups = list(dict.fromkeys(table["group"]))
    for ax, (name, title) in zip(axes.flat, names.items()):
        for i, group in enumerate(groups):
            style = ({"color": "black", "linewidth": 2.5, "linestyle": "--"} if group.startswith("summary set")
                     else {"color": colors(i % 20)})
            values = means.loc[group, name]
            ax.plot(values.index, values.to_numpy(), marker="o", markersize=3, label=group, **style)
        ax.set(title=title, xlabel="pass", xticks=sorted(table["pass"].unique()))
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside right center", fontsize=7)
    return fig
