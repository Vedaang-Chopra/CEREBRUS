"""Accuracy against cost of the stop gates and the simple stopping rules, from the saved stop-gate curves."""
import matplotlib.pyplot as plt
import pandas as pd


def plot_stop_gate(curves: pd.DataFrame, group: str, gates: list[str]) -> plt.Figure:
    """One panel for `group`: fixed R, best fixed R per task and the gates `gates` over lambda; repeat rules and the
    oracle as points. curves: step1_curves rows of one `train_set`."""
    part = curves[curves["group"] == group]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    fixed = part[part["method"].str.startswith("fixed_")].sort_values("cost")
    ax.plot(fixed["cost"], fixed["acc"], "k-o", label="fixed R = 1..5")
    lines = [("best fixed R per task (lambda sweep)", part[part["method"] == "task_fixed"], "--s")]
    lines += [(f"gate: {arch}", part[(part["method"] == "gate") & (part["arch"] == arch)], "-^") for arch in gates]
    for label, line, style in lines:
        line = line.sort_values("cost")
        ax.plot(line["cost"], line["acc"], style, label=label, alpha=0.8)
    for method, marker in (("repeat_token", "X"), ("repeat_string", "P"), ("oracle", "*")):
        point = part[(part["method"] == method) & (part["lam"] == 0)]
        ax.plot(point["cost"], point["acc"], marker, ms=11, label=method)
    ax.set(xlabel="mean FLOPs / (k = 1, R = 3)", ylabel="accuracy, %", title=group)
    ax.legend(fontsize=7)
    fig.tight_layout()
    return fig
