"""Plots for question-relevant evidence results."""
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure
from PIL import Image


def plot_evidence_accuracy(table: pd.DataFrame) -> Figure:
    """Accuracy bars by condition; oracle conditions use hatching and explicit labels."""
    fig, ax = plt.subplots(figsize=(10, 4), layout="constrained")
    conditions = list(dict.fromkeys(table["condition"]))
    datasets = list(dict.fromkeys(table["dataset"]))
    width = 0.8 / max(1, len(datasets))
    for index, dataset in enumerate(datasets):
        part = table[table.dataset == dataset].set_index("condition").reindex(conditions)
        bars = ax.bar([i + index * width for i in range(len(conditions))], part.accuracy,
                      width=width, label=dataset)
        for bar, condition in zip(bars, conditions):
            oracle = condition in {"keymap", "gold_box"}
            bar.set_hatch("///" if oracle else None)
            if oracle:
                bar.set_label("oracle" if index == 0 and condition == "keymap" else "_nolegend_")
    ax.set_xticks([i + width * (len(datasets) - 1) / 2 for i in range(len(conditions))], conditions, rotation=30)
    ax.set_ylabel("Accuracy (%)")
    ax.legend()
    return fig


def plot_recall_accuracy(recall: pd.DataFrame, accuracy: pd.DataFrame) -> Figure:
    """Plot evidence recall against accuracy, distinguishing oracle selectors."""
    merged = recall.merge(accuracy, on=["dataset", "condition", "oracle"], suffixes=("_recall", "_accuracy"))
    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    for oracle, part in merged.groupby("oracle"):
        ax.scatter(part.evidence_recall, part.accuracy, marker="^" if oracle else "o",
                   label="oracle" if oracle else "deployable")
        for row in part.itertuples():
            ax.annotate(row.condition, (row.evidence_recall, row.accuracy), fontsize=7)
    ax.set_xlabel("Evidence recall")
    ax.set_ylabel("Accuracy (%)")
    ax.legend()
    return fig


def plot_evidence_overlay(image: Image.Image, boxes, grid_hw: tuple[int, int], kept_indices,
                          attention, title: str = "", attention_grid_hw: tuple[int, int] | None = None) -> Figure:
    """Overlay gold boxes, selected patch grid and normalized attention on one image."""
    import numpy as np
    from matplotlib.patches import Rectangle

    fig, ax = plt.subplots(figsize=(6, 5), layout="constrained")
    ax.imshow(image)
    rows, columns = grid_hw
    width, height = image.size
    for index in kept_indices:
        y, x = divmod(int(index), columns)
        ax.add_patch(Rectangle((x * width / columns, y * height / rows), width / columns, height / rows,
                               fill=False, edgecolor="cyan", linewidth=0.7))
    for x1, y1, x2, y2 in boxes:
        ax.add_patch(Rectangle((x1 * width, y1 * height), (x2 - x1) * width, (y2 - y1) * height,
                               fill=False, edgecolor="lime", linewidth=2))
    if attention is not None:
        heat = np.asarray(attention).reshape(*(attention_grid_hw or grid_hw))
        ax.imshow(heat, alpha=0.35, cmap="magma", extent=(0, width, height, 0), interpolation="nearest")
    ax.set_title(title)
    ax.axis("off")
    return fig
