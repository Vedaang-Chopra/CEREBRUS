"""D1 result plots."""
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from matplotlib.patches import Rectangle


def plot_cost(rows: pd.DataFrame, x: str = "flops_vit") -> plt.Figure:
    """Plot accuracy against a FLOPs field, labelling unmatched token-budget references."""
    fig, ax = plt.subplots()
    for (condition, matched), group in rows.groupby(["condition", "matched"]):
        summary = group.groupby(x)["correct"].mean().sort_index()
        label = condition if matched else f"{condition} (unmatched)"
        ax.plot(summary.index, summary.values, marker="o", label=label,
                linestyle="-" if matched else "--")
    ax.set(xlabel=x, ylabel="Accuracy")
    ax.legend()
    return fig


def plot_qualitative(example: dict) -> plt.Figure:
    """Render source, selected thumbnail and crop, with full-image crop coordinates."""
    image = Image.open(example["image_path"])
    thumbnail = Image.open(example["thumbnail_path"])
    crop = Image.open(example["crop_path"])
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    axes[0].imshow(image)
    x0, y0, x1, y1 = example["crop_box"]
    axes[0].add_patch(Rectangle((x0 * image.width, y0 * image.height),
                                (x1 - x0) * image.width, (y1 - y0) * image.height,
                                fill=False, edgecolor="red", linewidth=2))
    axes[0].set_title("Full image + crop box")
    axes[1].imshow(thumbnail)
    axes[1].set_title("Global thumbnail")
    axes[2].imshow(crop)
    axes[2].set_title(f"{example['condition']} | matched={example['matched']}")
    for ax in axes:
        ax.axis("off")
    fig.suptitle(f"{example['question']}\nPred: {example['pred']} | Gold: {example['answers']}")
    return fig
