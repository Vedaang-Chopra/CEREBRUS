"""One loop-inspection item over its image(s): the input, attention per pass, patch change per pass."""
import math
import textwrap

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from PIL import Image

from adaloop.core.inspect.samples import split_by_image


def _plain(text: str, width: int) -> str:
    """Wrapped text that matplotlib will not read as math."""
    lines = [textwrap.fill(line, width) for line in text.split("\n")]
    return "\n".join(lines).replace("$", r"\$")


def plot_item_images(capture: dict, images: list[Image.Image]) -> Figure:
    """The item's image(s) with the question and the gold answers."""
    fig, axes = plt.subplots(1, len(images), figsize=(max(5.0, 2.8 * len(images)), 4.0), layout="constrained",
                             squeeze=False)
    for number, (ax, image) in enumerate(zip(axes[0], images), start=1):
        ax.imshow(image)
        ax.axis("off")
        if len(images) > 1:
            ax.set_title(f"image {number}")
    gold = list(dict.fromkeys(capture["answers"]))[:5]  # distinct, in order
    width = max(70, 40 * len(images))
    fig.suptitle(_plain(f"{capture['question']}\ngold: {' | '.join(map(str, gold))}", width), fontsize=8)
    return fig


def _overlays(images: list[Image.Image], maps: list[np.ndarray], titles: list[list[str]], cmap: str) -> Figure:
    """Grid of image rows x pass columns; `maps[i]` (n, h, w) over `images[i]`, one colour range for all."""
    n = len(maps[0])
    aspects = [min(max(image.height / image.width, 0.4), 1.6) for image in images]
    panel = 2.2
    fig, axes = plt.subplots(len(images), n, figsize=(panel * n + 0.6, sum(panel * a + 0.5 for a in aspects)),
                             layout="constrained", squeeze=False, height_ratios=aspects)
    limit = max(float(m.max()) for m in maps) or 1.0
    for row, image, values, row_titles in zip(axes, images, maps, titles):
        for ax, value, title in zip(row, values, row_titles):
            ax.imshow(image.convert("L"), cmap="gray")
            shown = ax.imshow(value, cmap=cmap, vmin=0.0, vmax=limit, alpha=0.65,
                              extent=(0, image.width, image.height, 0), interpolation="nearest")
            ax.set_title(title, fontsize=7)
            ax.axis("off")
    fig.colorbar(shown, ax=axes, shrink=0.8)
    return fig


def _as_list(images: Image.Image | list[Image.Image]) -> list[Image.Image]:
    return [images] if isinstance(images, Image.Image) else list(images)


def plot_attention(capture: dict, images: Image.Image | list[Image.Image], layer: int | None = None,
                   head: int | None = None) -> Figure:
    """Attention of the last prompt token on the image patches, per pass (mean over heads, or one `head`).

    Several images: one row each, with the attention mass that image gets.
    """
    stored = capture["layers"][layer or capture["last_layer"]]
    if head is None:
        flat = stored["attn"].float()  # (R, n_vis)
    elif "attn_heads" in stored:
        flat = stored["attn_heads"][:, head].float()
    else:
        raise ValueError("this capture holds no per-head attention (summary captures keep the mean only)")
    maps = [m.numpy() for m in split_by_image(flat, capture["grid_hw"])]
    titles = [[f"pass {p + 1}: mass {m[p].sum():.3f}" for p in range(len(flat))] for m in maps]
    if len(maps) > 1:
        titles = [[f"image {i + 1}, {t}" for t in row] for i, row in enumerate(titles)]
    elif head is None:
        titles = [[f"{t}\nentropy {stored['attn_entropy'][p]:.2f} / {math.log(flat.shape[1]):.2f}"
                   for p, t in enumerate(titles[0])]]
    return _overlays(_as_list(images), maps, titles, "magma")


def plot_patch_change(capture: dict, images: Image.Image | list[Image.Image], layer: int | None = None,
                      relative: bool = True) -> Figure:
    """How much each image-patch state moved from the pass before: passes 2..R, one row per image."""
    stored = capture["layers"][layer or capture["last_layer"]]
    flat = stored["change_rel" if relative else "change"].float()  # (R-1, n_vis)
    label = "||dh|| / ||h||" if relative else "||dh||"
    maps = [m.numpy() for m in split_by_image(flat, capture["grid_hw"])]
    several = len(maps) > 1
    titles = [[(f"image {i + 1}, " if several else "") + f"pass {p + 2}: mean {label} {m[p].mean():.3f}"
               for p in range(len(flat))] for i, m in enumerate(maps)]
    return _overlays(_as_list(images), maps, titles, "viridis")
