"""Figures of one saved loop-inspection capture, and of the many-item summary."""
import math

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from PIL import Image

from adaloop.core.inspect.tables import pass_cosines, vector_table


def _layer(capture: dict, layer: int | None) -> dict:
    return capture["layers"][layer or capture["last_layer"]]


def _tile_shape(d: int) -> tuple[int, int]:
    """(rows, cols) closest to a square with rows * cols = d."""
    rows = next(r for r in range(int(math.isqrt(d)), 0, -1) if d % r == 0)
    return rows, d // rows


def plot_pass_vectors(capture: dict, layer: int | None = None) -> Figure:
    """Top row: the last-token state of each pass as an image; bottom row: h_p - h_{p-1}.

    Each row has one symmetric colour range (99th percentile of |value|), so passes compare directly.
    """
    h = _layer(capture, layer)["h_last"].float().numpy()  # (R, D)
    R, shape = len(h), _tile_shape(h.shape[1])
    delta = np.diff(h, axis=0)  # (R-1, D)
    fig, axes = plt.subplots(2, R, figsize=(2.0 * R, 4.4), layout="constrained")
    for row, (values, first, label) in enumerate([(h, 0, "h"), (delta, 1, "h_p - h_(p-1)")]):
        limit = float(np.percentile(np.abs(values), 99)) or 1.0
        for p in range(R):
            ax = axes[row, p]
            ax.set_xticks([])
            ax.set_yticks([])
            if p < first:
                ax.axis("off")
                continue
            shown = ax.imshow(values[p - first].reshape(shape), cmap="RdBu_r", vmin=-limit, vmax=limit,
                              interpolation="nearest")
            ax.set_title(f"{label}, pass {p + 1}")
        fig.colorbar(shown, ax=axes[row], shrink=0.8)
    return fig


def plot_pass_geometry(capture: dict, layer: int | None = None) -> Figure:
    """Norm and change per pass of the last-token state, and the cosine matrix between passes."""
    table = vector_table(capture, layer)
    cosine = pass_cosines(_layer(capture, layer)["h_last"]).numpy()
    R = len(cosine)
    fig, (norms, change, matrix) = plt.subplots(1, 3, figsize=(8.5, 2.6), layout="constrained")
    norms.plot(table["pass"], table["norm"], marker="o")
    norms.set(title="||h_p||", xlabel="pass", xticks=range(1, R + 1))
    change.plot(table["pass"], table["delta_rel"], marker="o")
    change.set(title="||h_p - h_(p-1)|| / ||h_(p-1)||", xlabel="pass", xticks=range(1, R + 1))
    shown = matrix.imshow(cosine, cmap="viridis")
    matrix.set(title="cosine between passes", xticks=range(R), yticks=range(R),
               xticklabels=range(1, R + 1), yticklabels=range(1, R + 1))
    for i in range(R):
        for j in range(R):
            color = "black" if cosine[i, j] > (cosine.min() + cosine.max()) / 2 else "white"  # readable on viridis
            matrix.text(j, i, f"{cosine[i, j]:.3f}", ha="center", va="center", fontsize=5, color=color)
    fig.colorbar(shown, ax=matrix)
    return fig


def plot_readout(capture: dict) -> Figure:
    """Entropy of the first answer token and its KL to the previous and to the last pass."""
    out = capture["readout"]
    passes = range(1, len(out["entropy"]) + 1)
    fig, (entropy, kl) = plt.subplots(1, 2, figsize=(6.5, 2.4), layout="constrained")
    entropy.plot(passes, out["entropy"].tolist(), marker="o")
    entropy.set(title="entropy (nats)", xlabel="pass", xticks=passes)
    kl.plot(passes, out["kl_prev"].tolist(), marker="o", label="KL(p || p-1)")
    kl.plot(passes, out["kl_last"].tolist(), marker="s", label="KL(p || last)")
    kl.set(title="KL (nats)", xlabel="pass", xticks=passes)
    kl.legend()
    return fig


def _overlays(image: Image.Image, maps: np.ndarray, grid_hw: list[int], titles: list[str], cmap: str) -> Figure:
    """One panel per row of `maps` (n, n_vis), drawn over the image on a shared colour range."""
    width, height = image.size
    panel = 2.2
    fig, axes = plt.subplots(1, len(maps), figsize=(panel * len(maps), panel * min(height / width, 1.6) + 0.7),
                             layout="constrained", squeeze=False)
    limit = float(maps.max()) or 1.0
    for ax, values, title in zip(axes[0], maps, titles):
        ax.imshow(image.convert("L"), cmap="gray")
        shown = ax.imshow(values.reshape(grid_hw), cmap=cmap, vmin=0.0, vmax=limit, alpha=0.65,
                          extent=(0, width, height, 0), interpolation="nearest")
        ax.set_title(title)
        ax.axis("off")
    fig.colorbar(shown, ax=axes[0], shrink=0.8)
    return fig


def plot_attention(capture: dict, image: Image.Image, layer: int | None = None, head: int | None = None) -> Figure:
    """Attention of the last prompt token on the image patches, per pass (mean over heads, or one `head`)."""
    stored = _layer(capture, layer)
    if head is None:
        maps = stored["attn"].float().numpy()  # (R, n_vis)
    else:
        if "attn_heads" not in stored:
            raise ValueError("this capture holds no per-head attention (summary captures keep the mean only)")
        maps = stored["attn_heads"][:, head].float().numpy()
    titles = [f"pass {p + 1}: mass {m.sum():.3f}" for p, m in enumerate(maps)]
    if head is None:
        titles = [f"{t}\nentropy {stored['attn_entropy'][p]:.2f} / {math.log(maps.shape[1]):.2f}"
                  for p, t in enumerate(titles)]
    return _overlays(image, maps, capture["grid_hw"], titles, "magma")


def plot_patch_change(capture: dict, image: Image.Image, layer: int | None = None, relative: bool = True) -> Figure:
    """How much each image-patch state moved from the pass before: passes 2..R."""
    maps = _layer(capture, layer)["change_rel" if relative else "change"].float().numpy()  # (R-1, n_vis)
    label = "||dh|| / ||h||" if relative else "||dh||"
    titles = [f"pass {p + 2}: mean {label} {m.mean():.3f}" for p, m in enumerate(maps)]
    return _overlays(image, maps, capture["grid_hw"], titles, "viridis")


def plot_layers(capture: dict) -> Figure:
    """Layer x pass: relative change of the last-token state, mean patch change, image attention mass.

    Needs a capture of several layers (`--all-layers`).
    """
    layers = sorted(capture["layers"])
    if len(layers) < 2:
        raise ValueError("one layer saved: run the capture with all layers")
    last_token = np.array([vector_table(capture, i)["delta_rel"].to_numpy()[1:] for i in layers])
    patches = np.array([capture["layers"][i]["change_rel"].float().mean(dim=-1).numpy() for i in layers])
    mass = np.array([capture["layers"][i]["vis_mass"].numpy() for i in layers])
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 3.4), layout="constrained")
    for ax, values, title, first in [(axes[0], last_token, "last token, relative change", 2),
                                     (axes[1], patches, "image patches, relative change", 2),
                                     (axes[2], mass, "attention mass on image", 1)]:
        shown = ax.imshow(values, cmap="viridis", aspect="auto")
        ax.set(title=title, xlabel="pass", ylabel="layer", yticks=range(len(layers)), yticklabels=layers,
               xticks=range(values.shape[1]), xticklabels=range(first, first + values.shape[1]))
        fig.colorbar(shown, ax=ax)
    return fig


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
