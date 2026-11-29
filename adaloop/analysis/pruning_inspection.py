"""Selection grids for one visual-token pruning example."""
from collections.abc import Sequence

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure

from adaloop.orchestration.compress import _select, encode_vision
from adaloop.orchestration.inputs import item_inputs
from adaloop.schemas.items import Item
from adaloop.schemas.vlm import LoadedVLM


def _selection_frame(method: str, indices: Sequence[int], grid_hw: tuple[int, int], n_vis: int) -> pd.DataFrame:
    """One row per visual token with its grid position and kept flag."""
    height, width = grid_hw
    if height * width != n_vis:
        raise ValueError(f"visual tokens {n_vis} do not match grid {grid_hw}")
    kept = set(indices)
    if any(index < 0 or index >= n_vis for index in kept):
        raise ValueError(f"{method} selected an index outside 0..{n_vis - 1}")
    table = pd.DataFrame({"token": range(n_vis)})
    table["method"] = method
    table["row"] = table.token // width
    table["column"] = table.token % width
    table["kept"] = table.token.isin(kept)
    return table


def inspect_pruning_selectors(vlm: LoadedVLM, item: Item, cfg: dict, k: float,
                              methods: Sequence[str]) -> pd.DataFrame:
    """Return each selector's kept visual-token grid for one item at keep fraction `k`."""
    inputs = item_inputs(vlm, item, cfg)
    vision = encode_vision(vlm, inputs)
    _, height, width = inputs["image_grid_thw"][0].tolist()
    tables = []
    for method in methods:
        if method in {"none", "lowres", "cls_iqr"}:
            raise ValueError(f"{method!r} has no fixed-fraction token-selection grid")
        indices, _, _ = _select(vlm, inputs, item, cfg, method, k, vision)
        tables.append(_selection_frame(method, indices.tolist(), (height, width), len(vision.tokens)))
    return pd.concat(tables, ignore_index=True)


def plot_pruning_selection(table: pd.DataFrame) -> Figure:
    """Plot one kept-token mask per selector returned by `inspect_pruning_selectors`."""
    required = {"method", "row", "column", "kept"}
    missing = required - set(table.columns)
    if missing:
        raise ValueError(f"selection table lacks {sorted(missing)}")
    methods = table.method.drop_duplicates().tolist()
    fig, axes = plt.subplots(1, len(methods), figsize=(2.2 * len(methods), 2.5), squeeze=False)
    for axis, method in zip(axes[0], methods):
        part = table[table.method == method]
        mask = part.pivot(index="row", columns="column", values="kept").sort_index().sort_index(axis=1)
        axis.imshow(mask, cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
        axis.set_title(method)
        axis.set_xticks([])
        axis.set_yticks([])
    fig.suptitle("Kept visual tokens")
    return fig
