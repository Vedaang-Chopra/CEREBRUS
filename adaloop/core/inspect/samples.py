"""Pick one saved loop-inspection item and its images, and split its image-token maps per image (no model)."""
import pandas as pd
import torch
from PIL import Image


def loop_label(pattern: str) -> str:
    """The group of a right-at-R=1..5 pattern ("01111"), for items saved without a label."""
    if set(pattern) == {"1"}:
        return "always_right"
    if set(pattern) == {"0"}:
        return "never_right"
    return "needs_loop" if pattern[0] == "0" and pattern[-1] == "1" else "other"


def _captures(saved: dict) -> dict[str, dict]:
    """{name: capture with "task", "label" and "source"}: the per-task items, then the older ones, then the summary set.

    A name held twice keeps its first (full) capture. Older and summary items take task = benchmark.
    """
    found = {name: {**capture, **saved["meta"]["tasks"][name], "source": "task"}
             for name, capture in saved["tasks"].items()}
    others = [("older", name, capture) for name, capture in saved["items"].items()]
    others += [("summary", f"{c['benchmark']}_{c['split']}_{c['item_id']}", c) for c in saved["summary"]]
    for source, name, capture in others:
        found.setdefault(name, {"task": capture["benchmark"], "label": loop_label(capture["pattern"]),
                                "source": source, **capture})
    return found


def loop_samples(saved: dict) -> pd.DataFrame:
    """One row per selectable item of `load_loop_inspect`: name, task, label, pattern (right at R = 1..5), images,
    source ("task", "older" or "summary")."""
    return pd.DataFrame([{"name": name, "task": c["task"], "label": c["label"], "pattern": c["pattern"],
                          "images": len(image_grids(c["grid_hw"])), "source": c["source"]}
                         for name, c in _captures(saved).items()])


def pick_sample(saved: dict, task: str | None = None, name: str | None = None
                ) -> tuple[str, dict, list[Image.Image] | None]:
    """(name, capture, images) of one item: by `name` (`task` is then not used), else the first of `task`, else the
    first saved.

    Images are <name>.jpg, then <name>_1.jpg, ... in the order of the capture's patch grids; None for a summary item,
    which is saved without images (`sample_images` reads them from the dataset cache).
    """
    captures = _captures(saved)
    matching = [n for n, c in captures.items() if (n == name if name else task in (None, c["task"]))]
    if not matching:
        raise ValueError(f"no saved item with task={task!r}, name={name!r}; have "
                         f"{[(c['task'], n) for n, c in captures.items()]}")
    name = matching[0]
    first = {**saved["images"], **saved["task_images"]}.get(name)
    if first is None:
        return name, captures[name], None
    count = len(image_grids(captures[name]["grid_hw"]))
    paths = [first] + [first.with_name(f"{name}_{i}.jpg") for i in range(1, count)]
    return name, captures[name], [Image.open(path).convert("RGB") for path in paths]


def missing_plots(capture: dict) -> list[str]:
    """The plots and tables this capture cannot give, with what it lacks (summary captures are slim)."""
    stored = capture["layers"][capture["last_layer"]]
    missing = []
    if "h_last" not in stored:
        missing.append("Step-4 last-token state: vectors, size table, geometry, cosines (no h_last saved)")
    if "attn_heads" not in stored:
        missing.append("Step-6 one attention head (head mean only)")
    if len(capture["layers"]) == 1:
        missing.append(f"Step-8 other shared layers (layer {capture['last_layer']} only)")
    return missing


def blank_images(grid_hw: list, side: int = 32) -> list[Image.Image]:
    """One grey canvas per patch grid, `side` pixels per patch, to draw maps on when the image is not here."""
    return [Image.new("RGB", (w * side, h * side), (128, 128, 128)) for h, w in image_grids(grid_hw)]


def image_grids(grid_hw: list) -> list[list[int]]:
    """[[h, w], ...]: a single-image capture stores [h, w], a multi-image one a list of them."""
    return grid_hw if isinstance(grid_hw[0], (list, tuple)) else [grid_hw]


def split_by_image(maps: torch.Tensor, grid_hw: list) -> list[torch.Tensor]:
    """`maps` (n, n_vis) cut into one (n, h, w) block per image; the visual tokens lie image after image."""
    grids = image_grids(grid_hw)
    sizes = [h * w for h, w in grids]
    if sum(sizes) != maps.shape[-1]:
        raise ValueError(f"{maps.shape[-1]} image tokens do not fill the patch grids {grids}")
    return [part.reshape(len(maps), h, w) for part, (h, w) in zip(maps.split(sizes, dim=-1), grids)]
