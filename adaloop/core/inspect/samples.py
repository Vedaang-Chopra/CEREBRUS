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
    """{name: capture with "task" and "label"}: the per-task items first, then the older ones (task = benchmark)."""
    found = {name: {**capture, **saved["meta"]["tasks"][name]} for name, capture in saved["tasks"].items()}
    for name, capture in saved["items"].items():
        found.setdefault(name, {"task": capture["benchmark"], "label": loop_label(capture["pattern"]), **capture})
    return found


def loop_samples(saved: dict) -> pd.DataFrame:
    """One row per selectable item of `load_loop_inspect`: name, task, label, pattern, number of images."""
    return pd.DataFrame([{"name": name, "task": c["task"], "label": c["label"], "pattern": c["pattern"],
                          "images": len(image_grids(c["grid_hw"]))} for name, c in _captures(saved).items()])


def pick_sample(saved: dict, task: str | None = None, name: str | None = None) -> tuple[str, dict, list[Image.Image]]:
    """(name, capture, images) of one item: by `name`, else the first of `task`, else the first saved.

    Images are <name>.jpg, then <name>_1.jpg, ... in the order of the capture's patch grids.
    """
    captures = _captures(saved)
    matching = [n for n, c in captures.items() if name in (None, n) and task in (None, c["task"])]
    if not matching:
        raise ValueError(f"no saved item with task={task!r}, name={name!r}; have "
                         f"{[(c['task'], n) for n, c in captures.items()]}")
    name = matching[0]
    first = {**saved["images"], **saved["task_images"]}[name]
    count = len(image_grids(captures[name]["grid_hw"]))
    paths = [first] + [first.with_name(f"{name}_{i}.jpg") for i in range(1, count)]
    return name, captures[name], [Image.open(path).convert("RGB") for path in paths]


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
