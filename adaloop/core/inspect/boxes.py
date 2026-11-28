"""Which image patches a gold box covers, in the model's own patch grid.

The image processor does not stretch the (resized) image onto the grid: it pads it on the right and bottom to a multiple
of the patch side and cuts one image token per patch, row by row. So boxes are mapped in pixels of the resized image.
"""
import math
from collections.abc import Sequence

import torch
from torch.nn import functional as F


def patch_grid(size: tuple[int, int], unit: int) -> tuple[int, int]:
    """(rows, columns) of patches of side `unit` for an image of `size` (width, height)."""
    return math.ceil(size[1] / unit), math.ceil(size[0] / unit)


def box_coverage(boxes: Sequence[Sequence[float]], size: tuple[int, int], unit: int) -> torch.Tensor:
    """(h, w): share of each patch's area inside any box.

    `boxes` are (x1, y1, x2, y2) as fractions of the image; `size` is (width, height) of the image the processor gets.
    Every pixel a box touches counts, so a box smaller than a pixel still marks its patch.
    """
    width, height = size
    h, w = patch_grid(size, unit)
    pixels = torch.zeros(h * unit, w * unit)  # the padded image
    for x1, y1, x2, y2 in boxes:
        left, right = max(0, math.floor(x1 * width)), min(width, math.ceil(x2 * width))
        top, bottom = max(0, math.floor(y1 * height)), min(height, math.ceil(y2 * height))
        pixels[top:bottom, left:right] = 1.0
    return F.avg_pool2d(pixels[None, None], unit)[0, 0]


def image_share(size: tuple[int, int], unit: int) -> torch.Tensor:
    """(h, w): share of each patch that is image and not padding."""
    return box_coverage([(0.0, 0.0, 1.0, 1.0)], size, unit)


def region_means(z: torch.Tensor, coverage: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(mean of `z` (n_vis, D) over the patches the box touches, over the others); NaN for an empty side.

    `coverage` (n_vis,) from `box_coverage`, flattened row by row.
    """
    gold = coverage > 0
    assert len(gold) == len(z), f"{len(gold)} patches in the mask, {len(z)} patch states"
    empty = torch.full((z.shape[1],), float("nan"))
    return (z[gold].mean(dim=0) if gold.any() else empty), (z[~gold].mean(dim=0) if (~gold).any() else empty)
