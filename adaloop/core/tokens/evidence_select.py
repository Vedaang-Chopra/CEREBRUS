"""Gold-box patch selection and evidence recall."""
from collections.abc import Sequence

import torch

from adaloop.core.inspect.boxes import box_coverage


def gold_box_select(grid_hw: tuple[int, int], boxes: Sequence[Sequence[float]], n_keep: int,
                    size: tuple[int, int], unit: int, seed: int = 0) -> torch.Tensor:
    """Select the most box-overlapping patches, then fill to ``n_keep`` uniformly at random.

    ``grid_hw`` is (rows, columns); boxes use image fractions and ``size`` is (width, height).
    """
    rows, columns = grid_hw
    if rows <= 0 or columns <= 0 or n_keep < 1 or n_keep > rows * columns:
        raise ValueError(f"invalid grid {grid_hw} or keep count {n_keep}")
    coverage = box_coverage(boxes, size, unit).flatten()
    if len(coverage) != rows * columns:
        raise ValueError(f"grid {grid_hw} has {rows * columns} patches, boxes map to {len(coverage)}")
    ranked = torch.argsort(coverage, descending=True, stable=True)
    positive = ranked[coverage[ranked] > 0]
    selected = positive[:n_keep]
    if len(selected) < n_keep:
        chosen_mask = torch.zeros(rows * columns, dtype=torch.bool)
        chosen_mask[selected] = True
        remaining = (~chosen_mask).nonzero().flatten()
        generator = torch.Generator().manual_seed(seed)
        fill = remaining[torch.randperm(len(remaining), generator=generator)[:n_keep - len(selected)]]
        selected = torch.cat((selected, fill))
    return selected.sort().values


def evidence_recall(coverage: torch.Tensor, kept_indices: torch.Tensor) -> float:
    """Return the fraction of covered evidence patches present in ``kept_indices``.

    Patches are considered evidence when their box coverage is non-zero. Empty evidence returns NaN.
    """
    evidence = coverage.flatten() > 0
    if not evidence.any():
        return float("nan")
    kept = torch.zeros_like(evidence)
    indices = kept_indices.to(device=evidence.device, dtype=torch.long)
    if indices.numel() and ((indices < 0).any() or (indices >= len(evidence)).any()):
        raise ValueError("kept patch index is outside the coverage grid")
    kept[indices] = True
    return float((evidence & kept).sum()) / int(evidence.sum())


def resume_state(saved: list[dict]) -> tuple[set[tuple[str, str]], dict[str, object | None]]:
    """Build completed item-condition keys and full correctness by normalized item ID."""
    done = {(str(row["item_id"]), row["condition"]) for row in saved}
    saved_full = {str(row["item_id"]): row.get("correct") for row in saved if row["condition"] == "full"}
    return done, saved_full
