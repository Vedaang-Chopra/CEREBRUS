"""Image geometry for matched-budget thumbnail and crop inputs."""
from math import ceil, sqrt


def visual_tokens(size: tuple[int, int], patch_px: int = 20, merge: int = 2) -> int:
    """Count merged 2x2 patch units using the processor grid's ceil rule."""
    width, height = size
    unit = patch_px * merge
    if min(width, height, patch_px, merge) < 1:
        raise ValueError("image dimensions, patch_px and merge must be positive")
    return ceil(height / unit) * ceil(width / unit)


def thumbnail_size(size: tuple[int, int], target_tokens: int, patch_px: int = 20,
                   merge: int = 2) -> tuple[int, int]:
    """Choose an aspect-preserving thumbnail with token count nearest the target."""
    if target_tokens < 1 or min(size) < 1:
        raise ValueError("image dimensions and target_tokens must be positive")
    unit = patch_px * merge
    width, height = size
    scale = sqrt(target_tokens / visual_tokens(size, patch_px, merge))
    estimate = max(unit, round(width * scale)), max(unit, round(height * scale))
    # Search nearby processor-aligned sides so ceil rounding does not systematically overshoot.
    return min(((max(unit, estimate[0] + dx), max(unit, estimate[1] + dy))
                for dx in range(-unit, unit + 1) for dy in range(-unit, unit + 1)),
               key=lambda candidate: (abs(visual_tokens(candidate, patch_px, merge) - target_tokens),
                                      candidate[0] * candidate[1]))


def crop_box(size: tuple[int, int], center: tuple[float, float], target_tokens: int,
             aspect: float | None = None, patch_px: int = 20, merge: int = 2) -> tuple[int, int, int, int]:
    """Create an in-bounds crop around a pixel center with a clamped aspect ratio."""
    width, height = size
    if target_tokens < 1 or min(width, height, patch_px, merge) < 1:
        raise ValueError("image dimensions and target_tokens must be positive")
    ratio = min(max(aspect or width / height, 0.25), 4.0)
    unit = patch_px * merge
    # Whole token units, so the processor's ceil rule cannot push the crop over its token target.
    max_w, max_h = max(1, width // unit), max(1, height // unit)
    best = (1, 1)
    for n_h in range(1, min(max_h, target_tokens) + 1):
        n_w = min(max_w, target_tokens // n_h, max(1, round(n_h * ratio)))
        if n_w * n_h > best[0] * best[1] or (n_w * n_h == best[0] * best[1]
                                             and abs(n_w / n_h - ratio) < abs(best[0] / best[1] - ratio)):
            best = (n_w, n_h)
    crop_w, crop_h = min(width, best[0] * unit), min(height, best[1] * unit)
    cx, cy = center
    left = min(max(round(cx - crop_w / 2), 0), width - crop_w)
    top = min(max(round(cy - crop_h / 2), 0), height - crop_h)
    return left, top, left + crop_w, top + crop_h
