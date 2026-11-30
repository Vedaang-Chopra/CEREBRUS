"""Pure window selectors for relevance maps."""
import random


def relevance_window(scores: list[list[float]], height: int, width: int) -> tuple[int, int]:
    """Return the top-left window with the largest summed score."""
    if not scores or not scores[0] or not 0 < height <= len(scores) or not 0 < width <= len(scores[0]):
        raise ValueError("window dimensions must fit a non-empty score map")
    return max(((r, c) for r in range(len(scores) - height + 1) for c in range(len(scores[0]) - width + 1)),
               key=lambda pos: sum(scores[r][c] for r in range(pos[0], pos[0] + height)
                                   for c in range(pos[1], pos[1] + width)))


def random_window(rows: int, cols: int, height: int, width: int, seed: int) -> tuple[int, int]:
    """Choose a reproducible valid top-left window."""
    if min(rows, cols, height, width) < 1 or height > rows or width > cols:
        raise ValueError("window dimensions must fit the score map")
    rng = random.Random(seed)
    return rng.randrange(rows - height + 1), rng.randrange(cols - width + 1)
