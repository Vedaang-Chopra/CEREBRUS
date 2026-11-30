"""Which items share a generation batch (config `batch_grouping`).

`equal_length`: only items with the same number of visual tokens and the same number of other tokens. Compression at
one k then keeps them equally long, so a batch holds no padding. Anything else: consecutive items, left-padded.
"""
import random
from collections.abc import Callable, Hashable, Sequence

import torch

from adaloop.orchestration.inputs import item_inputs
from adaloop.schemas.items import Item
from adaloop.schemas.vlm import LoadedVLM

EQUAL_LENGTH = "equal_length"


def configured_batch_size(cfg: dict, benchmark: str, fallback: int) -> int:
    """Batch size for one benchmark, with config default and caller fallback."""
    sizes = cfg.get("batch_sizes", {})
    return int(sizes.get(benchmark, sizes.get("default", fallback)))


def run_with_oom_split(items: Sequence[Item], run: Callable[[Sequence[Item]], Sequence]) -> tuple[list, int]:
    """Run a batch, recursively bisecting CUDA OOMs; return outputs and split count."""
    try:
        return list(run(items)), 0
    except torch.cuda.OutOfMemoryError as exc:
        torch.cuda.empty_cache()
        if len(items) <= 1:
            ids = [item.item_id for item in items]
            raise RuntimeError(f"CUDA OOM at batch size 1 for item ids {ids}") from exc
        middle = len(items) // 2
        left, left_splits = run_with_oom_split(items[:middle], run)
        right, right_splits = run_with_oom_split(items[middle:], run)
        return left + right, 1 + left_splits + right_splits


def input_key(vlm: LoadedVLM, item: Item, cfg: dict) -> tuple[int, int]:
    """(visual tokens, other tokens) of the item's uncompressed prompt; processor only, no model call."""
    ids = item_inputs(vlm, item, cfg)["input_ids"]  # (1, T)
    n_visual = int((ids == vlm.model.config.image_token_id).sum())
    return n_visual, ids.shape[1] - n_visual


def equal_key_chunks(keys: Sequence[Hashable], batch_size: int) -> list[list[int]]:
    """Indices of `keys` in chunks of at most `batch_size` with one key each, ordered by their first index."""
    groups: dict = {}
    for i, key in enumerate(keys):
        groups.setdefault(key, []).append(i)
    chunks = [group[first : first + batch_size] for group in groups.values()
              for first in range(0, len(group), batch_size)]
    return sorted(chunks, key=lambda chunk: chunk[0])


def item_chunks(vlm: LoadedVLM, items: Sequence[Item], cfg: dict, batch_size: int) -> list[list[Item]]:
    """`items` cut into the generation batches of a run; every item appears once."""
    if batch_size == 1 or cfg.get("batch_grouping") != EQUAL_LENGTH:
        return [list(items[first : first + batch_size]) for first in range(0, len(items), batch_size)]
    chunks = equal_key_chunks([input_key(vlm, item, cfg) for item in items], batch_size)
    if chunks:
        print(f"equal-length batches: {len(items)} items in {len(chunks)} batches (mean {len(items) / len(chunks):.1f}, "
              f"{sum(len(c) == 1 for c in chunks)} alone), batch size {batch_size}")
    return [[items[i] for i in chunk] for chunk in chunks]


def _keys(items: Sequence[Item]) -> frozenset:
    return frozenset((item.benchmark, item.item_id) for item in items)


def reshuffled_chunks(vlm: LoadedVLM, items: Sequence[Item], again: Sequence[Item], cfg: dict,
                      batch_size: int) -> list[list[Item]]:
    """Batches of the noise re-run: only the items of `again`, in a seeded new order (`rerun_batches.seed`).

    The same items in the same batches give bit-identical outputs, so every re-run item must get new batch-mates than
    in the main run over `items`. As in the main run, a batch holds one benchmark and split. An item that is alone in
    both runs has no mates to change. `equal_length` cannot always change them (printed, not an error).
    """
    main = {(i.benchmark, i.item_id): _keys(chunk)
            for chunk in item_chunks(vlm, items, cfg, batch_size) for i in chunk}
    groups: dict = {}
    for item in again:
        groups.setdefault((item.benchmark, item.split), []).append(item)
    strict = cfg.get("batch_grouping") != EQUAL_LENGTH
    for attempt in range(100):  # a chance repeat of a main batch is rare: draw again
        rng = random.Random(f"{cfg['rerun_batches']['seed']}:{attempt}")
        chunks = [chunk for group in groups.values()
                  for chunk in item_chunks(vlm, rng.sample(group, len(group)), cfg, batch_size)]
        kept = [key for chunk in chunks for key in _keys(chunk)
                if len(main[key]) > 1 and main[key] == _keys(chunk)]
        if not kept:
            return chunks
        if not strict:
            print(f"NOTE re-run: {len(kept)} items keep their batch-mates (equal_length)")
            return chunks
    raise ValueError(f"the re-run cannot give these items new batch-mates: {sorted(kept)[:5]}")


def batchable_items(vlm: LoadedVLM, pool: Sequence[Item], cfg: dict, n: int) -> list[Item]:
    """Up to `n` items of `pool` that have the most partners of equal length (for the batch checks)."""
    keys = [input_key(vlm, item, cfg) for item in pool]
    groups = sorted(equal_key_chunks(keys, len(pool)), key=len, reverse=True)
    return [pool[i] for group in groups for i in group][:n]
