"""CPU checks for retrying CUDA OOM batches by bisection."""
import pytest
import torch
from PIL import Image

from adaloop.orchestration.batching import configured_batch_size, run_with_oom_split
from adaloop.schemas.items import Item


def _item(index: int) -> Item:
    return Item(str(index), "gqa", "dev", str(index), Image.new("RGB", (1, 1)), "question", ("answer",))


def test_configured_batch_size_uses_benchmark_then_default() -> None:
    cfg = {"batch_sizes": {"default": 8, "docvqa": 4}}
    assert configured_batch_size(cfg, "docvqa", 16) == 4
    assert configured_batch_size(cfg, "gqa", 16) == 8
    assert configured_batch_size({}, "gqa", 16) == 16


def test_oom_split_retries_halves_and_preserves_order(monkeypatch) -> None:
    items = [_item(index) for index in range(8)]
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    def runner(batch):
        if len(batch) > 2:
            raise torch.cuda.OutOfMemoryError("fake OOM")
        return [item.item_id for item in batch]

    rows, splits = run_with_oom_split(items, runner)
    assert rows == [str(index) for index in range(8)]
    assert splits == 3


def test_oom_split_single_item_error_names_item(monkeypatch) -> None:
    item = Item("sample-7", "gqa", "dev", "sample-7", Image.new("RGB", (1, 1)), "question", ("answer",))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    def runner(batch):
        raise torch.cuda.OutOfMemoryError("fake OOM")

    with pytest.raises(RuntimeError, match="sample-7"):
        run_with_oom_split([item], runner)
