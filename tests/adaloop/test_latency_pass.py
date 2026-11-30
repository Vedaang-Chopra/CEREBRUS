"""CPU checks for resumable batch-one latency rows."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from adaloop.orchestration import latency_pass
from adaloop.schemas.items import Item
from PIL import Image


def test_latency_pass_writes_required_metrics_and_skips_done(tmp_path: Path, monkeypatch) -> None:
    item = Item("i1", "gqa", "dev", "img1", Image.new("RGB", (1, 1)), "q", ("a",))
    monkeypatch.setattr(latency_pass, "cost_params", lambda model: object())
    monkeypatch.setattr(latency_pass, "row_flops", lambda params, row: {
        "flops_vit": 1, "flops_prefill": 2, "flops_decode": 3, "flops_total": 6,
    })
    monkeypatch.setattr(latency_pass, "evaluate_item", lambda vlm, item, cfg, R: {
        "item_id": item.item_id, "n_input": 3, "n_out_tokens": 1, "R": R, "grid_hw": [1, 1],
        "compression_flops": 0, "compression_s": 0.2, "vit_s": 0.3, "ttft_s": 0.4,
        "generate_s": 0.5, "peak_mem_gb": 1.2, "batch_size": 1,
    })
    config = {"latency_items": 4, "latency": {"cells": [{"method": "random", "k": 0.75, "R": 1}]}}
    path = tmp_path / "latency.jsonl"
    written = latency_pass.run_latency_pass(SimpleNamespace(model=object()), {"gqa": [item]}, config, path)
    assert len(written) == 1
    assert written[0]["method"] == "random" and written[0]["k"] == 0.75 and written[0]["R"] == 1
    assert written[0]["flops_vit"] == 1 and written[0]["latency_s"] == 1.0
    assert written[0]["decode_s"] == pytest.approx(0.1) and written[0]["peak_mem_gb"] == 1.2
    before = path.read_text()
    assert latency_pass.run_latency_pass(SimpleNamespace(model=object()), {"gqa": [item]}, config, path) == []
    assert path.read_text() == before
    assert len([json.loads(line) for line in path.read_text().splitlines()]) == 1
