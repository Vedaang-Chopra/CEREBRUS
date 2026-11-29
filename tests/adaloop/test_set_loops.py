"""CPU tests for set-A loop orchestration and score summaries."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

from adaloop import api
from adaloop.orchestration import set_loops
from adaloop.schemas.items import Item


def _item(dataset: str, item_id: str) -> Item:
    return Item(item_id=item_id, benchmark=dataset, split="dev", image_id=item_id, image=Image.new("RGB", (1, 1)),
                question="What?", answers=("yes",), meta={})


def test_run_set_loops_uses_dataset_config_and_full_image(monkeypatch) -> None:
    items = [_item("gqa", "a"), _item("chartqa", "b")]
    configs = {"gqa": {"k": 0.5}, "chartqa": {"k": 0.25}}
    calls = []

    def fake_evaluate(vlm, item, cfg, R):
        calls.append((item.benchmark, cfg["k"], R))
        return {"benchmark": item.benchmark, "item_id": item.item_id, "R": R, "correct": float(R > 1)}

    monkeypatch.setattr(set_loops, "evaluate_item", fake_evaluate)
    rows = api.run_set_loops(SimpleNamespace(), items, configs, [1, 3], 0.75)

    assert len(rows) == 4
    assert calls == [("gqa", 0.75, 1), ("gqa", 0.75, 3), ("chartqa", 0.75, 1), ("chartqa", 0.75, 3)]


def test_run_set_loops_rejects_missing_config_and_invalid_R() -> None:
    with pytest.raises(ValueError, match="missing evaluation config"):
        api.run_set_loops(SimpleNamespace(), [_item("gqa", "a")], {}, [1], 1.0)
    with pytest.raises(ValueError, match="positive loop counts"):
        api.run_set_loops(SimpleNamespace(), [], {}, [0], 1.0)


def test_loop_score_table_reports_means_and_transitions() -> None:
    rows = [
        {"benchmark": "gqa", "item_id": "gain", "R": R, "correct": float(R == 5)}
        for R in (1, 5)
    ] + [
        {"benchmark": "gqa", "item_id": "lose", "R": R, "correct": float(R == 1)}
        for R in (1, 5)
    ]
    table = api.loop_score_table(rows)
    assert table.loc["gqa", "R=1"] == table.loc["gqa", "R=5"] == 0.5
    assert table.loc["gqa", "gain"] == table.loc["gqa", "lose"] == 1
    assert table.loc["gqa", "flip"] == 2
    ungraded = api.loop_score_table([{**rows[0], "benchmark": "judge_data", "correct": None}])
    assert ungraded.loc["judge_data", "ungraded"] == 1


def test_save_set_loop_rows_writes_jsonl(tmp_path: Path) -> None:
    rows = [{"benchmark": "gqa", "item_id": "a", "correct": 1.0}]
    path = api.save_set_loop_rows(rows, tmp_path / "set_a_loops.jsonl")
    assert json.loads(path.read_text().splitlines()[0]) == rows[0]
