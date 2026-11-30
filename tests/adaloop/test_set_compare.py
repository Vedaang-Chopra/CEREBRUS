"""Set-B method comparison with CPU fakes."""
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from adaloop import api
from adaloop.orchestration import set_compare
from adaloop.schemas.items import Item


CFG_COMPARE = {
    "out_dir": "execution_results/02_pruning/set_compare",
    "stage1": {"methods": ["random", "divprune"], "ks": [0.25, 0.5], "R": [1], "include_full": True},
    "stage2": {"top_methods": [], "ks": [0.25, 0.5], "R": [1, 2, 3, 4, 5]},
}


def _item(name: str) -> Item:
    return Item(benchmark="gqa", item_id=name, split="dev", question="q", answers=["a"], image_id=name,
                image=None, meta={})


def test_cells_include_configured_stage1_and_optional_stage2() -> None:
    cells = api.set_compare_cells(CFG_COMPARE)
    assert [(row["method"], row["k"], row["R"]) for row in cells] == [
        ("none", 1.0, 1), ("random", 0.25, 1), ("random", 0.5, 1),
        ("divprune", 0.25, 1), ("divprune", 0.5, 1),
    ]
    config = {**CFG_COMPARE, "stage2": {**CFG_COMPARE["stage2"], "top_methods": ["random"]}}
    assert sum(cell["stage"] == "stage2" for cell in api.set_compare_cells(config)) == 10


def test_run_batches_resumes_and_never_runs_grid_covered_divprune(tmp_path: Path, monkeypatch) -> None:
    item = _item("i1")
    calls = []
    monkeypatch.setattr(set_compare, "cost_params", lambda model: object())
    monkeypatch.setattr(set_compare, "row_flops", lambda params, row: {
        "flops_vit": 1, "flops_prefill": 2, "flops_decode": 3, "flops_total": 12,
    })
    monkeypatch.setattr(set_compare, "run_chunks", lambda vlms, items, cfg, R, batch: calls.append((cfg["compressor"], R, batch)) or
                        [(0, [{"item_id": it.item_id, "correct": 1.0} for it in items])])
    cells = [
        {"stage": "stage1", "method": "random", "k": 0.25, "R": 1},
        {"stage": "stage1", "method": "divprune", "k": 0.25, "R": 1},
        {"stage": "stage1", "method": "none", "k": 1.0, "R": 1},
    ]
    base_cfg = {"grid_batch": {"size": 8}, "compressor": "divprune"}
    output = tmp_path / "set_compare"
    paths = set_compare.run_set_compare([SimpleNamespace(model=object())], [item], {"gqa": base_cfg}, cells, output)
    assert len(paths) == 3
    assert not paths[1].exists() and not paths[2].exists()
    assert calls == [("random", 1, 8)]
    saved = [json.loads(line) for line in paths[0].read_text().splitlines()]
    assert saved[0]["flops_total"] == 12 and saved[0]["method"] == "random"
    assert all(saved[0][name] > 0 for name in ("flops_vit", "flops_prefill", "flops_decode"))
    assert saved[0]["vit_in_generate"] is False
    contents = paths[0].read_text()
    set_compare.run_set_compare([SimpleNamespace(model=object())], [item], {"gqa": base_cfg}, cells, output)
    assert paths[0].read_text() == contents
    assert calls == [("random", 1, 8)]


def test_load_set_compare_adds_grid_cells_and_uses_requested_coverage(tmp_path: Path, monkeypatch) -> None:
    out = tmp_path / CFG_COMPARE["out_dir"] / "gqa"
    out.mkdir(parents=True)
    (out / "random.jsonl").write_text(json.dumps({"dataset": "gqa", "item_id": "i1", "method": "random",
                                                    "k": 0.25, "R": 1, "correct": 1, "flops_total": 3}) + "\n")
    grid = pd.DataFrame([
        {"dataset": "gqa", "item_id": "i1", "k": 0.25, "R": 1, "correct": 0, "flops_total": 4},
        {"dataset": "gqa", "item_id": "i1", "k": 1.0, "R": 1, "correct": 1, "flops_total": 8},
    ])
    monkeypatch.setattr(set_compare, "load_b_grid", lambda root, n_items: grid)
    config = {**CFG_COMPARE, "stage2": {**CFG_COMPARE["stage2"], "top_methods": []}}
    table = api.load_set_compare(tmp_path, config, n_items=7)
    assert set(table["method"]) == {"random", "divprune", "none"}
    coverage = table.attrs["coverage"]
    assert len(coverage) == len(api.set_compare_cells(config))
    assert coverage.loc[coverage.method == "random", "found"].iloc[0] == 1
    assert coverage.loc[coverage.method == "random", "missing"].iloc[0] == 6


def test_stage2_empty_has_no_cells() -> None:
    config = {**CFG_COMPARE, "stage1": {"methods": [], "ks": [], "R": [1], "include_full": False}}
    assert not [cell for cell in api.set_compare_cells(config) if cell["stage"] == "stage2"]
