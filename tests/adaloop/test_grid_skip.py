"""CPU checks for skipping a completed pulled main grid."""
import json
from argparse import Namespace
from pathlib import Path

import pandas as pd
from PIL import Image

from adaloop import api
from adaloop.orchestration import compare
from adaloop.schemas.items import Item
from scripts import mvp


CFG = {"k_grid": [0.5, 1.0], "R_grid": [1, 2]}


def _items() -> tuple[list[Item], list[Item]]:
    image = Image.new("RGB", (1, 1))
    gqa = Item("g1", "gqa", "dev", "g1", image, "gqa?", ("yes",))
    textvqa = Item("t1", "textvqa", "val", "t1", image, "textvqa?", ("no",))
    return [gqa, textvqa], [gqa]


def _write_grid(root: Path, rows: list[dict]) -> None:
    (root / "configs").mkdir()
    (root / "configs" / "results.yaml").write_text("grid_main:\n  - pulled/grid\n")
    folder = root / "execution_results" / "pulled" / "grid"
    folder.mkdir(parents=True)
    pd.DataFrame(rows).to_parquet(folder / "grid.parquet", index=False)


def _rows(config_hash: str) -> list[dict]:
    items, rerun_rows = _items()
    return [
        {"benchmark": item.benchmark, "item_id": item.item_id, "split": item.split, "k": k, "R": R,
         "rerun_id": rerun_id, "model_variant": "base", "config_hash": config_hash}
        for rerun_id, run_items in ((0, items), (1, rerun_rows))
        for item in run_items for k in CFG["k_grid"] for R in CFG["R_grid"]
    ]


def test_cmd_grid_skips_a_complete_pulled_grid(tmp_path: Path, monkeypatch, capsys) -> None:
    items, rerun_rows = _items()
    _write_grid(tmp_path, _rows(api.config_hash(CFG)))

    class GridApi:
        grid_config = staticmethod(lambda cfg: cfg)
        grid_items = staticmethod(lambda cfg, root: items)
        noise_items = staticmethod(lambda found, cfg: rerun_rows)
        grid_dir = staticmethod(lambda cfg, root: root / "grid")
        saved_grid_complete = staticmethod(api.saved_grid_complete)

        @staticmethod
        def load_model(cfg):
            raise AssertionError("a completed grid must skip before loading the model")

    monkeypatch.setattr(mvp, "ROOT", tmp_path)
    mvp.cmd_grid(GridApi(), CFG, Namespace(limit=None, per_split=None, force=False, shard=(0, 1)))

    assert capsys.readouterr().out.strip() == "SKIPPED grid: pulled grid_main has every requested main and noise re-run cell for this config"
    print("PASS grid_skip: a complete pulled base grid skips the full grid run")


def test_saved_grid_complete_rejects_one_missing_cell(tmp_path: Path) -> None:
    items, rerun_rows = _items()
    _write_grid(tmp_path, _rows(api.config_hash(CFG))[:-1])

    assert not api.saved_grid_complete(CFG, tmp_path, items, rerun_rows)
    print("PASS grid_skip: one missing noise re-run cell prevents a skip")


def test_saved_grid_complete_rejects_other_config_hash(tmp_path: Path) -> None:
    items, rerun_rows = _items()
    _write_grid(tmp_path, _rows("other"))

    assert not api.saved_grid_complete(CFG, tmp_path, items, rerun_rows)
    print("PASS grid_skip: another config hash prevents a skip")


def test_open_cells_skips_existing_item_ids(tmp_path: Path) -> None:
    items, _ = _items()
    config = {"compare": {"methods": ["random"], "ks": [0.75], "R": 1}}
    cell_cfg = {**config, "compressor": "random", "k": 0.75}
    path = compare._cell_path(tmp_path, "gqa", "random", 0.75, 1, len(items), cell_cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"item_id": "g1", "config_hash": api.config_hash(cell_cfg)}) + "\n")

    paths, done = compare._open_cells(items, config, tmp_path, "gqa", 1)
    assert paths["random", 0.75] == path
    assert done["random", 0.75] == {"g1"}
    print("PASS grid_skip: comparison cells reuse saved item ids")
