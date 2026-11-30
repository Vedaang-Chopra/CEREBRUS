"""Resumable method comparison on the fixed set-B items."""
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import pandas as pd

from adaloop.analysis.b_grid import load_b_grid
from adaloop.core.cost.flops import cost_params, row_flops
from adaloop.orchestration.batching import run_with_oom_split
from adaloop.orchestration.compare import comparison_cells
from adaloop.orchestration.evaluate import read_results, run_chunks
from adaloop.schemas.items import Item
from adaloop.schemas.vlm import LoadedVLM
from utils.hashing import config_hash


def set_compare_cells(cfg_compare: dict) -> list[dict]:
    """Return normalized method/k/R cells from the configured stage definitions."""
    cells = []
    for stage_name in ("stage1", "stage2"):
        stage = cfg_compare[stage_name]
        if stage_name == "stage1":
            stage_cells = comparison_cells({"compare": {"methods": stage["methods"], "ks": stage["ks"]}})
            if not stage.get("include_full"):
                stage_cells = [cell for cell in stage_cells if cell != ("none", 1.0)]
        else:
            stage_cells = [(method, k) for method in stage.get("top_methods", []) for k in stage["ks"]]
        for method, k in stage_cells:
            for R in stage["R"]:
                cell = {"stage": stage_name, "method": method, "k": float(k), "R": int(R)}
                if cell not in cells:
                    cells.append(cell)
    return cells


def _cell_config(cfg: dict, cell: dict) -> dict:
    """Make the exact compression config used for one cell."""
    return {**cfg, "compressor": cell["method"], "k": cell["k"]}


def _cell_path(out_dir: Path, dataset: str, cfg: dict, cell: dict) -> Path:
    """Return the stable result path for one dataset and comparison cell."""
    digest = config_hash({**_cell_config(cfg, cell), "R": cell["R"]})
    return out_dir / dataset / f"{cell['method']}_k{round(cell['k'] * 100)}_R{cell['R']}_{digest}.jsonl"


def _is_complete(path: Path, item_ids: set[str], digest: str) -> bool:
    """Whether a saved file contains a valid row for every requested item."""
    rows = read_results(path) if path.is_file() else []
    matching = {str(row.get("item_id")) for row in rows if row.get("config_hash") == digest}
    return bool(item_ids) and item_ids <= matching


def run_set_compare(vlms: Sequence[LoadedVLM], items: Sequence[Item], cfgs_by_dataset: Mapping[str, dict],
                    cells: Sequence[dict], out_dir: str | Path) -> list[Path]:
    """Run missing comparison rows in batches, keeping completed dataset/cell files untouched."""
    if not vlms:
        raise ValueError("run_set_compare needs at least one loaded model")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    grouped = {name: [item for item in items if item.benchmark == name] for name in dict.fromkeys(i.benchmark for i in items)}
    for dataset, dataset_items in grouped.items():
        if dataset not in cfgs_by_dataset:
            raise ValueError(f"missing model config for dataset {dataset!r}")
        cfg = cfgs_by_dataset[dataset]
        batch_size = cfg["grid_batch"]["size"]
        params = cost_params(vlms[0].model)
        for cell in cells:
            path = _cell_path(out_dir, dataset, cfg, cell)
            paths.append(path)
            if cell["method"] == "divprune" or (
                cell["method"] == "none" and cell["k"] == 1.0 and cell["R"] == 1
            ):
                continue
            cell_cfg = _cell_config(cfg, cell)
            digest = config_hash(cell_cfg)
            wanted = {str(item.item_id) for item in dataset_items}
            if _is_complete(path, wanted, digest):
                continue
            existing = read_results(path) if path.is_file() else []
            done = {str(row["item_id"]) for row in existing if row.get("config_hash") == digest}
            pending = [item for item in dataset_items if str(item.item_id) not in done]
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a") as handle:
                chunk_rows, oom_splits = run_with_oom_split(
                    pending, lambda part: [(copy, row) for copy, rows in
                                           run_chunks(vlms, part, cell_cfg, cell["R"], batch_size) for row in rows])
                for copy_index, row in chunk_rows:
                        handle.write(json.dumps({**row, "stage": cell["stage"], "method": cell["method"],
                                                 "k": cell["k"], "R": cell["R"],
                                                 **row_flops(params, row),
                                                 "vit_in_generate": cell["method"] in ("none", "lowres"),
                                                 "oom_splits": oom_splits,
                                                 "run_tag": cfg.get("run_tag"),
                                                 "config_hash": digest, "copy": copy_index,
                                                 "n_copies": len(vlms)}) + "\n")
    return paths


def load_set_compare(root: str | Path, cfg_compare: dict, n_items: int) -> pd.DataFrame:
    """Load comparison JSONL and reusable grid rows with expected per-dataset-cell coverage."""
    root = Path(root)
    cells = set_compare_cells(cfg_compare)
    rows: list[dict] = []
    for path in sorted((root / cfg_compare["out_dir"]).rglob("*.jsonl")):
        rows.extend({**row, "dataset": path.parent.name} for row in read_results(path))
    if any(cell["method"] == "divprune" or (
        cell["method"] == "none" and cell["k"] == 1.0 and cell["R"] == 1
    ) for cell in cells):
        grid = load_b_grid(root, n_items=n_items)
        for cell in cells:
            if cell["method"] == "divprune" or (
                cell["method"] == "none" and cell["k"] == 1.0 and cell["R"] == 1
            ):
                part = grid[(grid["k"] == cell["k"]) & (grid["R"] == cell["R"])].copy()
                if not part.empty:
                    part["method"], part["stage"] = cell["method"], cell["stage"]
                    rows.extend(part.to_dict("records"))
    table = pd.DataFrame(rows)
    if not table.empty:
        table = table.drop_duplicates(["dataset", "item_id", "method", "k", "R"], keep="last")
    coverage = []
    datasets = sorted(set(table["dataset"]) if not table.empty else set())
    for dataset in datasets:
        for cell in cells:
            found = 0 if table.empty else len(table[(table["dataset"] == dataset) & (table["method"] == cell["method"])
                                                    & (table["k"] == cell["k"]) & (table["R"] == cell["R"])])
            coverage.append({"dataset": dataset, **cell, "found": found, "missing": max(0, n_items - found)})
    table.attrs["coverage"] = pd.DataFrame(coverage)
    return table
