"""Load the saved set-B grid rows into one coverage-checked table."""
from pathlib import Path
from typing import Any

import pandas as pd

from adaloop.data.splits import load_manifest
from adaloop.orchestration.analysis import load_grid
from adaloop.orchestration.evaluate import read_results
from adaloop.orchestration.results import result_path
from utils.io import load_config

KEY = ["dataset", "item_id", "k", "R"]
REQUIRED_COLUMNS = [
    "dataset", "item_id", "k", "R", "correct", "correct_clean", "grader", "flops_total", "batch_size",
    "gpu_type", "config_hash",
]


def _manifest_paths(settings: dict[str, Any], root: Path) -> list[Path]:
    """The main manifests first, then the extra manifests in name order."""
    folder = root / settings["manifest_dir"]
    main = [folder / name for name in settings["main_manifests"]]
    return [*main, *sorted(folder.glob(settings["extra_manifest_glob"]))]


def _dataset_name(path: Path) -> str:
    """The dataset name represented by one split manifest path."""
    return path.stem.removeprefix("mvp_").removeprefix("extra_")


def _dataset_rows(rows: pd.DataFrame, dataset: str, item_ids: list[str]) -> pd.DataFrame:
    """Keep the requested main-run base rows of one dataset."""
    if rows.empty or "item_id" not in rows or "k" not in rows or "R" not in rows:
        return pd.DataFrame(columns=REQUIRED_COLUMNS)
    table = rows.copy()
    if "benchmark" in table:
        table = table[table["benchmark"] == dataset]
    elif "dataset" in table:
        table = table[table["dataset"] == dataset]
    else:
        return pd.DataFrame(columns=REQUIRED_COLUMNS)
    if "split" in table:
        table = table[table["split"] == "dev"]
    if "rerun_id" in table:
        table = table[table["rerun_id"] == 0]
    if "model_variant" in table:
        table = table[table["model_variant"] == "base"]
    table = table[table["item_id"].astype(str).isin(item_ids)].copy()
    table["dataset"] = dataset
    table["item_id"] = table["item_id"].astype(str)
    for column in REQUIRED_COLUMNS:
        if column not in table:
            table[column] = pd.NA
    table["correct"] = pd.to_numeric(table["correct"], errors="coerce")
    table["correct_clean"] = pd.to_numeric(table["correct_clean"], errors="coerce")
    return table


def _jsonl_rows(folder: Path) -> pd.DataFrame:
    """Read all JSONL result rows in one saved-grid folder."""
    rows = [row for path in sorted(folder.rglob("*.jsonl")) for row in read_results(path)]
    return pd.DataFrame(rows)


def _missing_cells(rows: pd.DataFrame, item_ids: list[str], cells: list[tuple[Any, Any]]) -> list[dict[str, Any]]:
    """Name each requested item-cell that this table lacks."""
    have = set(map(tuple, rows[KEY].to_numpy())) if not rows.empty else set()
    return [{"item_id": item_id, "k": k, "R": R}
            for item_id in item_ids for k, R in cells if (rows.iloc[0]["dataset"] if not rows.empty else "", item_id, k, R) not in have]


def _complete(rows: pd.DataFrame, item_ids: list[str], cells: list[tuple[Any, Any]]) -> bool:
    """Whether every requested item has every discovered cell exactly once."""
    return bool(cells) and not rows.duplicated(KEY).any() and not _missing_cells(rows, item_ids, cells)


def _source_rows(folder: Path, dataset: str, item_ids: list[str]) -> tuple[pd.DataFrame, str, list[tuple[Any, Any]]]:
    """Use a complete parquet table, or fall back to the folder's JSONL rows."""
    parquet_path = folder / "grid.parquet"
    parquet = (_dataset_rows(load_grid(parquet_path), dataset, item_ids)
               if parquet_path.is_file() else pd.DataFrame(columns=REQUIRED_COLUMNS))
    jsonl = (_dataset_rows(_jsonl_rows(folder), dataset, item_ids)
             if list(folder.rglob("*.jsonl")) else pd.DataFrame(columns=REQUIRED_COLUMNS))
    cells = sorted(set(map(tuple, parquet[["k", "R"]].to_numpy())) | set(map(tuple, jsonl[["k", "R"]].to_numpy())))
    if _complete(parquet, item_ids, cells):
        return parquet, "grid.parquet", cells
    if not jsonl.empty:
        return jsonl, "jsonl", cells
    return parquet, "grid.parquet" if parquet_path.is_file() else "missing", cells


def _regraded_chartqa(root: Path, dataset: str, item_ids: list[str]) -> tuple[pd.DataFrame, str | None]:
    """Read ChartQA's regraded file from any configured result candidate."""
    settings = load_config(root / "configs" / "results.yaml")
    for candidate in settings["grid_extra"]:
        path = root / "execution_results" / candidate / dataset / "grid_regraded.parquet"
        if path.is_file():
            return _dataset_rows(pd.read_parquet(path), dataset, item_ids), str(path)
    return pd.DataFrame(columns=REQUIRED_COLUMNS), None


def _coverage(dataset: str, item_ids: list[str], rows: pd.DataFrame, source: str, cells: list[tuple[Any, Any]],
              regraded_path: str | None = None) -> dict[str, Any]:
    """One coverage record that names missing data instead of hiding it."""
    missing_items = [item_id for item_id in item_ids if item_id not in set(rows.get("item_id", []))]
    return {
        "dataset": dataset,
        "source": source,
        "items_requested": len(item_ids),
        "items_found": len(item_ids) - len(missing_items),
        "cells": cells,
        "rows": len(rows),
        "missing_dataset": source == "missing",
        "missing_items": missing_items,
        "missing_cells": _missing_cells(rows, item_ids, cells),
        "regraded_path": regraded_path,
        "missing_regraded": dataset == "chartqa" and regraded_path is None,
    }


def load_b_grid(root: str | Path = ".", n_items: int | None = None) -> pd.DataFrame:
    """Load set-B saved-grid rows and attach a per-dataset coverage table in `DataFrame.attrs`."""
    base = Path(root)
    settings = load_config(base / "configs" / "sets.yaml")
    n = settings["n_b"] if n_items is None else n_items
    if n < 0:
        raise ValueError(f"n_items must be >= 0, got {n}")

    tables, coverage = [], []
    for manifest_path in _manifest_paths(settings, base):
        dataset = _dataset_name(manifest_path)
        manifest = load_manifest(manifest_path)
        item_ids = [str(item_id) for item_id in manifest["splits"]["dev"][:n]]
        try:
            folder = result_path(settings["main_result"] if dataset in {"gqa", "textvqa"} else settings["extra_result"],
                                 base, None if dataset in {"gqa", "textvqa"} else dataset)
        except ValueError:
            rows, source, cells = pd.DataFrame(columns=REQUIRED_COLUMNS), "missing", []
        else:
            rows, source, cells = _source_rows(folder, dataset, item_ids)
        regraded_path = None
        if dataset == "chartqa":
            regraded, regraded_path = _regraded_chartqa(base, dataset, item_ids)
            if regraded_path is not None:
                clean = regraded[KEY + ["correct_clean"]].drop_duplicates(KEY, keep="last")
                rows = rows.drop(columns=["correct_clean"], errors="ignore").merge(clean, on=KEY, how="left")
        tables.append(rows)
        coverage.append(_coverage(dataset, item_ids, rows, source, cells, regraded_path))

    table = pd.concat(tables, ignore_index=True) if tables else pd.DataFrame(columns=REQUIRED_COLUMNS)
    for column in REQUIRED_COLUMNS:
        if column not in table:
            table[column] = pd.NA
    table = table.drop_duplicates(KEY, keep="last").sort_values(KEY).reset_index(drop=True)
    table.attrs["coverage"] = pd.DataFrame(coverage)
    return table[REQUIRED_COLUMNS + [column for column in table.columns if column not in REQUIRED_COLUMNS]]
