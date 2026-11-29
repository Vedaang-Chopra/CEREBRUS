"""Dataset inventory table built from frozen manifests and saved set-B rows."""
from pathlib import Path
from typing import Any

import pandas as pd

from adaloop.analysis.b_grid import load_b_grid
from adaloop.data.splits import load_manifest
from utils.io import load_config


def dataset_table(root: str | Path = ".", n_items: int | None = None) -> pd.DataFrame:
    """Return one dataset-inventory row per set-B manifest with saved-result coverage."""
    base = Path(root)
    settings = load_config(base / "configs" / "sets.yaml")
    folder = base / settings["manifest_dir"]
    paths = [*(folder / name for name in settings["main_manifests"]), *sorted(folder.glob(settings["extra_manifest_glob"]))]
    grid = load_b_grid(base, n_items)
    coverage = grid.attrs["coverage"].set_index("dataset")
    records = []
    for path in paths:
        name = path.stem.removeprefix("mvp_").removeprefix("extra_")
        manifest = load_manifest(path)
        rows = grid[grid["dataset"] == name]
        graders = sorted(str(value) for value in rows["grader"].dropna().unique())
        judge_rows = rows[rows["grader"] == "judge"]
        needs_judge = "yes" if len(judge_rows) == len(rows) and len(rows) else "part" if len(judge_rows) else "no"
        cells = rows[["k", "R"]].drop_duplicates() if not rows.empty else pd.DataFrame(columns=["k", "R"])
        cell_text = f"{cells['k'].nunique()} x {cells['R'].nunique()} ({len(cells)})"
        found = coverage.loc[name]
        records.append({
            "dataset": name,
            "source_repo": manifest.get("dataset", "unknown"),
            **{f"items_{split}": len(ids) for split, ids in manifest["splits"].items()},
            "grader": ", ".join(graders) or "not saved",
            "needs_judge": needs_judge,
            "saved_rows": int(found["rows"]),
            "k_x_R_cells": cell_text,
            "gpu": ", ".join(sorted(str(value) for value in rows["gpu_type"].dropna().unique())) or "not saved",
            "batch_size": ", ".join(map(str, sorted(rows["batch_size"].dropna().unique()))) or "not saved",
            "coverage": "missing" if found["missing_dataset"] else "complete" if not found["missing_cells"] else "partial",
        })
    return pd.DataFrame(records).fillna(0)
