"""Which items to inspect: dev / ctrl_train items picked by their correctness at R = 1..5 in the saved grid."""
import json
import random
from pathlib import Path

import pandas as pd

KEY = ["benchmark", "split", "item_id"]


def check_splits(records: list[dict]) -> None:
    """Refuse items of the sealed test split."""
    bad = sorted({r["split"] for r in records} - {"dev", "ctrl_train"})
    if bad:
        raise ValueError(f"loop inspection takes dev / ctrl_train items only, got split(s) {bad}")


def grid_cells_by_item(grid: pd.DataFrame, k: float, splits: list[str]) -> dict:
    """{(benchmark, split, item_id): (preds, correct)} at keep fraction k, each {R as str: value}; first run only."""
    check_splits([{"split": s} for s in splits])
    rows = grid[(grid["k"] == k) & grid["split"].isin(splits) & (grid["rerun_id"] == 0)]
    cells: dict = {}
    for row in rows[KEY + ["R", "pred", "correct"]].itertuples(index=False):
        preds, correct = cells.setdefault((row.benchmark, row.split, str(row.item_id)), ({}, {}))
        preds[str(int(row.R))] = row.pred if isinstance(row.pred, str) else None
        correct[str(int(row.R))] = float(row.correct)
    return cells


def pattern_of(correct: dict, correct_min: float) -> str:
    """'01111' style string over R = 1..5 from {R as str: score}; '' when a cell is missing."""
    if any(str(R) not in correct for R in range(1, 6)):
        return ""
    return "".join("1" if correct[str(R)] >= correct_min else "0" for R in range(1, 6))


def _record(key: tuple, cells: dict, correct_min: float) -> dict:
    preds, correct = cells.get(key, ({}, {}))
    return {**dict(zip(KEY, key)), "pattern": pattern_of(correct, correct_min), "grid_pred": preds}


def select_inspect(grid: pd.DataFrame, settings: dict) -> list[dict]:
    """One item per pattern group of `settings["patterns"]` (seeded choice), as records with the grid's preds."""
    cells = grid_cells_by_item(grid, settings["k"], settings["splits"])
    by_pattern: dict[str, list] = {}
    for key in sorted(cells):
        by_pattern.setdefault(pattern_of(cells[key][1], settings["correct_min"]), []).append(key)
    picked = []
    for group in settings["patterns"]:
        pattern = next((p for p in group if by_pattern.get(p)), None)
        if pattern is None:
            raise ValueError(f"no grid item with a pattern of {group}")
        key = random.Random(settings["seed"]).choice(by_pattern[pattern])
        picked.append(_record(key, cells, settings["correct_min"]))
    return picked


def select_summary(grid: pd.DataFrame | None, manifests: dict[str, str | Path], settings: dict) -> list[dict]:
    """The first `summary_per_benchmark` ids of the summary split in each benchmark's manifest (preds if a grid)."""
    split = settings["summary_split"]
    cells = {} if grid is None else grid_cells_by_item(grid, settings["k"], [split])
    records = []
    for benchmark, path in manifests.items():
        ids = json.loads(Path(path).read_text())["splits"][split][: settings["summary_per_benchmark"]]
        records += [_record((benchmark, split, str(i)), cells, settings["correct_min"]) for i in ids]
    check_splits(records)
    return records


def pick_task(grid: pd.DataFrame, settings: dict) -> dict:
    """One record of a one-benchmark table, with its label: "needs_loop" (wrong at R = 1, right later; right from
    then on preferred), else "always_right", else "other". Seeded choice."""
    cells = grid_cells_by_item(grid, settings["k"], [settings["summary_split"]])
    patterns = {key: pattern_of(correct, settings["correct_min"]) for key, (_, correct) in cells.items()}
    full = sorted(key for key, p in patterns.items() if p)
    later = [key for key in full if patterns[key][0] == "0" and "1" in patterns[key]]
    stays = [key for key in later if "10" not in patterns[key]]
    right = [key for key in full if patterns[key] == "11111"]
    for label, keys in (("needs_loop", stays), ("needs_loop", later), ("always_right", right), ("other", full)):
        if keys:
            key = random.Random(settings["seed"]).choice(keys)
            return {**_record(key, cells, settings["correct_min"]), "label": label}
    raise ValueError("no item with all of R = 1..5 in the table")


def pick_extreme(grid: pd.DataFrame, settings: dict, label: str) -> dict | None:
    """One record of a one-benchmark table that is "never_right" (00000) or "always_right" (11111), seeded choice;
    None when the table has no such item."""
    wanted = {"never_right": "00000", "always_right": "11111"}[label]
    cells = grid_cells_by_item(grid, settings["k"], [settings["summary_split"]])
    keys = sorted(key for key, (_, correct) in cells.items() if pattern_of(correct, settings["correct_min"]) == wanted)
    if not keys:
        return None
    key = random.Random(settings["seed"]).choice(keys)
    return {**_record(key, cells, settings["correct_min"]), "label": label}
