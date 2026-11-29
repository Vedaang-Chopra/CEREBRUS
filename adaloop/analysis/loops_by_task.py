"""Summarize how loop depth changes full-image accuracy by dataset."""
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from adaloop.core.eval.bootstrap import paired_bootstrap_ci


def _task_ids(grid: pd.DataFrame, dataset: str, n_items: int) -> list[str]:
    """Return the requested item ids for one dataset, preserving saved-row order."""
    ids = grid.loc[grid["dataset"] == dataset, "item_id"].drop_duplicates().tolist()
    return [str(item_id) for item_id in ids[:n_items]]


def _datasets(grid: pd.DataFrame) -> list[str]:
    """Return every dataset named by saved rows or coverage metadata."""
    coverage = grid.attrs.get("coverage")
    covered = coverage["dataset"].tolist() if isinstance(coverage, pd.DataFrame) else []
    return sorted(set(covered) | set(grid.get("dataset", pd.Series(dtype=str))))


def task_accuracy_by_r(grid: pd.DataFrame, settings: dict[str, Any]) -> pd.DataFrame:
    """Accuracy and paired R=1 bootstrap intervals for each dataset and loop count."""
    required = {"n_items", "k", "R_values", "n_boot", "seed"}
    missing = sorted(required - set(settings))
    if missing:
        raise ValueError(f"loops-by-task settings missing {missing}")

    rows = grid[grid["k"] == settings["k"]].copy()
    output = []
    for dataset in _datasets(grid):
        item_ids = _task_ids(rows, dataset, settings["n_items"])
        task = rows[(rows["dataset"] == dataset) & rows["item_id"].astype(str).isin(item_ids)]
        r1 = task[task["R"] == settings["R_values"][0]].set_index("item_id")["correct"]
        for R in settings["R_values"]:
            at_r = task[task["R"] == R].set_index("item_id")["correct"]
            observed_ids = set(at_r.index.astype(str))
            scores = at_r.reindex(item_ids)
            paired = pd.DataFrame({"r1": r1, "current": scores}).dropna()
            accuracy = scores.mean() * 100 if scores.notna().any() else np.nan
            if paired.empty:
                delta, ci_low, ci_high = np.nan, np.nan, np.nan
            else:
                delta, ci_low, ci_high = paired_bootstrap_ci(
                    100.0 * paired["current"], 100.0 * paired["r1"], settings["n_boot"], settings["seed"]
                )
            row = {
                "dataset": dataset,
                "R": R,
                "n_items": len(item_ids),
                "n_observed": len(observed_ids),
                "n_graded": int(scores.notna().sum()),
                "n_not_graded": int(sum(item_id in observed_ids and pd.isna(scores.loc[item_id]) for item_id in item_ids)),
                "n_missing": len(item_ids) - len(observed_ids),
                "accuracy": accuracy,
                "n_paired": len(paired),
                "delta_vs_r1": delta,
                "ci_low": ci_low,
                "ci_high": ci_high,
            }
            if dataset == "chartqa" and "correct_clean" in task:
                clean = task[task["R"] == R].set_index("item_id")["correct_clean"].reindex(item_ids)
                row["correct_clean_accuracy"] = clean.mean() * 100 if clean.notna().any() else np.nan
            else:
                row["correct_clean_accuracy"] = np.nan
            output.append(row)
    return pd.DataFrame(output)


def loop_transition_table(grid: pd.DataFrame, settings: dict[str, Any]) -> pd.DataFrame:
    """Count items rescued or broken after R=1 without treating ungraded rows as wrong."""
    rows = grid[grid["k"] == settings["k"]].copy()
    output = []
    first_R, later_R = settings["R_values"][0], settings["R_values"][1:]
    for dataset in _datasets(grid):
        item_ids = _task_ids(rows, dataset, settings["n_items"])
        task = rows[(rows["dataset"] == dataset) & rows["item_id"].astype(str).isin(item_ids)]
        scores = task.pivot_table(index="item_id", columns="R", values="correct", aggfunc="last").reindex(item_ids)
        scores = scores.reindex(columns=settings["R_values"])
        present = task.assign(observed=True).pivot_table(
            index="item_id", columns="R", values="observed", aggfunc="last"
        ).reindex(item_ids, columns=settings["R_values"])
        r1 = scores[first_R]
        later = scores[later_R]
        output.append({
            "dataset": dataset,
            "n_items": len(item_ids),
            "n_complete_graded": int(scores.notna().all(axis=1).sum()),
            "n_not_graded": int(((present.notna()) & scores.isna()).any(axis=1).sum()),
            "n_missing": int(present.isna().any(axis=1).sum()),
            "loop_fixable": int(((r1 == 0) & (later == 1).any(axis=1)).sum()),
            "loop_broken": int(((r1 == 1) & (later == 0).any(axis=1)).sum()),
        })
    return pd.DataFrame(output)


def loop_examples(grid: pd.DataFrame, settings: dict[str, Any], n_per_dataset: int = 2) -> pd.DataFrame:
    """Predictions and grades at each R for changed saved full-image items per dataset."""
    if n_per_dataset < 1:
        raise ValueError("n_per_dataset must be at least 1")
    rows = grid[grid["k"] == settings["k"]].copy()
    columns = ["dataset", "item_id"]
    if "question" in rows:
        columns.append("question")
    columns += [field for R in settings["R_values"] for field in (f"pred_R{R}", f"correct_R{R}")]
    output = []
    for dataset in _datasets(grid):
        item_ids = _task_ids(rows, dataset, settings["n_items"])
        task = rows[(rows["dataset"] == dataset) & rows["item_id"].astype(str).isin(item_ids)]
        examples = []
        for item_id in item_ids:
            item = task[task["item_id"].astype(str) == item_id]
            if item.empty:
                continue
            by_R = item.drop_duplicates("R", keep="last").set_index("R")
            preds = by_R.reindex(settings["R_values"])["pred"] if "pred" in by_R else pd.Series(dtype=object)
            scores = by_R.reindex(settings["R_values"])["correct"] if "correct" in by_R else pd.Series(dtype=float)
            changed = preds.dropna().nunique() > 1 or scores.dropna().nunique() > 1
            examples.append((not changed, item_id, by_R))
        for _, item_id, by_R in sorted(examples)[:n_per_dataset]:
            row: dict[str, Any] = {"dataset": dataset, "item_id": item_id}
            if "question" in rows:
                row["question"] = by_R["question"].dropna().iloc[0] if by_R["question"].notna().any() else None
            for R in settings["R_values"]:
                row[f"pred_R{R}"] = by_R.at[R, "pred"] if R in by_R.index and "pred" in by_R else None
                row[f"correct_R{R}"] = by_R.at[R, "correct"] if R in by_R.index and "correct" in by_R else None
            output.append(row)
    return pd.DataFrame(output, columns=columns)


def plot_loops_by_task(summary: pd.DataFrame) -> Figure:
    """F15 figure: full-image accuracy against loop depth, one line per dataset."""
    required = {"dataset", "R", "accuracy"}
    missing = sorted(required - set(summary))
    if missing:
        raise ValueError(f"F15 summary missing columns {missing}")
    fig, ax = plt.subplots(figsize=(7.2, 4.4), layout="constrained")
    for dataset, task in summary.groupby("dataset", sort=True):
        task = task.dropna(subset=["accuracy"]).sort_values("R")
        if not task.empty:
            ax.plot(task["R"], task["accuracy"], marker="o", linewidth=1, markersize=3, label=dataset)
    ax.set_xlabel("loop passes R")
    ax.set_ylabel("accuracy (%)")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.legend(loc="center left", bbox_to_anchor=(1.01, 0.5), ncol=2, fontsize=6, title="task")
    return fig
