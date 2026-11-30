"""Item-level accuracy summaries and run-to-run noise estimates."""
import numpy as np
import pandas as pd

from adaloop.core.eval.bootstrap import holm_adjust, paired_bootstrap_ci, paired_bootstrap_p
from adaloop.core.eval.cluster_boot import cluster_bootstrap


def accuracy_table(rows: pd.DataFrame, n_boot: int, seed: int) -> pd.DataFrame:
    """Return per-dataset and macro accuracy with item-bootstrap 95% intervals."""
    required = {"dataset", "item_id", "correct"}
    missing = required - set(rows.columns)
    if missing:
        raise ValueError(f"accuracy rows lack columns: {sorted(missing)}")
    if "rerun_id" in rows:
        rows = rows[rows["rerun_id"].fillna(0) == 0]
    table = rows.dropna(subset=["correct"]).drop_duplicates(["dataset", "item_id"])
    result = []
    for dataset, group in table.groupby("dataset", sort=True):
        values = group["correct"].astype(float).to_numpy()
        low, high = cluster_bootstrap(lambda index: float(values[index].mean()),
                                      np.zeros(len(values)), np.arange(len(values)), n_boot, seed)
        result.append({"dataset": dataset, "n": len(values), "accuracy": float(values.mean()), "ci_low": low, "ci_high": high})
    if result:
        macro_rows = table.reset_index(drop=True)
        strata = macro_rows["dataset"].astype(str).to_numpy()
        clusters = (macro_rows["dataset"].astype(str) + "::" + macro_rows["item_id"].astype(str)).to_numpy()

        def macro_accuracy(index: np.ndarray) -> float:
            sampled = pd.DataFrame({"dataset": strata[index], "correct": macro_rows["correct"].to_numpy()[index]})
            return float(sampled.groupby("dataset")["correct"].mean().mean())

        low, high = cluster_bootstrap(macro_accuracy, strata, clusters, n_boot, seed + 1)
        result.append({"dataset": "macro", "n": len(macro_rows), "accuracy": float(macro_rows.groupby("dataset")["correct"].mean().mean()), "ci_low": low, "ci_high": high})
    return pd.DataFrame(result)


def paper_headline_table(rows: pd.DataFrame, reference: dict, n_boot: int, seed: int,
                   qafe_rows: pd.DataFrame | None = None,
                   controller_policies: pd.DataFrame | None = None,
                   controller_tasks: pd.DataFrame | None = None) -> pd.DataFrame:
    """Build T1 rows for baseline, best fixed, lowres, and available QAFE/controller winners."""
    if "rerun_id" in rows:
        rows = rows[rows["rerun_id"].fillna(0) == 0]
    if "split" in rows:
        rows = rows[rows["split"] == "dev"]
    output = []

    def add_cell(label: str, group: pd.DataFrame, dataset: object) -> None:
        if group.empty:
            return
        summary = accuracy_table(group, n_boot, seed).iloc[0]
        record = {"dataset": dataset, "result": label, "n": int(summary["n"]),
                  "accuracy": 100 * float(summary["accuracy"]), "ci_low": 100 * float(summary["ci_low"]),
                  "ci_high": 100 * float(summary["ci_high"])}
        for column, target in (("flops_vit", "vision_gflops"), ("flops_total", "total_gflops")):
            if column in group:
                record[target] = float(group[column].mean()) / 1e9
        if "latency_s" in group:
            record["latency_s"] = float(group["latency_s"].mean())
        output.append(record)

    for dataset, group in rows.groupby("dataset", sort=True):
        baseline = group[(group["method"] == reference["method"]) & (group["k"] == reference["k"])
                         & (group["R"] == reference["R"])]
        add_cell("baseline_k1_R3", baseline, dataset)
        cells = group.groupby(["method", "k", "R"], as_index=False)["correct"].mean()
        for label, candidates in (("best_fixed", cells), ("lowres_best", cells[cells["method"] == "lowres"])):
            if candidates.empty:
                continue
            best = candidates.loc[candidates["correct"].idxmax()]
            chosen = group[(group["method"] == best["method"]) & (group["k"] == best["k"])
                           & (group["R"] == best["R"])]
            add_cell(label, chosen, dataset)

    if qafe_rows is not None and not qafe_rows.empty:
        matched = qafe_rows[qafe_rows["matched"].fillna(False)] if "matched" in qafe_rows else qafe_rows
        for dataset, group in matched.groupby("dataset", sort=True):
            qafe_keys = [column for column in ("condition", "budget", "share", "crop_scale", "R") if column in group]
            means = group.groupby(qafe_keys, dropna=False)["correct"].mean()
            if not means.empty:
                best_key = means.idxmax()
                best_values = best_key if isinstance(best_key, tuple) else (best_key,)
                selected = group
                for key, value in zip(qafe_keys, best_values):
                    selected = selected[selected[key] == value]
                add_cell("qafe_best", selected.assign(method=selected["condition"], k=1.0, R=3), dataset)

    if controller_policies is not None and not controller_policies.empty:
        winner = controller_policies.loc[controller_policies["accuracy"].idxmax()]
        n = winner.get("n", pd.NA)
        if controller_tasks is not None and not controller_tasks.empty and "policy" in winner:
            task_rows = controller_tasks[controller_tasks["policy"] == winner["policy"]]
            if "k" in winner and "k" in task_rows:
                task_rows = task_rows[task_rows["k"] == winner["k"]]
            if not task_rows.empty:
                n = int(task_rows["n"].sum())
        output.append({"dataset": "controller_pooled", "result": "controller_best",
                       "accuracy": float(winner["accuracy"]),
                       "ci_low": float(winner.get("accuracy_low", np.nan)),
                       "ci_high": float(winner.get("accuracy_high", np.nan)),
                       "n": n, "total_gflops": float(winner.get("mean_gflops", np.nan))})
    return pd.DataFrame(output)


def paired_reference_table(rows: pd.DataFrame, reference: dict[str, object], n_boot: int, seed: int) -> pd.DataFrame:
    """Compare each method/k/R cell with a reference using paired item bootstrap and Holm p-values."""
    keys = ["dataset", "method", "k", "R"]
    required = {"dataset", "item_id", "correct", *keys}
    missing = required - set(rows.columns)
    if missing:
        raise ValueError(f"paired rows lack columns: {sorted(missing)}")
    if "rerun_id" in rows:
        rows = rows[rows["rerun_id"].fillna(0) == 0]
    references = rows
    for key in keys[1:]:
        references = references[references[key] == reference[key]]
    output = []
    comparisons = []
    for cell, group in rows.groupby(keys, dropna=False, sort=True):
        if all(cell[i + 1] == reference[key] for i, key in enumerate(keys[1:])):
            continue
        paired = group[["dataset", "item_id", "correct"]].merge(
            references[["dataset", "item_id", "correct"]], on=["dataset", "item_id"], suffixes=("", "_ref")
        ).dropna(subset=["correct", "correct_ref"])
        if paired.empty:
            continue
        a, b = paired["correct"].astype(float), paired["correct_ref"].astype(float)
        diff, low, high = paired_bootstrap_ci(a, b, n_boot, seed)
        p_value = paired_bootstrap_p(a, b, n_boot, seed)
        output.append({**dict(zip(keys, cell)), "n": len(paired), "diff": diff, "ci_low": low, "ci_high": high, "p": p_value})
        comparisons.append(p_value)
    adjusted = holm_adjust(comparisons)
    for row, adjusted_p in zip(output, adjusted):
        row["p_holm"] = adjusted_p
    return pd.DataFrame(output)


def rerun_noise(rows: pd.DataFrame) -> pd.DataFrame:
    """Compare rerun 0 and 1 predictions on the same item and analysis cell."""
    required = {"dataset", "item_id", "rerun_id", "method", "k", "R", "pred", "correct"}
    missing = required - set(rows.columns)
    if missing:
        raise ValueError(f"rerun rows lack columns: {sorted(missing)}")
    result = []
    grouping = ["dataset", "method", "k", "R"]
    paired = rows[rows["rerun_id"].isin([0, 1])].pivot(
        index=[*grouping, "item_id"], columns="rerun_id", values=["pred", "correct"])
    if 0 not in paired.columns.get_level_values(1) or 1 not in paired.columns.get_level_values(1):
        return pd.DataFrame(columns=[*grouping, "n", "flip_rate", "correct_flip", "abs_delta_accuracy"])
    paired = paired.dropna(subset=[("pred", 0), ("pred", 1), ("correct", 0), ("correct", 1)])
    for cell, group in paired.groupby(level=grouping, sort=True, dropna=False):
        pred_flip = group[("pred", 0)].ne(group[("pred", 1)])
        correct_flip = group[("correct", 0)].ne(group[("correct", 1)])
        result.append({**dict(zip(grouping, cell if isinstance(cell, tuple) else (cell,))), "n": len(group),
                       "flip_rate": float(pred_flip.mean()), "correct_flip": float(correct_flip.mean()),
                       "abs_delta_accuracy": float(abs(group[("correct", 0)].mean() - group[("correct", 1)].mean()))})
    return pd.DataFrame(result)
