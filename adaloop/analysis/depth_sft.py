"""CPU tables for variable-depth SFT results."""
from collections.abc import Sequence

import numpy as np
import pandas as pd

from adaloop.analysis.loop_depth import best_r_comparison, transition_table
from adaloop.analysis.stats import accuracy_table
from adaloop.core.eval.bootstrap import paired_bootstrap_ci


def depth_accuracy_table(rows: pd.DataFrame, n_boot: int, seed: int) -> pd.DataFrame:
    """Accuracy and paired differences from base, including stratified macro bootstrap intervals."""
    main = rows[rows["rerun_id"] == 0].copy()
    output = []
    for (variant, r), group in main.groupby(["model_variant", "R"], sort=True):
        summaries = accuracy_table(group, n_boot, seed)
        base = main[(main["model_variant"] == "base") & (main["R"] == r)]
        paired = group[["dataset", "item_id", "correct"]].merge(
            base[["dataset", "item_id", "correct"]], on=["dataset", "item_id"], suffixes=("", "_base"), validate="one_to_one").dropna()
        for _, summary in summaries.iterrows():
            dataset = summary["dataset"]
            subset = paired if dataset == "macro" else paired[paired["dataset"] == dataset]
            if subset.empty:
                diff = low = high = float("nan")
            elif dataset != "macro":
                diff, low, high = paired_bootstrap_ci(subset["correct"], subset["correct_base"], n_boot, seed)
            else:
                diffs = [g["correct"].to_numpy(dtype=float) - g["correct_base"].to_numpy(dtype=float)
                         for _, g in subset.groupby("dataset", sort=True)]
                rng = np.random.default_rng(seed)
                boot = np.stack([d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1) for d in diffs]).mean(axis=0)
                diff = float(np.mean([d.mean() for d in diffs]))
                low, high = map(float, np.percentile(boot, [2.5, 97.5]))
            output.append({**summary.to_dict(), "model_variant": variant, "R": r, "n_paired": len(subset),
                           "diff_base": diff, "diff_ci_low": low, "diff_ci_high": high})
    return pd.DataFrame(output)


def depth_transition_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Adjacent-depth transition counts and rates by variant, task, and macro."""
    output = []
    for variant, group in rows.groupby("model_variant", sort=True):
        table = transition_table(group.assign(method="none"))
        if table.empty:
            continue
        table["model_variant"] = variant
        for name in ("wrong_right", "right_wrong"):
            table[f"{name}_rate"] = table[name] / table["n"]
        output.append(table)
        for (a, b), cell in table.groupby(["R_from", "R_to"]):
            record = {"dataset": "macro", "model_variant": variant, "method": "none", "k": 1.0,
                      "R_from": a, "R_to": b, "n": int(cell["n"].sum())}
            for name in ("right_right", "wrong_right", "right_wrong", "wrong_wrong"):
                record[name] = int(cell[name].sum())
            for name in ("wrong_right_rate", "right_wrong_rate"):
                record[name] = float(cell[name].mean())
            output.append(pd.DataFrame([record]))
    return pd.concat(output, ignore_index=True) if output else pd.DataFrame()


def depth_oracle_table(rows: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Reuse the loop-depth oracle and noise comparison; macro averages task-level results."""
    tables = []
    for variant, group in rows.groupby("model_variant", sort=True):
        table = best_r_comparison(group.assign(method="none"), seed)
        if table.empty:
            continue
        table["model_variant"] = variant
        table["oracle_gain"] = table["question_oracle_accuracy"] - table["fixed_accuracy"]
        tables.append(table)
        columns = ["fixed_accuracy", "question_oracle_accuracy", "oracle_gain", "noise_oracle_gain", "noise_corrected_oracle_gain"]
        macro = {"dataset": "macro", "model_variant": variant, "method": "none", "k": 1.0,
                 "selected_R": None, **{name: table[name].mean() for name in columns}}
        tables.append(pd.DataFrame([macro]))
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()


def depth_flops_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Accuracy and mean total FLOPs at each depth, including macro task averages."""
    main = rows[rows["rerun_id"] == 0]
    task = main.groupby(["model_variant", "dataset", "R"], as_index=False).agg(
        accuracy=("correct", "mean"), flops_total=("flops_total", "mean"), n=("correct", "count"))
    macro = task.groupby(["model_variant", "R"], as_index=False).agg(
        accuracy=("accuracy", "mean"), flops_total=("flops_total", "mean"), n=("n", "sum"))
    macro["dataset"] = "macro"
    table = pd.concat([task, macro], ignore_index=True)
    table["cost_note"] = "LoRA FLOPs are negligible and omitted"
    return table


def depth_training_table(histories: dict[str, Sequence[dict]]) -> pd.DataFrame:
    """Combine saved training history rows, labeled by model variant."""
    return pd.DataFrame([{**row, "model_variant": variant} for variant, history in histories.items() for row in history])
