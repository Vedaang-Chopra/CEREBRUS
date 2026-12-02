"""CPU tables for variable-depth SFT results."""
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from adaloop.analysis.loop_depth import best_r_comparison, transition_table
from adaloop.analysis.stats import accuracy_table
from adaloop.core.eval.bootstrap import paired_bootstrap_ci


def depth_accuracy_table(rows: pd.DataFrame, n_boot: int, seed: int) -> pd.DataFrame:
    """Accuracy and paired differences from base and standard, with macro bootstrap intervals."""
    main = rows[rows["rerun_id"] == 0].copy()
    output = []
    for (variant, r), group in main.groupby(["model_variant", "R"], sort=True):
        summaries = accuracy_table(group, n_boot, seed)
        for _, summary in summaries.iterrows():
            dataset = summary["dataset"]
            record = {**summary.to_dict(), "model_variant": variant, "R": r}
            for reference in ("base", "standard"):
                baseline = main[(main["model_variant"] == reference) & (main["R"] == r)]
                paired = group[["dataset", "item_id", "correct"]].merge(
                    baseline[["dataset", "item_id", "correct"]], on=["dataset", "item_id"],
                    suffixes=("", "_ref"), validate="one_to_one").dropna()
                subset = paired if dataset == "macro" else paired[paired["dataset"] == dataset]
                if subset.empty:
                    diff = low = high = float("nan")
                elif dataset != "macro":
                    diff, low, high = paired_bootstrap_ci(subset["correct"], subset["correct_ref"], n_boot, seed)
                else:
                    diffs = [g["correct"].to_numpy(dtype=float) - g["correct_ref"].to_numpy(dtype=float)
                             for _, g in subset.groupby("dataset", sort=True)]
                    rng = np.random.default_rng(seed)
                    boot = np.stack([d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
                                     for d in diffs]).mean(axis=0)
                    diff = float(np.mean([d.mean() for d in diffs]))
                    low, high = map(float, np.percentile(boot, [2.5, 97.5]))
                if reference == "base":
                    record.update(n_paired=len(subset), diff_base=diff, diff_ci_low=low, diff_ci_high=high)
                else:
                    record.update(n_paired_standard=len(subset), diff_standard=diff,
                                  standard_ci_low=low, standard_ci_high=high)
            output.append(record)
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


def training_cost_table(run_dirs: Sequence[str | Path]) -> pd.DataFrame:
    """Summarize recorded training cost; wall hours include saved validation time."""
    records = []
    for run_dir in run_dirs:
        path = Path(run_dir)
        run = json.loads((path / "run.json").read_text())
        history = [json.loads(line) for line in (path / "history.jsonl").read_text().splitlines() if line.strip()]
        val_path = path / "val_history.jsonl"
        validations = ([json.loads(line) for line in val_path.read_text().splitlines() if line.strip()]
                       if val_path.exists() else [])
        records.append({"variant": run["variant"], "steps": len(history),
                        "samples": sum(row["samples"] for row in history),
                        "train_tokens": sum(row["train_tokens"] for row in history),
                        "train_flops": sum(row["train_flops"] for row in history),
                        "wall_hours": (sum(row["step_s"] for row in history) +
                                       sum(row["wall_s"] for row in validations)) / 3600})
    table = pd.DataFrame(records)
    standard = table.loc[table["variant"] == "standard", "train_flops"]
    if len(standard) != 1 or standard.iloc[0] <= 0:
        raise ValueError("run_dirs must contain exactly one nonempty standard run")
    table["flops_ratio_vs_standard"] = table["train_flops"] / standard.iloc[0]
    return table


def training_curves(history_path: str | Path) -> pd.DataFrame:
    """Read training rows into a long table with a depth for NLL metrics."""
    rows = [json.loads(line) for line in Path(history_path).read_text().splitlines() if line.strip()]
    records = []
    for row in rows:
        for key, value in row.items():
            if key == "step" or not isinstance(value, (int, float)) or isinstance(value, bool):
                continue
            name, sep, suffix = key.rpartition("_")
            records.append({"step": row["step"], "metric": name if sep and suffix.isdigit() else key,
                            "R": int(suffix) if sep and suffix.isdigit() else None, "value": value})
    return pd.DataFrame(records, columns=["step", "metric", "R", "value"])


def val_curves(val_history_path: str | Path) -> pd.DataFrame:
    """Read saved validation metrics in long form."""
    return training_curves(val_history_path)


def checkpoint_table(run_dir: str | Path) -> pd.DataFrame:
    """List validation scores and identify the saved best checkpoint."""
    path = Path(run_dir)
    history = [json.loads(line) for line in (path / "val_history.jsonl").read_text().splitlines() if line.strip()]
    best = json.loads((path / "best.json").read_text())
    return pd.DataFrame([{**row, "best": row["step"] == best["step"],
                          "checkpoint": str(path / "ckpt" / f"step_{row['step']:04d}")} for row in history])


def plot_depth_curves(df: pd.DataFrame, metric: str):
    """Plot one line per depth for a saved training or validation metric."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    for r, group in df[df["metric"] == metric].groupby("R", dropna=False, sort=True):
        ax.plot(group["step"], group["value"], label=f"R={int(r)}" if pd.notna(r) else metric)
    ax.set(xlabel="Step", ylabel=metric)
    ax.legend()
    return fig
