"""Compression summaries by method, visual-token budget, and capability."""
import numpy as np
import pandas as pd

from adaloop.core.eval.pareto import pareto_front
from adaloop.core.controller.stop_gate import at_matched_cost


def compression_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Summarize accuracy, actual kept tokens, FLOPs, latency, and four cost-specific Pareto flags."""
    if "rerun_id" in rows:
        rows = rows[rows["rerun_id"].fillna(0) == 0]
    grouping = [column for column in ("dataset", "method", "k", "R") if column in rows]
    aggregations = {"n": ("correct", "count"), "accuracy": ("correct", "mean")}
    for col in ("n_vis", "flops_vit", "flops_total", "latency_s"):
        if col in rows:
            aggregations[col] = (col, "mean")
    table = rows.groupby(grouping, dropna=False, as_index=False).agg(**aggregations)
    if "capability" in rows:
        caps = rows.groupby(grouping, dropna=False, as_index=False)["capability"].first()
        table = table.merge(caps, on=grouping, how="left")
    table["accuracy"] *= 100
    for col in ("flops_vit", "flops_total"):
        if col in table:
            table[col.replace("flops", "gflops")] = table[col] / 1e9
    for dataset, indexes in table.groupby("dataset").groups.items():
        for cost in ("n_vis", "flops_vit", "flops_total", "latency_s"):
            table.loc[indexes, f"pareto_{cost}"] = False
            if cost not in table or len(indexes) == 0:
                continue
            subset = table.loc[indexes]
            table.loc[indexes, f"pareto_{cost}"] = pareto_front(subset[cost].to_numpy(), subset["accuracy"].to_numpy())
    return table


def capability_sensitivity(rows: pd.DataFrame) -> pd.DataFrame:
    """Per-capability accuracy drop from k=1 at each method and budget."""
    if "capability" not in rows:
        raise ValueError("capability column is required")
    if "rerun_id" in rows:
        rows = rows[rows["rerun_id"].fillna(0) == 0]
    if "R" in rows:
        rows = rows[rows["R"] == 1]
    groups = ["capability", "dataset", "method", "k"]
    means = rows.groupby(groups, as_index=False)["correct"].mean()
    full = means[(means["k"] == 1) & (means["method"] == "none")]
    full = full[["capability", "dataset", "correct"]].rename(columns={"correct": "full_accuracy"})
    table = means.merge(full, on=["capability", "dataset"], how="left")
    table["drop_vs_full"] = table["full_accuracy"] - table["correct"]
    return table


def matched_cost_summary(table: pd.DataFrame, cost: str = "flops_total") -> pd.DataFrame:
    """Interpolate per-item method curves at each common mean cost and report the matched mean accuracy."""
    if cost not in table or "item_id" not in table:
        raise ValueError(f"table must contain {cost!r} and 'item_id'")
    if "rerun_id" in table:
        table = table[table["rerun_id"].fillna(0) == 0]
    output = []
    source = table[table["R"] == 1] if "R" in table else table
    for dataset, group in source.groupby("dataset", sort=True):
        targets = sorted(group.groupby(["method", "k"])[cost].mean().dropna().unique())
        for method, method_rows in group.groupby("method", sort=True):
            scores = method_rows.pivot_table(index="item_id", columns="k", values="correct", aggfunc="mean").sort_index(axis=1)
            costs = method_rows.pivot_table(index="item_id", columns="k", values=cost, aggfunc="mean").reindex_like(scores)
            for target in targets:
                score_values = at_matched_cost(scores.to_numpy().T, costs.to_numpy().T,
                                               np.ones(len(scores)), float(target))
                if score_values is None:
                    continue
                output.append({"dataset": dataset, "cost": cost, "target": float(target), "method": method,
                               "accuracy": float(np.mean(score_values)), "n": len(score_values)})
    return pd.DataFrame(output)


def interpretation_note() -> str:
    """State which compression operations reduce encoder compute."""
    return "Only lowres lowers vision-encoder FLOPs; post-ViT pruning lowers decoder FLOPs only."
