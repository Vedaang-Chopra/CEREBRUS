"""Per-dataset k×R accuracy, recovery, and equal-compute summaries."""
import numpy as np
import pandas as pd

from adaloop.core.eval.oracle import noise_oracle_gain, oracle_choices


def kr_accuracy(rows: pd.DataFrame) -> pd.DataFrame:
    """Per-dataset (and capability where present) mean accuracy for each k×R cell."""
    if "rerun_id" in rows:
        rows = rows[rows["rerun_id"].fillna(0) == 0]
    groups = [column for column in ("dataset", "capability", "method", "k", "R") if column in rows]
    table = rows.groupby(groups, as_index=False, dropna=False).agg(n=("correct", "count"), accuracy=("correct", "mean"))
    table["accuracy"] *= 100
    return table


def recovery_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Share of the k-loss recovered among items wrong at (k<1,R=1) and right at the same k with R>1."""
    if "rerun_id" in rows:
        rows = rows[rows["rerun_id"].fillna(0) == 0]
    output = []
    for (dataset, method, k), group in rows[rows["k"] < 1].groupby(["dataset", "method", "k"], sort=True):
        wide = group.pivot_table(index="item_id", columns="R", values="correct", aggfunc="last")
        if 1 not in wide:
            continue
        baseline_method = "none" if (rows["dataset"].eq(dataset) & rows["method"].eq("none") &
                                      rows["k"].eq(1) & rows["R"].eq(1)).any() else method
        full = rows[(rows["dataset"] == dataset) & (rows["method"] == baseline_method) &
                    (rows["k"] == 1) & (rows["R"] == 1)]
        base = full.set_index("item_id")["correct"]
        shared = wide.join(base.rename("full_r1"), how="inner").dropna()
        lost = shared[shared[1] < shared["full_r1"]]
        if lost.empty:
            continue
        recovered = lost.loc[:, [r for r in wide.columns if r > 1]].max(axis=1) > lost[1]
        output.append({"dataset": dataset, "method": method, "k": k, "n_loss": len(lost),
                       "n_recovered": int(recovered.sum()), "recovery_share": float(recovered.mean())})
    return pd.DataFrame(output)


def best_r_by_k(rows: pd.DataFrame) -> pd.DataFrame:
    """For each dataset, method, and k, return the R with greatest mean accuracy (ties choose the smallest R)."""
    if "rerun_id" in rows:
        rows = rows[rows["rerun_id"].fillna(0) == 0]
    means = rows.groupby(["dataset", "method", "k", "R"], as_index=False)["correct"].mean()
    indices = means.groupby(["dataset", "method", "k"])["correct"].idxmax()
    return means.loc[indices].sort_values(["dataset", "method", "k"]).reset_index(drop=True)


def equal_compute_table(rows: pd.DataFrame, caps: list[float]) -> pd.DataFrame:
    """Choose the highest-accuracy k×R cell under each per-dataset total-FLOPs cap and compare with full R=1."""
    if "flops_total" not in rows:
        raise ValueError("flops_total is required for equal-compute comparisons")
    if "rerun_id" in rows:
        rows = rows[rows["rerun_id"].fillna(0) == 0]
    output = []
    for dataset, group in rows.groupby("dataset", sort=True):
        baseline_rows = group[group['method'] == 'none'] if 'method' in group else group
        baseline = baseline_rows[(baseline_rows["k"] == 1) & (baseline_rows["R"] == 1)]["correct"].mean()
        cell_keys = (["method"] if "method" in group else []) + ["k", "R"]
        cells = group.groupby(cell_keys, as_index=False).agg(accuracy=("correct", "mean"), flops=("flops_total", "mean"))
        for cap in caps:
            feasible = cells[cells["flops"] <= cap]
            if feasible.empty:
                continue
            best = feasible.loc[feasible["accuracy"].idxmax()]
            output.append({"dataset": dataset, "flops_cap": cap, **{key: best[key] for key in cell_keys},
                           "accuracy": best["accuracy"], "full_r1_accuracy": baseline,
                           "difference": best["accuracy"] - baseline})
    return pd.DataFrame(output)


def oracle_headroom(values: np.ndarray, costs: np.ndarray, values_again: np.ndarray, costs_again: np.ndarray,
                    cap: float) -> dict[str, float]:
    """Return the per-item oracle gain, the noise-oracle gain, and their difference under a mean-cost cap."""
    feasible = costs.mean(axis=0) <= cap * (1 + 1e-12)
    chosen = oracle_choices(values, costs, cap)
    noise = noise_oracle_gain(values, costs, values_again, costs_again, cap)
    if chosen is None or noise is None or not feasible.any():
        return {"oracle_gain": float("nan"), "noise_oracle": float("nan"), "headroom": float("nan")}
    indices = np.arange(len(values))
    best_fixed = float(values[:, feasible].mean(axis=0).max())
    oracle_gain = float(values[indices, chosen].mean() - best_fixed)
    noise_mean = float(noise.mean())
    return {"oracle_gain": oracle_gain, "noise_oracle": noise_mean, "headroom": oracle_gain - noise_mean}


def allocation_headroom_table(rows: pd.DataFrame, caps: list[float]) -> pd.DataFrame:
    """Compute oracle allocation minus its run-to-run noise oracle for datasets with complete reruns."""
    output = []
    for dataset, group in rows.groupby("dataset", sort=True):
        main = group[group["rerun_id"].fillna(0) == 0]
        again = group[group["rerun_id"].fillna(0) != 0]
        if again.empty:
            continue
        cell_keys = [column for column in ("method", "k", "R") if column in main]
        main_values = main.pivot_table(index="item_id", columns=cell_keys, values="correct", aggfunc="last")
        main_costs = main.pivot_table(index="item_id", columns=cell_keys, values="flops_total", aggfunc="last")
        again_values = again.pivot_table(index="item_id", columns=cell_keys, values="correct", aggfunc="last")
        again_costs = again.pivot_table(index="item_id", columns=cell_keys, values="flops_total", aggfunc="last")
        common_items = main_values.index.intersection(again_values.index)
        common_cells = main_values.columns.intersection(again_values.columns)
        if not len(common_items) or not len(common_cells):
            continue
        v = main_values.loc[common_items, common_cells].to_numpy(float)
        c = main_costs.loc[common_items, common_cells].to_numpy(float)
        va = again_values.loc[common_items, common_cells].to_numpy(float)
        ca = again_costs.loc[common_items, common_cells].to_numpy(float)
        complete = np.isfinite(v).all(axis=1) & np.isfinite(c).all(axis=1) & np.isfinite(va).all(axis=1) & np.isfinite(ca).all(axis=1)
        if not complete.any():
            continue
        v, c, va, ca = v[complete], c[complete], va[complete], ca[complete]
        for cap in caps:
            output.append({"dataset": dataset, "flops_cap": cap, "n": len(v),
                           **oracle_headroom(v, c, va, ca, cap)})
    return pd.DataFrame(output)
