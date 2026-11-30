"""Retention comparisons against the preregistered k=1, R=3 baseline."""
import pandas as pd

from adaloop.core.eval.bootstrap import paired_bootstrap_ci


def retention_table(rows: pd.DataFrame, settings: dict, n_boot: int, seed: int) -> pd.DataFrame:
    """Compare each method/k/R cell with k=1,R=3 and label retention only when margin rules are configured."""
    required = {"dataset", "item_id", "method", "k", "R", "correct", "flops_vit", "flops_total"}
    missing = required - set(rows.columns)
    if missing:
        raise ValueError(f"retention rows lack columns: {sorted(missing)}")
    if "rerun_id" in rows:
        rows = rows[rows["rerun_id"].fillna(0) == 0]
    retention = settings.get("retention", settings)
    baseline_method = retention.get("baseline_method", "none")
    baseline_r = retention.get("reference_R", 3)
    verdict_ready = retention.get("margin") is not None and retention.get("mode") in {"abs_pts", "relative"} \
        and retention.get("use_ci_bound") is not None
    records = []
    for dataset, part in rows.groupby("dataset", sort=True):
        base = part[(part["method"] == baseline_method) & (part["k"] == 1) & (part["R"] == baseline_r)]
        for (method, k, R), cell in part.groupby(["method", "k", "R"], sort=True):
            paired = cell[["item_id", "correct"]].merge(base[["item_id", "correct"]], on="item_id", suffixes=("", "_base"))
            if paired.empty:
                continue
            diff, low, high = paired_bootstrap_ci(paired["correct"], paired["correct_base"], n_boot, seed)
            base_vit, cell_vit = base["flops_vit"].mean(), cell["flops_vit"].mean()
            base_total, cell_total = base["flops_total"].mean(), cell["flops_total"].mean()
            record = {"dataset": dataset, "method": method, "k": k, "R": R, "n": len(paired),
                      "accuracy_diff": diff, "ci_low": low, "ci_high": high,
                      "vision_flops_reduction": 1 - cell_vit / base_vit if base_vit else float("nan"),
                      "total_flops_reduction": 1 - cell_total / base_total if base_total else float("nan")}
            if verdict_ready:
                measure = low if retention["use_ci_bound"] else diff
                margin = retention["margin"] / 100 if retention["mode"] == "abs_pts" else abs(float(paired["correct_base"].mean())) * retention["margin"]
                record["verdict"] = bool(measure >= -margin and cell_vit < base_vit)
            records.append(record)
    return pd.DataFrame(records)
