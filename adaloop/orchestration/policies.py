"""S11 + S12 in one call: trees, the controller and the heuristic, policy_eval.parquet."""
from pathlib import Path

import pandas as pd

from adaloop.core.controller.rows import select_on_dev
from adaloop.orchestration.capacity import run_capacity
from adaloop.orchestration.controller import run_heuristic
from adaloop.orchestration.tree import check_test_allowed, controller_dir, run_tree
from adaloop.schemas.cost import CostParams


def extra_dev_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Secondary table: per method, (k0, lambda) and extra benchmark, accuracy in % and mean FLOPs / mean cost_ref
    (means over items and seeds). Dev of the extra datasets: it chooses nothing and is not the headline."""
    keys = ["benchmark", "method", "k0", "lam"]
    table = rows.groupby(keys, as_index=False).agg(
        n_items=("item_id", "nunique"), accuracy=("correct", "mean"), flops=("flops_total", "mean"),
        cost_ref=("cost_ref", "mean"))
    table = table.assign(accuracy=100.0 * table["accuracy"], cost_frac=table["flops"] / table["cost_ref"])
    return table[keys + ["n_items", "accuracy", "cost_frac"]]


def run_policies(cfg: dict, ctrl: dict, root: str | Path, params: CostParams | None = None) -> pd.DataFrame:
    """tree.parquet, controller (architecture chosen on ctrl_val, `run_capacity`) and heuristic,
    policy_eval.parquet, and the dev choice of (k0, lambda) per cost cap.

    With `pool.folders`, also policy_eval_extra.parquet and tables/T7_extra_dev.csv (the extra datasets' dev, apart)."""
    if ctrl["splits"]["dev"] not in ctrl["splits"]["eval"]:
        raise ValueError("`splits.eval` must hold the dev split: (k0, lambda) per cost cap is chosen from its rows")
    check_test_allowed(ctrl["splits"]["eval"])
    tree, features = run_tree(cfg, ctrl, root, params)
    out = controller_dir(cfg, ctrl, root)
    extra: list[pd.DataFrame] = []
    learned, _, _ = run_capacity(tree, features, ctrl, out_dir=out, extra=extra)
    ruled, thresholds = run_heuristic(tree, features, ctrl, extra=extra)
    if extra:
        apart = pd.concat(extra, ignore_index=True)
        apart.to_parquet(out / "policy_eval_extra.parquet", index=False)
        (out / "tables").mkdir(parents=True, exist_ok=True)
        extra_dev_table(apart).to_csv(out / "tables" / "T7_extra_dev.csv", index=False)
    rows = pd.concat([learned, ruled], ignore_index=True)
    rows.to_parquet(out / "policy_eval.parquet", index=False)
    thresholds.to_csv(out / "heuristic_thresholds.csv", index=False)
    select_on_dev(rows, ctrl["cap_fracs"], ctrl["splits"]["dev"]).to_csv(out / "select_dev.csv", index=False)
    print(f"{len(rows)} policy rows -> {out / 'policy_eval.parquet'}")
    return rows
