"""Controller training on several benchmarks: the grade check, per-benchmark item weights and the extra dev name."""
import numpy as np
import pandas as pd

EXTRA_DEV = "extra_dev"  # fit_split of the extra datasets' dev items: reported apart, chooses nothing
BALANCES = ("none", "benchmark")


def pooled(ctrl: dict) -> bool:
    """Whether `ctrl["pool"]` names any extra grid folder."""
    return bool(ctrl.get("pool", {}).get("folders"))


def check_graded(rows: pd.DataFrame, where: str) -> None:
    """Refuse rows without a grade: an unjudged answer is not a wrong answer."""
    missing = rows[rows["correct"].isna()]
    if not missing.empty:
        counts = missing.groupby("benchmark").size().to_dict()
        raise ValueError(f"{len(missing)} rows without a grade (`correct` is empty) in {where}: {counts}. Run the LLM "
                         "judge on that folder, then merge its labels (`merge_judge`) into grid.parquet")


def item_weights(keys: pd.DataFrame, ctrl: dict) -> np.ndarray | None:
    """(N,) training weights with mean 1, or None for "every item counts the same".

    `pool.balance` "benchmark": the weights of each benchmark of `keys` add up to the same total. Only when pooling.
    """
    if not pooled(ctrl):
        return None
    balance = ctrl["pool"].get("balance", "none")
    if balance not in BALANCES:
        raise ValueError(f"pool.balance must be one of {BALANCES}, got {balance!r}")
    if balance == "none":
        return None
    counts = keys["benchmark"].map(keys["benchmark"].value_counts()).to_numpy(dtype=float)
    return (len(keys) / (keys["benchmark"].nunique() * counts)).astype(np.float32)
