"""Controller training on several benchmarks: the grade check, the main / extra item weights and the extra dev name."""
import numpy as np
import pandas as pd

EXTRA_DEV = "extra_dev"  # fit_split of the extra datasets' dev items: reported apart, chooses nothing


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


def item_weights(keys: pd.DataFrame, ctrl: dict, main: set) -> np.ndarray | None:
    """(N,) training weights with mean 1, or None for "every item counts the same" (no extra item in `keys`).

    The items of the `main` benchmarks together get `pool_weights.main` of the total, each the same; the extra
    benchmarks share `pool_weights.extra` equally, whatever their item counts.
    """
    if not pooled(ctrl):
        return None
    is_main = keys["benchmark"].isin(main).to_numpy()
    if is_main.all():
        return None
    shares = ctrl["pool_weights"]
    if not is_main.any() or shares["main"] <= 0 or shares["extra"] < 0:
        raise ValueError(f"pool weights need main items and shares main > 0, extra >= 0, got {shares}")
    extra = keys.loc[~is_main, "benchmark"]
    weights = np.full(len(keys), shares["main"] / is_main.sum())
    weights[~is_main] = shares["extra"] / (extra.nunique() * extra.map(extra.value_counts()).to_numpy())
    return (weights * len(keys) / weights.sum()).astype(np.float32)
