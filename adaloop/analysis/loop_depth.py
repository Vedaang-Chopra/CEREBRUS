"""Loop-depth summaries, paired gains, and answer-transition counts."""
import numpy as np
import pandas as pd

from adaloop.analysis.stats import accuracy_table
from adaloop.core.eval.bootstrap import paired_bootstrap_ci



def accuracy_by_r(rows: pd.DataFrame, n_boot: int, seed: int) -> pd.DataFrame:
    """Accuracy, intervals, and mean costs by dataset, method, k, and loop count."""
    if "rerun_id" in rows:
        rows = rows[rows["rerun_id"].fillna(0) == 0]
    grouping = [column for column in ("dataset", "capability", "method", "k", "R") if column in rows]
    output = []
    for cell, group in rows.groupby(grouping, dropna=False, sort=True):
        table = accuracy_table(group.assign(dataset="cell"), n_boot, seed)
        if table.empty:
            continue
        record = {**dict(zip(grouping, cell if isinstance(cell, tuple) else (cell,))),
                  **table.iloc[0][["n", "accuracy", "ci_low", "ci_high"]].to_dict()}
        for cost in ("flops_vit", "flops_total", "latency_s"):
            if cost in group:
                record[cost] = group[cost].mean()
        for cost, output_name in (("flops_vit", "gflops_vit"), ("flops_total", "gflops_total")):
            if cost in group:
                record[output_name] = group[cost].mean() / 1e9
        output.append(record)
    return pd.DataFrame(output)


def loop_gain_table(rows: pd.DataFrame, n_boot: int, seed: int) -> pd.DataFrame:
    """Paired accuracy gains for R=1→3 and R=3→5 by dataset, method, and k."""
    if "rerun_id" in rows:
        rows = rows[rows["rerun_id"].fillna(0) == 0]
    groups = [column for column in ("dataset", "method", "k") if column in rows]
    output = []
    for cell, group in rows.groupby(groups, sort=True, dropna=False):
        for lower, upper in ((1, 3), (3, 5)):
            pair = group[group["R"].isin([lower, upper])].pivot(index="item_id", columns="R", values="correct").dropna()
            if lower not in pair or upper not in pair:
                continue
            diff, low, high = paired_bootstrap_ci(pair[upper], pair[lower], n_boot, seed)
            output.append({**dict(zip(groups, cell if isinstance(cell, tuple) else (cell,))),
                           "from_R": lower, "to_R": upper, "n": len(pair),
                           "gain": diff, "ci_low": low, "ci_high": high})
    return pd.DataFrame(output)


def transition_table(rows: pd.DataFrame, pairs: list[tuple[int, int]] | None = None) -> pd.DataFrame:
    """Count four right/wrong transitions per dataset and adjacent R pair."""
    if "rerun_id" in rows:
        rows = rows[rows["rerun_id"].fillna(0) == 0]
    pairs = pairs or [(1, 2), (2, 3), (3, 4), (4, 5)]
    result = []
    grouping = [column for column in ("dataset", "method", "k") if column in rows]
    for cell, group in rows.groupby(grouping, sort=True, dropna=False):
        wide = group.pivot_table(index="item_id", columns="R", values="correct", aggfunc="last")
        for first, second in pairs:
            if first not in wide or second not in wide:
                continue
            pair = wide[[first, second]].dropna()
            first_right, second_right = pair[first] > 0, pair[second] > 0
            counts = {"right_right": int((first_right & second_right).sum()),
                      "wrong_right": int((~first_right & second_right).sum()),
                      "right_wrong": int((first_right & ~second_right).sum()),
                      "wrong_wrong": int((~first_right & ~second_right).sum())}
            result.append({**dict(zip(grouping, cell if isinstance(cell, tuple) else (cell,))),
                           "R_from": first, "R_to": second, "n": len(pair), **counts})
    return pd.DataFrame(result)


def best_r_comparison(rows: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Compare a dev-half-selected fixed R with the per-question oracle R, reported as descriptive headroom."""
    output = []
    groups = [column for column in ("dataset", "method", "k") if column in rows]
    for cell, group in rows.groupby(groups, sort=True, dropna=False):
        main = group[group["rerun_id"].fillna(0) == 0] if "rerun_id" in group else group
        wide = main.pivot_table(index="item_id", columns="R", values="correct", aggfunc="last").dropna()
        if wide.empty or len(wide.columns) < 2:
            continue
        rng = np.random.default_rng(seed)
        ids = np.array(wide.index)
        shuffled = rng.permutation(ids)
        dev = wide.loc[shuffled[:len(ids) // 2]]
        report = wide.loc[shuffled[len(ids) // 2:]]
        if dev.empty or report.empty:
            continue
        chosen_r = int(dev.mean().idxmax())
        fixed = float(report[chosen_r].mean())
        oracle = float(report.max(axis=1).mean())
        noise_gain = float("nan")
        noise_corrected_gain = float("nan")
        n_noise = 0
        if "rerun_id" in group:
            baseline = group[group["rerun_id"].fillna(0) == 0].pivot_table(
                index="item_id", columns="R", values="correct", aggfunc="last")
            again = group[group["rerun_id"] == 1].pivot_table(
                index="item_id", columns="R", values="correct", aggfunc="last")
            required_r = [1, 2, 3, 4, 5]
            if set(required_r).issubset(baseline.columns) and set(required_r).issubset(again.columns):
                shared = baseline.index.intersection(again.index)
                first = baseline.loc[shared, required_r]
                second = again.loc[shared, required_r]
                valid = first.notna().all(axis=1) & second.notna().all(axis=1)
                first = first.loc[valid]
                second = second.loc[valid]
                n_noise = len(first)
                if n_noise:
                    # Noise oracle: pick the better of two equal runs at the best fixed R (gain from noise alone).
                    best_r = first.mean(axis=0).idxmax()
                    noise_gain = float(np.maximum(first[best_r], second[best_r]).mean() - first[best_r].mean())
                    oracle_gain = float(first.max(axis=1).mean() - first[best_r].mean())
                    noise_corrected_gain = oracle_gain - noise_gain
        output.append({**dict(zip(groups, cell if isinstance(cell, tuple) else (cell,))),
                       "selected_R": chosen_r, "n_dev": len(dev), "n_report": len(report),
                       "fixed_accuracy": fixed, "question_oracle_accuracy": oracle,
                       "n_noise": n_noise, "noise_oracle_gain": noise_gain,
                       "noise_corrected_oracle_gain": noise_corrected_gain})
    return pd.DataFrame(output)


def transition_to_best(rows: pd.DataFrame) -> pd.DataFrame:
    """Count R=1 to per-question best-R transitions per dataset, method, and token budget."""
    if "rerun_id" in rows:
        rows = rows[rows["rerun_id"].fillna(0) == 0]
    groups = [column for column in ("dataset", "method", "k") if column in rows]
    output = []
    for cell, group in rows.groupby(groups, sort=True, dropna=False):
        wide = group.pivot_table(index="item_id", columns="R", values="correct", aggfunc="last").dropna()
        if 1 not in wide or len(wide.columns) < 2:
            continue
        best = wide.idxmax(axis=1).astype(int)
        best_scores = pd.Series([wide.loc[item, r] for item, r in best.items()], index=best.index)
        first_right, best_right = wide[1] > 0, best_scores > 0
        counts = {"right_right": int((first_right & best_right).sum()),
                  "wrong_right": int((~first_right & best_right).sum()),
                  "right_wrong": int((first_right & ~best_right).sum()),
                  "wrong_wrong": int((~first_right & ~best_right).sum())}
        output.append({**dict(zip(groups, cell if isinstance(cell, tuple) else (cell,))), "R_from": 1,
                       "R_to": "best", "n": len(wide), **counts})
    return pd.DataFrame(output)
