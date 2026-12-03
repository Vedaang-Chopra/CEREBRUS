"""Paper headline tables from saved per-item rows: Set-B macro grid, paired CIs, preregistration verdict (CPU only)."""
import numpy as np
import pandas as pd

KEY = ["dataset", "item_id"]
JUDGE_DATASETS = {"visionthink", "babyvision", "babyvision_blanks", "screen2words"}


def setb_rows(rows: pd.DataFrame, id_cell: tuple[str, float, int]) -> pd.DataFrame:
    """Dev, first-run, rule-graded rows restricted to the item ids of one reference cell (the Set-B items)."""
    rows = rows[(rows["split"] == "dev") & (rows["rerun_id"] == 0) & ~rows["dataset"].isin(JUDGE_DATASETS)]
    method, k, R = id_cell
    ids = rows[(rows["method"] == method) & (rows["k"] == k) & (rows["R"] == R)][KEY].drop_duplicates()
    rows = rows.merge(ids, on=KEY)
    # set_compare rows saved no flops_vit. Vision cost does not depend on R, and a post-encoder selector encodes the
    # full image, so fill from the same item/method/k at another R, then from the item's full-image row.
    rows["flops_vit"] = rows["flops_vit"].fillna(rows.groupby([*KEY, "method", "k"])["flops_vit"].transform("first"))
    full_vit = rows[rows["method"] == "none"].groupby(KEY)["flops_vit"].first().rename("full_vit")
    rows = rows.join(full_vit, on=KEY)
    post_encoder = ~rows["method"].isin(["lowres", "none"])
    rows.loc[post_encoder, "flops_vit"] = rows.loc[post_encoder, "flops_vit"].fillna(rows.loc[post_encoder, "full_vit"])
    return rows.drop(columns="full_vit")


def macro_cells(rows: pd.DataFrame, min_datasets: int) -> pd.DataFrame:
    """Macro accuracy (%) and mean vision / total GFLOPs per method x k x R, over cells covering >= min_datasets."""
    out = []
    for (method, k, R), cell in rows.groupby(["method", "k", "R"]):
        if cell["dataset"].nunique() < min_datasets:
            continue
        per_ds = cell.groupby("dataset")[["correct", "flops_vit", "flops_total"]].mean()  # each dataset weighs the same
        out.append({"method": method, "k": k, "R": int(R), "acc": 100 * per_ds["correct"].mean(),
                    "n_ds": len(per_ds), "n_items": len(cell),
                    "gflops_vit": per_ds["flops_vit"].mean() / 1e9, "gflops_total": per_ds["flops_total"].mean() / 1e9})
    return pd.DataFrame(out)


def paired_macro_diff(rows: pd.DataFrame, a: tuple, b: tuple, n_boot: int, seed: int) -> dict:
    """Macro accuracy a - b in points, with a 95% paired bootstrap CI (items resampled within each dataset)."""
    def cell(spec):
        method, k, R = spec
        part = rows[(rows["method"] == method) & (rows["k"] == k) & (rows["R"] == R)]
        return part.set_index(KEY)["correct"].astype(float)
    pair = pd.concat([cell(a).rename("a"), cell(b).rename("b")], axis=1, join="inner").reset_index()
    rng = np.random.default_rng(seed)
    boot = []
    for _, ds in pair.groupby("dataset"):
        diff = (ds["a"] - ds["b"]).to_numpy()  # (n_items,)
        boot.append(diff[rng.integers(0, diff.size, size=(n_boot, diff.size))].mean(axis=1))  # (n_boot,)
    macro = 100 * np.mean(boot, axis=0)
    point = 100 * pair.assign(d=pair["a"] - pair["b"]).groupby("dataset")["d"].mean().mean()
    low, high = np.percentile(macro, [2.5, 97.5])
    return {"a": "/".join(map(str, a)), "b": "/".join(map(str, b)), "diff_pts": point, "ci_low": low,
            "ci_high": high, "n_ds": pair["dataset"].nunique(), "n_pairs": len(pair)}


def prereg_verdict(diffs: pd.DataFrame, cells: pd.DataFrame, baseline: tuple, margin_pts: float) -> pd.DataFrame:
    """Oct 1 rule per candidate (diffs vs baseline): lower vision FLOPs and accuracy within the margin, three readings."""
    base_cell = cells[(cells["method"] == baseline[0]) & (cells["k"] == baseline[1]) & (cells["R"] == baseline[2])].iloc[0]
    out = []
    for _, d in diffs.iterrows():
        method, k, R = d["a"].split("/")
        c = cells[(cells["method"] == method) & (cells["k"] == float(k)) & (cells["R"] == int(R))].iloc[0]
        relative = -margin_pts / 100 * base_cell["acc"]  # 2% of baseline accuracy, in points
        lower_vit = c["gflops_vit"] < base_cell["gflops_vit"]
        out.append({"candidate": d["a"], "acc": c["acc"], "baseline_acc": base_cell["acc"], "diff_pts": d["diff_pts"],
                    "ci_low": d["ci_low"], "ci_high": d["ci_high"], "vision_gflops": c["gflops_vit"], "baseline_vision_gflops": base_cell["gflops_vit"],
                    "total_gflops": c["gflops_total"], "baseline_total_gflops": base_cell["gflops_total"],
                    "pass_abs_point": bool(lower_vit and d["diff_pts"] >= -margin_pts),
                    "pass_rel_point": bool(lower_vit and d["diff_pts"] >= relative),
                    "pass_abs_ci_bound": bool(lower_vit and d["ci_low"] >= -margin_pts)})
    return pd.DataFrame(out)


def rerun_spread(rows: pd.DataFrame, method: str, k: float) -> pd.DataFrame:
    """Run 0 vs reshuffled-batch run 1 per R: macro accuracy of each run, their SD, answer and correctness flip rates."""
    rows = rows[(rows["split"] == "dev") & (rows["method"] == method) & (rows["k"] == k)
                & ~rows["dataset"].isin(JUDGE_DATASETS)]
    out = []
    for R, cell in rows.groupby("R"):
        pair = cell.pivot_table(index=KEY, columns="rerun_id", values="correct", aggfunc="first").dropna()
        preds = cell.pivot_table(index=KEY, columns="rerun_id", values="pred", aggfunc="first").reindex(pair.index)
        macro = 100 * pair.groupby("dataset").mean().mean()  # per run
        out.append({"method": method, "k": k, "R": int(R), "n_ds": pair.index.get_level_values(0).nunique(),
                    "n_items": len(pair), "acc_run0": macro[0], "acc_run1": macro[1], "sd": macro[[0, 1]].std(),
                    "answer_flip_pct": 100 * (preds[0].fillna("") != preds[1].fillna("")).mean(),  # no prediction = ""
                    "correct_flip_pct": 100 * (pair[0] != pair[1]).mean()})
    return pd.DataFrame(out)


def latency_table(rows: pd.DataFrame, source: str) -> pd.DataFrame:
    """Batch-1 latency per cell: median and quartiles in seconds (the mean is skewed by single stalls of 10-120 s)."""
    rows = rows[(rows["source"] == source) & ~rows["dataset"].isin(JUDGE_DATASETS)]
    q = rows.groupby(["method", "k", "R"])["latency_s"]
    return pd.DataFrame({"n": q.count(), "median_s": q.median(), "q25_s": q.quantile(0.25), "q75_s": q.quantile(0.75),
                         "mean_s": q.mean(), "max_s": q.max()}).reset_index()


def macro_ci(rows: pd.DataFrame, cells: pd.DataFrame, n_boot: int, seed: int) -> pd.DataFrame:
    """Add a 95% CI to each cell's macro accuracy (items resampled within each dataset)."""
    rng = np.random.default_rng(seed)
    lows, highs = [], []
    for _, c in cells.iterrows():
        part = rows[(rows["method"] == c["method"]) & (rows["k"] == c["k"]) & (rows["R"] == c["R"])]
        boot = [ds["correct"].to_numpy(float)[rng.integers(0, len(ds), size=(n_boot, len(ds)))].mean(axis=1)
                for _, ds in part.groupby("dataset")]  # each (n_boot,)
        low, high = np.percentile(100 * np.mean(boot, axis=0), [2.5, 97.5])
        lows.append(low)
        highs.append(high)
    return cells.assign(ci_low=lows, ci_high=highs)


def capability_gains(rows: pd.DataFrame, a: tuple, b: tuple, n_boot: int, seed: int) -> pd.DataFrame:
    """Macro a - b (points, paired CI) within each capability group of datasets."""
    out = []
    for capability, part in rows.groupby("capability"):
        d = paired_macro_diff(part, a, b, n_boot, seed)
        out.append({"capability": capability, **d})
    return pd.DataFrame(out).sort_values("diff_pts", ascending=False)
