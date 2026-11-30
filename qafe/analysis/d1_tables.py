"""Matched-budget D1 tables from append-only JSONL rows."""
import json
from pathlib import Path

import pandas as pd
from adaloop.core.eval.bootstrap import paired_bootstrap_ci
from adaloop.core.eval.extra_scorers import grade

CONTRASTS = (("global_relevant", "lowres"), ("global_relevant", "global_random"),
             ("global_oracle", "lowres"))
ABLATION_CONTRASTS = (("global_only", "local_only"), ("global_relevant", "local_only"),
                      ("global_relevant", "global_only"))
PAIRED_CONDITIONS = ("full", "lowres", "divprune", "global_random", "global_relevant",
                     "global_attn", "global_attn_full", "global_oracle")


def qafe_tables(cfg: dict, root: str | Path) -> dict[str, pd.DataFrame]:
    """Return matched accuracy, paired contrasts with bootstrap CIs, cost, strata, and ablation tables."""
    path = Path(root) / cfg["output_dir"]
    rows = [json.loads(line) for file in sorted(path.glob("*.jsonl"))
            for line in file.read_text().splitlines() if line.strip()]
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise FileNotFoundError(f"No QAFE D1 rows under {path}; run execution/07_qafe_d1_run.ipynb")
    required = {"item_id", "dataset", "split", "condition", "oracle", "budget", "share", "crop_scale", "R",
                "n_vis", "N_b", "matched", "budget_role", "correct", "flops_vit", "flops_selector", "flops_prefill",
                "flops_decode", "flops_total"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"QAFE D1 rows are missing required columns: {sorted(missing)}")
    if (frame["split"] == "test").any():
        raise ValueError("QAFE D1 analysis refuses sealed test rows")
    chartqa = frame["dataset"].eq("chartqa")
    if chartqa.any():
        frame.loc[chartqa, "correct"] = frame.loc[chartqa].apply(
            lambda row: grade("relaxed_clean", row["pred"] if isinstance(row.get("pred"), str) else "",
                              list(row["answers"]) if isinstance(row.get("answers"), (list, tuple)) else []),
            axis=1)
        print(f"chartqa relaxed_clean regraded={int(chartqa.sum())}")
    matched = frame[frame["matched"] & frame["budget_role"].ne("partial")].copy()
    accuracy = matched.groupby(["dataset", "budget", "condition"], as_index=False)["correct"].agg(
        accuracy="mean", n="count")
    paired_common, paired_diff = [], []
    for (dataset, budget), group in frame[frame["condition"].isin(PAIRED_CONDITIONS)].groupby(
            ["dataset", "budget"], dropna=False):
        present = [condition for condition in PAIRED_CONDITIONS if condition in set(group["condition"])]
        item_condition = group.groupby(["item_id", "condition"], as_index=False).agg(
            correct=("correct", "mean"), n_vis=("n_vis", "mean"))
        pivot = item_condition.pivot(index="item_id", columns="condition", values="correct")
        common = pivot.dropna(subset=present)
        if common.empty:
            continue
        common_rows = item_condition[item_condition["item_id"].isin(common.index)]
        for condition in present:
            condition_rows = common_rows[common_rows["condition"] == condition]
            paired_common.append({"dataset": dataset, "budget": budget, "condition": condition,
                                  "accuracy": float(condition_rows["correct"].mean()),
                                  "mean_n_vis": float(condition_rows["n_vis"].mean()),
                                  "n": len(condition_rows)})
            if condition != "lowres" and "lowres" in common:
                mean, low, high = paired_bootstrap_ci(
                    common[condition], common["lowres"], cfg["n_boot"], cfg["seed"])
                paired_diff.append({"dataset": dataset, "budget": budget,
                                    "contrast": f"{condition}-lowres", "difference": mean,
                                    "ci_low": low, "ci_high": high, "n": len(common)})
    reference = frame[frame["condition"] == "full"].groupby("dataset", as_index=False)["correct"].agg(
        accuracy="mean", n="count")
    group_keys = ["dataset", "budget", "share", "crop_scale", "R"]
    ablation_accuracy = frame[frame["condition"].isin(["global_only", "local_only", "global_random",
                                                        "global_relevant", "global_attn"])]
    ablation_accuracy = ablation_accuracy.groupby(["dataset", "budget", "condition", "share", "crop_scale", "R"],
                                                  as_index=False)["correct"].mean()
    ablation_differences = []
    for cell, group in frame.groupby(group_keys):
        pivot = group.pivot_table(index="item_id", columns="condition", values="correct", aggfunc="first")
        for left, right in ABLATION_CONTRASTS:
            if left not in pivot or right not in pivot:
                continue
            paired = pivot[[left, right]].dropna()
            if paired.empty:
                continue
            mean, low, high = paired_bootstrap_ci(paired[left], paired[right], cfg["n_boot"], cfg["seed"])
            ablation_differences.append({**dict(zip(group_keys, cell)), "contrast": f"{left}-{right}",
                                         "difference": mean, "ci_low": low, "ci_high": high, "n": len(paired)})
    contrasts = []
    for left, right in CONTRASTS:
        left_rows = matched[matched["condition"] == left]
        right_rows = matched[matched["condition"] == right]
        for cell, left_group in left_rows.groupby(group_keys, dropna=False):
            dataset, budget, share, crop_scale, R = cell
            candidates = right_rows[(right_rows["dataset"] == dataset) &
                                    (right_rows["budget"] == budget) & (right_rows["R"] == R)]
            if right == "global_random":
                candidates = candidates[(candidates["share"] == share) &
                                        (candidates["crop_scale"] == crop_scale)]
            paired = left_group[["item_id", "correct"]].merge(
                candidates[["item_id", "correct"]], on="item_id", suffixes=("_left", "_right"))
            if paired.empty:
                continue
            mean, low, high = paired_bootstrap_ci(paired["correct_left"], paired["correct_right"],
                                                  cfg["n_boot"], cfg["seed"])
            contrasts.append({**dict(zip(group_keys, cell)), "contrast": f"{left}-{right}",
                              "difference": mean, "ci_low": low, "ci_high": high, "n": len(paired)})
    costs = frame.groupby(["dataset", "budget", "condition"], as_index=False)[
        ["flops_vit", "flops_selector", "flops_prefill", "flops_decode", "flops_total"]].mean()
    if "evidence_area" in matched:
        matched["evidence_area"] = pd.to_numeric(matched["evidence_area"], errors="coerce")  # None when no box
        matched["evidence_area_bin"] = pd.cut(matched["evidence_area"], [0, .01, .05, .2, 1],
                                               include_lowest=True)
        evidence = matched.groupby(["dataset", "budget", "condition", "evidence_area_bin"],
                                  observed=True, as_index=False)["correct"].mean()
    else:
        evidence = pd.DataFrame(columns=["dataset", "budget", "condition", "evidence_area_bin", "correct"])
    ablations = matched.groupby(["dataset", "budget", "condition", "share", "crop_scale", "R"],
                               as_index=False)["correct"].mean()
    unmatched = (frame.loc[~frame["matched"]].groupby(["dataset", "condition"], as_index=False)
                 .size().rename(columns={"size": "unmatched_n"}))
    partial_n = int(frame["budget_role"].eq("partial").sum())
    print(f"Matched rows: {len(matched)}/{len(frame)}; partial-budget rows excluded from matched tables: {partial_n}; unmatched rows by dataset/condition:")
    print(unmatched.to_string(index=False) if not unmatched.empty else "none")
    return {"accuracy": accuracy, "full_reference": reference, "paired_differences": pd.DataFrame(contrasts),
            "ablation_differences": pd.DataFrame(ablation_differences), "cost": costs,
            "evidence_area": evidence, "ablations": ablations,
            "ablation_accuracy": ablation_accuracy, "unmatched": unmatched, "rows": frame,
            "paired_common": pd.DataFrame(paired_common), "paired_common_differences": pd.DataFrame(paired_diff)}


def qafe_examples(rows: pd.DataFrame, n: int = 8) -> pd.DataFrame:
    """Return one row per item-condition for qualitative inspection."""
    return rows.drop_duplicates(["dataset", "item_id", "condition"]).head(n)
