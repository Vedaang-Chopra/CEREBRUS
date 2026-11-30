"""CPU summaries and examples for saved evidence-condition rows."""
from pathlib import Path

import numpy as np
import pandas as pd


def _read_evidence(root: str | Path) -> pd.DataFrame:
    """Load all dataset JSONL files from one evidence run folder."""
    files = sorted(Path(root).glob("*.jsonl"))
    if not files:
        raise FileNotFoundError(f"no evidence JSONL rows under {root}")
    return pd.concat([pd.read_json(path, lines=True) for path in files], ignore_index=True)


def _paired_accuracy(rows: pd.DataFrame, samples: int, seed: int) -> pd.DataFrame:
    """Summarize accuracy and paired bootstrap differences against full and DivPrune."""
    output = []
    rng = np.random.default_rng(seed)
    for dataset, group in rows.groupby("dataset"):
        wide = group.pivot_table(index="item_id", columns="condition", values="correct", aggfunc="first")
        for condition in wide.columns:
            values = wide[condition].dropna().to_numpy(float)
            entry = {"dataset": dataset, "condition": condition, "oracle": condition in {"keymap", "gold_box"},
                     "n": len(values), "accuracy": 100 * values.mean() if len(values) else np.nan}
            if len(values):
                draws = rng.integers(0, len(values), size=(samples, len(values)))
                entry["ci_low"], entry["ci_high"] = np.percentile(100 * values[draws].mean(axis=1), [2.5, 97.5])
            for baseline in ("full", "divprune"):
                if condition != baseline and baseline in wide:
                    paired = wide[[condition, baseline]].dropna().to_numpy(float)
                    if len(paired):
                        diffs = 100 * (paired[:, 0] - paired[:, 1])
                        draws = rng.integers(0, len(diffs), size=(samples, len(diffs)))
                        entry[f"diff_vs_{baseline}"] = float(diffs.mean())
                        entry[f"diff_vs_{baseline}_ci_low"], entry[f"diff_vs_{baseline}_ci_high"] = np.percentile(
                            diffs[draws].mean(axis=1), [2.5, 97.5])
            output.append(entry)
    return pd.DataFrame(output)


def evidence_tables(cfg: dict, root: str | Path) -> dict[str, pd.DataFrame]:
    """Build accuracy, full-correct subset, recall, attention and cost tables from saved rows."""
    rows = _read_evidence(root)
    accuracy = _paired_accuracy(rows, cfg.get("bootstrap_samples", 2000), cfg.get("seed", 42))
    full_rows = rows[rows["condition"] == "full"]
    full_labels = full_rows.set_index(["dataset", "item_id"])["correct"] >= 0.5
    row_keys = pd.MultiIndex.from_frame(rows[["dataset", "item_id"]])
    saved_labels = rows.get("full_correct", pd.Series(index=rows.index, dtype=float)).fillna(0).to_numpy() >= 0.5
    rows = rows.copy()
    rows["full_correct"] = [bool(full_labels.get(key, saved_labels[i])) for i, key in enumerate(row_keys)]
    full_correct = rows[rows["full_correct"]]
    subset = _paired_accuracy(full_correct, cfg.get("bootstrap_samples", 2000), cfg.get("seed", 42))
    recall = rows.groupby(["dataset", "condition", "oracle"], dropna=False)["evidence_recall"].mean().reset_index()
    attention = rows.groupby(["dataset", "condition", "oracle"], dropna=False)[
        ["attention_mass_in_box", "attention_lift", "attention_pointing"]].mean().reset_index()
    cost_cols = [column for column in ("flops_vit", "flops_selector", "flops_prefill", "flops_decode", "flops_total")
                 if column in rows]
    cost = rows.groupby(["dataset", "condition", "oracle"], dropna=False)[cost_cols].mean().reset_index()
    return {"accuracy": accuracy, "accuracy_full_correct": subset, "recall": recall,
            "attention_vs_box": attention, "cost": cost}


def evidence_examples(rows: pd.DataFrame, n: int = 2) -> pd.DataFrame:
    """Pick correct and incorrect examples by condition for evidence overlays."""
    required = {"item_id", "condition", "correct"}
    if not required.issubset(rows.columns):
        raise ValueError(f"evidence rows need columns {sorted(required)}")
    ordered = rows[rows["correct"].notna()].copy()
    ordered["success"] = ordered["correct"] >= 0.5
    groups = ordered.groupby(["dataset", "condition", "success"], group_keys=False)
    return pd.concat([groups.head(n), groups.tail(n)]).drop_duplicates(
        subset=[column for column in ("dataset", "item_id", "condition") if column in ordered.columns])
