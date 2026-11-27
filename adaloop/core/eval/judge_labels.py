"""Judge labels against result rows: which rows need one, the join back, and the agreement with exact-match grades.

A label depends only on (benchmark, item_id, pred), so one label serves every cell that gave the same prediction.
"""
import random
from collections.abc import Mapping, Sequence

import pandas as pd


def label_key(row: Mapping) -> tuple:
    """(benchmark, item_id, pred); a missing prediction is None."""
    pred = row["pred"]
    return row["benchmark"], str(row["item_id"]), pred if isinstance(pred, str) else None


def needs_judge(row: Mapping) -> bool:
    """Whether the row was left ungraded (`grade("judge", ...)` is None)."""
    return pd.isna(row["correct"])


def apply_labels(table: pd.DataFrame, labels: Sequence[dict]) -> tuple[pd.DataFrame, int, int]:
    """Fill `correct` (and `correct_lmms`) of ungraded rows from the labels; (table, rows filled, rows still empty).

    Graded rows are not touched.
    """
    table = table.copy()
    correct = {label_key(label): label["correct"] for label in labels}  # the latest label of a key wins
    keys = [label_key(row) for row in table[["benchmark", "item_id", "pred"]].to_dict("records")]
    found = pd.Series([correct.get(key) for key in keys], index=table.index, dtype=float)
    filled = table["correct"].isna() & found.notna()
    for column in ("correct", "correct_lmms"):
        if column in table:
            values = pd.to_numeric(table[column])
            table[column] = values.where(values.notna(), found.where(filled))
    return table, int(filled.sum()), int(table["correct"].isna().sum())


def balanced_sample(rows: Sequence[dict], benchmarks: Sequence[str], n_rows: int, seed: int) -> list[dict]:
    """Distinct predictions graded exactly 1.0 or 0.0, the same number per benchmark x grade (fewer if a group is short).

    Partial TextVQA grades are left out: they are neither right nor wrong.
    """
    distinct = {label_key(row): row for row in rows if row["correct"] in (0.0, 1.0)}
    per_group = n_rows // (2 * len(benchmarks))
    rng, picked = random.Random(seed), []
    for benchmark in benchmarks:
        for grade in (1.0, 0.0):
            group = [distinct[key] for key in sorted(distinct, key=repr)
                     if key[0] == benchmark and distinct[key]["correct"] == grade]
            if len(group) < per_group:
                print(f"{benchmark}, grade {grade:.0f}: only {len(group)} of {per_group} rows")
            picked += rng.sample(group, min(per_group, len(group)))
    return picked


def agreement_tables(decisions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """From columns benchmark, exact (0/1), judge (0/1): agreement in % per benchmark and "all", and the confusion
    counts (exact x judge)."""
    groups = [*decisions.groupby("benchmark"), ("all", decisions)]
    agreement = pd.DataFrame([{"benchmark": name, "n": len(group),
                               "agreement": 100.0 * (group["exact"] == group["judge"]).mean()}
                              for name, group in groups])
    confusion = pd.DataFrame([{"benchmark": name, **{f"exact{e}_judge{j}":
                                                     int(((group["exact"] == e) & (group["judge"] == j)).sum())
                                                     for e in (1, 0) for j in (1, 0)}}
                              for name, group in groups])
    return agreement, confusion


def shown_decisions(decisions: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """`n` decisions to read: disagreements with the exact grade (at most 2/3 of `n`), then agreements."""
    differ = decisions[decisions["exact"] != decisions["judge"]]
    same = decisions[decisions["exact"] == decisions["judge"]]
    n_differ = min(len(differ), max(2 * n // 3, n - len(same)))
    return pd.concat([differ.sample(n_differ, random_state=seed),
                      same.sample(min(len(same), n - n_differ), random_state=seed)])
