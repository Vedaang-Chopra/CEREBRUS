"""A second score of stored grid rows: `correct_clean`, ChartQA format noise removed. `correct` is never changed."""
import pandas as pd

from adaloop.core.eval.extra_scorers import grade


def add_correct_clean(table: pd.DataFrame) -> pd.DataFrame:
    """A copy with `correct_clean`: `relaxed_clean` for rows graded `relaxed`, the stored `correct` for all others."""
    out = table.copy()
    out["correct_clean"] = [
        grade("relaxed_clean", row.pred, list(row.answers)) if row.grader == "relaxed" else row.correct
        for row in table.itertuples()
    ]
    return out
