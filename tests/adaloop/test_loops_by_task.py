"""CPU checks for the full-image loop-depth task analysis."""
import matplotlib
import pandas as pd
import pytest

from adaloop.analysis.loops_by_task import (
    loop_examples,
    loop_transition_table,
    plot_loops_by_task,
    task_accuracy_by_r,
)

matplotlib.use("Agg")

SETTINGS = {"n_items": 3, "k": 1.0, "R_values": [1, 2, 3], "n_boot": 100, "seed": 0}


def _grid() -> pd.DataFrame:
    rows = []
    scores = {
        "a": [0.0, 1.0, 1.0],  # loop-fixable
        "b": [1.0, 0.0, 1.0],  # loop-broken
        "c": [None, 1.0, 0.0],  # ungraded at R=1, never wrong by default
    }
    for item_id, values in scores.items():
        for R, correct in enumerate(values, start=1):
            rows.append({"dataset": "chartqa", "item_id": item_id, "k": 1.0, "R": R, "pred": f"p{R}",
                         "question": f"question {item_id}", "correct": correct,
                         "correct_clean": 1.0 if correct is not None else None})
    for R in SETTINGS["R_values"]:
        rows.append({"dataset": "judge", "item_id": "j", "k": 1.0, "R": R, "pred": "same",
                     "question": "judge question", "correct": None, "correct_clean": None})
    table = pd.DataFrame(rows)
    table.attrs["coverage"] = pd.DataFrame({"dataset": ["chartqa", "judge"]})
    return table


def test_task_accuracy_by_r_keeps_ungraded_rows_out_of_accuracy() -> None:
    summary = task_accuracy_by_r(_grid(), SETTINGS)

    r1 = summary[summary["R"] == 1].iloc[0]
    r2 = summary[summary["R"] == 2].iloc[0]
    assert r1["n_items"] == 3
    assert r1["n_graded"] == 2
    assert r1["n_not_graded"] == 1
    assert r1["accuracy"] == 50.0
    assert r2["accuracy"] == pytest.approx(200 / 3)
    assert r2["n_paired"] == 2
    assert r2["correct_clean_accuracy"] == 100.0
    print("PASS loops_by_task: ungraded rows are excluded from accuracy, not counted as wrong")


def test_loop_transition_table_counts_only_observed_wrong_scores() -> None:
    transitions = loop_transition_table(_grid(), SETTINGS).iloc[0]

    assert transitions["loop_fixable"] == 1
    assert transitions["loop_broken"] == 1
    assert transitions["n_not_graded"] == 1
    print("PASS loops_by_task: loop-fixable and loop-broken counts ignore ungraded labels")


def test_loop_examples_and_f15_plot() -> None:
    grid = _grid()
    examples = loop_examples(grid, SETTINGS, n_per_dataset=2)
    fig = plot_loops_by_task(task_accuracy_by_r(grid, SETTINGS))

    assert examples["item_id"].tolist() == ["a", "b", "j"]
    assert set(examples["dataset"]) == {"chartqa", "judge"}
    assert examples.loc[0, "question"] == "question a"
    assert examples.loc[0, "pred_R1"] == "p1"
    assert examples.loc[0, "correct_R2"] == 1.0
    assert len(fig.axes) == 1
    print("PASS loops_by_task: changed examples and the F15 figure are available")
