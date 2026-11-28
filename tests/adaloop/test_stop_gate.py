import numpy as np
import pandas as pd

from adaloop.core.controller.look_labels import look_labels
from adaloop.core.controller.stop_gate import (
    at_matched_cost,
    first_repeat,
    macro_bootstrap_ci,
    oracle_exits,
    split_by_group,
    task_weights,
)


def test_split_by_group_never_separates_an_image():
    groups = pd.Series([f"img{i // 3}" for i in range(60)])
    part = split_by_group(groups, {"train": 0.375, "val": 0.125, "report": 0.5}, seed=0)
    assert (part.groupby(groups).nunique() == 1).all()
    assert part.value_counts().to_dict() == {"report": 30, "train": 24, "val": 6}  # 22.5 and 7.5 rounded to groups
    assert part.equals(split_by_group(groups, {"train": 0.375, "val": 0.125, "report": 0.5}, seed=0))


def test_task_weights_give_each_task_the_same_total():
    tasks = pd.Series(["a"] * 6 + ["b"] * 2)
    w = task_weights(tasks)
    assert np.isclose(w[:6].sum(), w[6:].sum()) and np.isclose(w.mean(), 1.0)


def test_stopping_rules():
    same = np.array([[True, False, True, True], [True, False, False, False]])  # column 0 is ignored
    assert first_repeat(same).tolist() == [2, 3]
    correct = np.array([[0.0, 1.0, 1.0], [0.0, 0.0, 0.0]])
    cost = np.tile([0.5, 0.75, 1.0], (2, 1))
    assert oracle_exits(correct, cost, 0.0).tolist() == [1, 0]  # earliest right pass; never right: first pass


def test_matched_cost_interpolates_and_never_extrapolates():
    scores = np.array([[0.0, 0.0], [1.0, 1.0]])
    costs = np.array([[1.0, 1.0], [2.0, 2.0]])
    w = np.array([0.5, 0.5])
    assert np.allclose(at_matched_cost(scores, costs, w, 1.25), 0.25)
    assert at_matched_cost(scores, costs, w, 0.9) is None


def test_macro_bootstrap_averages_tasks_not_items():
    diff = np.array([1.0] * 2 + [0.0] * 8)
    tasks = np.array(["a"] * 2 + ["b"] * 8)
    mean, low, high = macro_bootstrap_ci(diff, tasks, n_boot=200, seed=0)
    assert mean == low == high == 0.5


def test_look_labels_precedence():
    low = np.array([[1, 0], [0, 1], [0, 1], [0, 0], [0, 0]], dtype=float)
    full = np.array([[0, 0], [1, 1], [0, 0], [0, 1], [0, 0]], dtype=float)
    assert look_labels(low, full).tolist() == ["already_right", "both", "loop_only", "vision_limited", "neither"]
