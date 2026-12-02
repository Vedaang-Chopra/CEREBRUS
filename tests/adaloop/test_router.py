"""Small CPU checks for the router's training and decision primitives."""
import numpy as np
import pandas as pd
import pytest
import torch

from adaloop.core.controller.router_features import router_feature_blocks
from adaloop.core.controller.stop_gate import at_matched_cost
from adaloop.orchestration.router import router_compare, standardize_router, task_rule_picks, train_router


def test_standardization_uses_train_only():
    train, val = standardize_router(np.array([[0.0], [2.0]]), np.array([[100.0]]))
    np.testing.assert_allclose(train[:, 0], [-1.0, 1.0])
    np.testing.assert_allclose(val[:, 0], [99.0])


def test_feature_blocks_and_sealed_test():
    grid = pd.DataFrame([dict(benchmark="gqa", item_id="a", split="ctrl_train", k=1.0, R=1,
                              question_type="what", n_vis_full=4, n_txt=8)])
    key = ("gqa", "a")
    args = ({key: "hi"}, {key: [0, 1]}, {key: (10, 5)}, np.array([[1, 2], [3, 4]]))
    blocks = router_feature_blocks(grid, *args)[key]
    assert blocks["task"].shape == (1,) and blocks["meta"].shape == (8,)
    np.testing.assert_allclose(blocks["question"], [2, 3])
    with pytest.raises(ValueError, match="test split"):
        router_feature_blocks(grid.assign(split="test"), *args)


def test_task_rule_and_unknown_fallback():
    rewards = np.array([[1.0, 0.0], [0.9, 0.0], [0.0, 2.0]])
    picks = task_rule_picks(np.array(["a", "a", "b"]), np.array(["x", "y", "x"]), rewards,
                            np.array(["a", "b", "unknown"]), np.array(["x", "x", "x"]))
    np.testing.assert_array_equal(picks, [0, 1, 1])


def test_router_learns_separable_choices():
    x = np.array([[-1.0], [-1.0], [1.0], [1.0]], dtype=np.float32)
    reward = np.array([[1, 0], [1, 0], [0, 1], [0, 1]], dtype=np.float32)
    cfg = dict(dropout=0.0, lr=0.1, weight_decay=0.0, batch_size=4, entropy_bonus=0.0, epochs=100, patience=30)
    model, _, _ = train_router((x, reward), (x, reward), 0, 0, cfg)
    with torch.no_grad():
        picks = model(torch.from_numpy(x)).argmax(dim=1).numpy()
    np.testing.assert_array_equal(picks, [0, 0, 1, 1])


def test_matched_cost_does_not_extrapolate():
    scores = np.array([[0.0, 1.0], [1.0, 1.0]])
    costs = np.array([[1.0, 1.0], [2.0, 2.0]])
    assert at_matched_cost(scores, costs, np.ones(2), 3.0) is None


def test_comparison_marks_unreachable_cap():
    records = []
    for method, lam, cap, cost in [("router_full", 0.0, np.nan, 1.0),
                                    ("router_full", 1.0, np.nan, 2.0),
                                    ("best_fixed", np.nan, 3.0, 3.0),
                                    ("oracle", np.nan, 3.0, 3.0)]:
        records.append(dict(method=method, lam=lam, cap_frac=cap, split="dev", benchmark="gqa",
                            item_id="a", seed=0, correct=1.0, flops_total=cost, cost_ref=1.0))
    ctrl = {"splits": {"dev": "dev"}, "cap_fracs": [3.0], "bootstrap": {"n_boot": 10, "seed": 0}}
    result = router_compare(pd.DataFrame(records), ctrl, {})
    assert np.isnan(result.iloc[0].accuracy)
    assert "does not reach" in result.iloc[0].note


def test_type_rule_falls_back_for_rare_types():
    rewards = np.array([[0.0, 1.0], [1.0, 0.0], [1.0, 0.0]])
    picks = task_rule_picks(np.array(["a", "a", "a"]), np.array(["rare", "common", "common"]), rewards,
                            np.array(["a", "a"]), np.array(["rare", "common"]), min_type_items=2)
    np.testing.assert_array_equal(picks, [0, 0])
