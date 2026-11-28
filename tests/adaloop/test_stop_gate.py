import json

import numpy as np
import pandas as pd
import torch

from adaloop.core.controller.look_labels import look_labels
from adaloop.core.controller.probe_gate import cross_fitted_scores, fit_thresholds, threshold_exits
from adaloop.core.controller.stop_gate import (
    at_matched_cost,
    first_repeat,
    macro_bootstrap_ci,
    oracle_exits,
    split_by_group,
    task_weights,
)
from adaloop.core.controller.synthetic import SYNTHETIC_PARAMS, synthetic_grid
from adaloop.orchestration.stop_gate_data import build_gate_data, load_gate_grids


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


def _write(folder, grid, features, digest, name="grid_partial.parquet"):
    """One grid folder in the saved layout."""
    rows = grid.assign(config_hash=digest, pred=grid["correct"].astype(str), flops_decode=1.0, grader="exact",
                       answers=[["x"]] * len(grid), grid_hw=[[1, 2, 2]] * len(grid))
    saved = folder / "features" / "base" / digest
    saved.mkdir(parents=True)
    rows.to_parquet(folder / name, index=False)
    for benchmark, item_id in rows[["benchmark", "item_id"]].drop_duplicates().itertuples(index=False):
        torch.save(features[benchmark, item_id], saved / f"{benchmark}_{item_id}.pt")


def test_loader_reads_ctrl_train_rows_and_k1_only_sources(tmp_path):
    out, digest = tmp_path / "out", "aaaa"
    main, main_f = synthetic_grid(benchmarks=("gqa",))
    _write(out / "main", main, main_f, digest, "grid.parquet")
    (tmp_path / "images.json").write_text(json.dumps({"gqa": {i: i for i in main["item_id"]}}))
    # an extra set with dev and ctrl_train rows at every k
    clevr, clevr_f = synthetic_grid(benchmarks=("clevr",), seed=1)
    _write(out / "extra" / "clevr", clevr, clevr_f, digest)
    # gate_train: one clevr item reused, one run here (k = 1 only); androidcontrol has its own hash
    more, more_f = synthetic_grid(n_items=1, splits=("new",), benchmarks=("clevr", "androidcontrol"), seed=2)
    more = more[more["k"] == 1.0].assign(split="ctrl_train")
    for name, hashed, reused in (("clevr", digest, ["ctrl_train0"]), ("androidcontrol", "bbbb", [])):
        folder = out / "t1" / name
        found = {key: {cell: f for cell, f in more_f[key].items() if cell[0] == 1.0} for key in more_f}
        _write(folder, more[more["benchmark"] == name], found, hashed, "grid.parquet")
        (folder / "items.json").write_text(json.dumps({"run": ["new0"], "reused": reused}))
    cfg = {"out_dir": "out"}
    ctrl = {"variant": "base", "splits": {"train": "ctrl_train", "val": "ctrl_val", "dev": "dev"},
            "ctrl_val": {"image_frac": 0.2, "seed": 0, "item_images": "images.json"},
            "look": {"mode": "restart", "k": 1.0}, "charge_features": True, "features": ["kl_prev", "pred_changed"]}
    gate = {"main_folder": "main", "extra_folders": "extra", "train_folder": "t1", "config_hash": digest,
            "other_hash": {"androidcontrol": "bbbb"}, "manifest": "none_{name}.json", "judge_sets": [],
            "clean_sets": [], "main_tasks": ["gqa"], "extra_split": {"train": 0.4, "val": 0.1, "report": 0.5, "seed": 0}}

    grid, features, summary = load_gate_grids(cfg, ctrl, gate, tmp_path)
    parts = grid.drop_duplicates(["benchmark", "item_id"]).set_index(["benchmark", "item_id"])["part"]
    assert set(parts["clevr"].filter(like="dev")) == {"report"}  # dev is all report once there are training items
    assert set(parts["clevr"].filter(regex="ctrl_train|new")) == {"train", "val"}
    assert parts["androidcontrol", "new0"] in ("train", "val")
    assert summary.set_index("task").loc["clevr", "items_low_k"] == 12

    data = build_gate_data(grid, features, SYNTHETIC_PARAMS, ctrl, [1.0, 0.25])
    full, low = data[1.0][0].keys, data[0.25][0].keys
    assert len(full) == 12 + 13 + 1 and len(low) == 12 + 12
    assert "new0" not in set(low["item_id"])


def test_probe_scores_are_out_of_sample_for_training_items():
    rng = np.random.default_rng(0)
    h = rng.normal(size=(40, 1, 200))  # far more dimensions than items: an in-sample probe would fit the noise
    correct = rng.integers(0, 2, size=(40, 1)).astype(float)
    train = np.arange(40) < 30
    p_hat = cross_fitted_scores(h, correct, train, pd.Series(np.arange(40).astype(str)), np.ones(40), 1e-3, 5, 0)
    assert np.abs(p_hat[train, 0] - correct[train, 0]).mean() > 0.3


def test_thresholds_stop_where_it_pays():
    p_hat = np.array([[0.9, 0.9], [0.1, 0.9]])
    reward = np.array([[1.0, 0.0], [0.0, 1.0]])
    thresholds = fit_thresholds(p_hat, reward, np.ones(2))
    assert threshold_exits(p_hat, thresholds).tolist() == [0, 1]
