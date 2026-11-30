import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import adaloop.analysis.controller as analysis
from adaloop.analysis.controller import _crossfit_threshold_exits, _pass_arrays
from adaloop.core.controller.stop_gate import at_matched_cost
from adaloop.core.plots.controller_paper import plot_controller_policies, plot_controller_signals


def test_crossfit_threshold_never_uses_scored_items():
    keys = pd.DataFrame({"benchmark": ["a"] * 8, "item_id": list(range(8)),
                         "top1_prob": [np.linspace(value, value + 0.2, 3) for value in np.linspace(0.1, 0.6, 8)]})
    correct = np.array([[0, 1, 1], [1, 1, 1], [0, 0, 1], [1, 0, 1],
                        [0, 1, 0], [1, 0, 0], [0, 0, 0], [1, 1, 0]], dtype=float)
    costs = np.tile([1.0, 2.0, 3.0], (8, 1))
    exits, fold = _crossfit_threshold_exits(keys, correct, costs, "top1_prob", seed=4, lam=0.25)
    changed = correct.copy()
    held = fold == 1
    changed[held] = 1.0 - changed[held]
    exits_changed, fold_changed = _crossfit_threshold_exits(keys, changed, costs, "top1_prob", seed=4, lam=0.25)
    assert np.array_equal(fold, fold_changed)
    assert np.array_equal(exits[held], exits_changed[held])


def test_policy_table_reports_fixed_policy_as_its_own_cost_baseline():
    keys = pd.DataFrame({"benchmark": ["a", "a", "b", "b"]})
    correct = np.array([[0, 1], [1, 1], [0, 0], [1, 1]], dtype=float)
    costs = np.array([[1, 2], [1, 2], [1, 2], [1, 2]], dtype=float)
    tables, _ = analysis._policy_tables(keys, correct, costs,
                                        {"seed": 0, "n_boot": 10, "confidence_features": []})
    fixed = tables[tables["policy"].str.startswith("fixed_R")]
    assert fixed["diff_matched_fixed"].isna().all()


def test_signal_auroc_bootstraps_and_suppresses_small_classes():
    scores = np.arange(30, dtype=float)
    labels = np.array([False] * 15 + [True] * 15)
    result = analysis._auroc_summary(scores, labels,
                                     {"n_boot": 100, "min_class_n": 10}, seed=3)
    assert result[0] == 1.0
    assert result[1] <= result[2]
    assert result[3:] == (15, 15)
    small = analysis._auroc_summary(scores[:12], np.array([False] * 10 + [True] * 2),
                                    {"n_boot": 100, "min_class_n": 10}, seed=3)
    assert np.isnan(small[0]) and np.isnan(small[1]) and np.isnan(small[2])
    assert small[3:] == (2, 10)


def test_matched_cost_scores_fixed_curve_without_extrapolation():
    scores = np.array([[0.0, 0.5], [1.0, 1.0]])
    costs = np.array([[1.0, 1.0], [2.0, 2.0]])
    matched = at_matched_cost(scores, costs, np.ones(2), 1.5)
    assert np.allclose(matched, [0.5, 0.75])
    assert at_matched_cost(scores, costs, np.ones(2), 2.1) is None


def test_pass_arrays_keep_item_and_pass_alignment():
    rows = pd.DataFrame([{"benchmark": task, "item_id": item, "k": 1.0, "R": r,
                          "rerun_id": 0, "split": "dev", "correct": item % 2, "flops_total": float(r)}
                         for task, item in (("a", 1), ("b", 2)) for r in (1, 2, 3)])
    keys, correct, costs = _pass_arrays(rows, 1.0)
    assert len(keys) == 2
    assert correct.shape == costs.shape == (2, 3)
    assert np.allclose(costs[0], [1.0, 2.0, 3.0])


def test_controller_tables_build_saved_row_policy_tables(tmp_path, monkeypatch):
    folder = tmp_path / "grid"
    folder.mkdir()
    grid = pd.DataFrame([{"benchmark": task, "item_id": item, "split": "dev", "k": 1.0, "R": r,
                          "rerun_id": 0, "model_variant": "base", "correct": float((item + r) % 2),
                          "flops_total": float(r * 1e9), "pred": str((item + r) % 2), "token_ids": [item + r],
                          "config_hash": "h"}
                         for task, item in (("a", 1), ("a", 2), ("b", 3), ("b", 4)) for r in (1, 2, 3)])
    grid.to_parquet(folder / "grid.parquet")
    feature_dir = folder / "features" / "base" / "h"
    feature_dir.mkdir(parents=True)
    for task, item in (("a", 1), ("a", 2), ("b", 3), ("b", 4)):
        torch.save({(1.0, r): {"h_last": torch.tensor([float(item), float(r)]),
                               "entropy": float(1.0 / r), "top1_prob": float(r / 3),
                               "kl_prev": float("nan") if r == 1 else float(1.0 / r)}
                    for r in (1, 2, 3)}, feature_dir / f"{task}_{item}.pt")
    monkeypatch.setattr(analysis, "result_path", lambda name, root: folder)
    tables = analysis.controller_tables({"result_name": "grid", "split": "dev", "ks": [1.0], "R_values": [1, 2, 3],
                                          "confidence_features": ["entropy", "top1_prob", "kl_prev"],
                                          "n_boot": 20, "seed": 0,
                                          "policy_result": "missing"}, tmp_path)
    assert {"policies_matched", "per_task", "signals_auroc", "headroom", "exit_best_share"} == set(tables)
    assert {"fixed_R1", "fixed_R2", "fixed_R3", "repeat_string", "repeat_token", "oracle",
            "threshold_entropy", "threshold_top1_prob", "threshold_kl_prev"}.issubset(
        set(tables["policies_matched"]["policy"]))
    assert "h_last" in set(tables["signals_auroc"]["feature"])
    assert {"n_pos", "n_neg", "auroc_low", "auroc_high"}.issubset(tables["signals_auroc"].columns)


def test_controller_plots_accept_analysis_tables():
    policies = pd.DataFrame({"k": [1.0, 1.0], "policy": ["fixed_R1", "oracle"],
                             "mean_gflops": [1.0, 2.0], "accuracy": [50.0, 75.0]})
    signals = pd.DataFrame({"k": [1.0, 1.0], "task": ["pooled", "pooled"],
                            "feature": ["h_last", "entropy"],
                            "target": ["correct_now", "later_fix"], "auroc": [0.7, 0.6]})
    assert plot_controller_policies(policies).axes
    assert plot_controller_signals(signals).axes


def test_controller_analysis_notebook_is_valid_empty_nbformat():
    path = Path(__file__).parents[2] / "notebooks/03_training_adaptor/01_stop_or_loop.ipynb"
    notebook = json.loads(path.read_text())
    assert notebook["nbformat"] == 4
    assert all(not cell.get("outputs") for cell in notebook["cells"] if cell["cell_type"] == "code")
