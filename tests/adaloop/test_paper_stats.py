import numpy as np
import pandas as pd

from adaloop.analysis.stats import accuracy_table, paired_reference_table, rerun_noise
from adaloop.analysis.loop_depth import transition_table
from adaloop.analysis.kr_grid import recovery_table
from adaloop.analysis.retention import retention_table


def test_accuracy_table_has_dataset_and_macro_rows():
    rows = pd.DataFrame({"dataset": ["a", "a", "b", "b"], "item_id": ["1", "2", "1", "2"],
                         "correct": [1, 0, 1, 1]})
    result = accuracy_table(rows, n_boot=100, seed=7).set_index("dataset")
    assert result.loc["a", "accuracy"] == 0.5
    assert result.loc["macro", "accuracy"] == 0.75
    assert result.loc["macro", "ci_low"] <= result.loc["macro", "ci_high"]


def test_headline_table_includes_core_qafe_and_controller_rows():
    from adaloop.analysis.stats import paper_headline_table

    rows = pd.DataFrame({"dataset": ["a"] * 4, "item_id": ["1", "2", "1", "2"],
                         "method": ["none", "none", "lowres", "lowres"], "k": [1, 1, .5, .5],
                         "R": [3, 3, 3, 3], "correct": [1, 0, 1, 1],
                         "flops_vit": [100, 100, 50, 50], "flops_total": [200, 200, 150, 150],
                         "split": ["dev"] * 4})
    qafe = pd.DataFrame({"dataset": ["a", "a"], "item_id": ["1", "2"], "condition": ["q", "q"],
                         "matched": [True, True], "correct": [1, 1], "flops_vit": [70, 70],
                         "flops_total": [120, 120]})
    controller = pd.DataFrame({"policy": ["best"], "accuracy": [75.], "accuracy_low": [50.],
                               "accuracy_high": [100.], "mean_gflops": [0.2]})
    result = paper_headline_table(rows, {"method": "none", "k": 1, "R": 3}, 50, 7, qafe, controller)
    assert {"baseline_k1_R3", "best_fixed", "lowres_best", "qafe_best", "controller_best"} <= set(result["result"])


def test_paired_reference_emits_holm_adjusted_p():
    rows = pd.DataFrame({"dataset": ["a"] * 4, "item_id": ["1", "2", "1", "2"],
                         "method": ["base", "base", "small", "small"], "k": [1, 1, .5, .5],
                         "R": [3, 3, 3, 3], "correct": [1, 0, 1, 1]})
    result = paired_reference_table(rows, {"method": "base", "k": 1, "R": 3}, 100, 11)
    assert len(result) == 1
    assert result.loc[0, "diff"] == 0.5
    assert 0 <= result.loc[0, "p_holm"] <= 1


def test_rerun_noise_reports_flips_separately():
    rows = pd.DataFrame({"dataset": ["a"] * 6, "item_id": ["1", "2", "3", "1", "2", "3"],
                         "method": ["none"] * 6, "k": [1.0] * 6, "R": [1] * 6,
                         "rerun_id": [0, 0, 0, 1, 1, 2], "pred": ["yes", "no", "x", "no", "no", "x"],
                         "correct": [1, 0, 1, 0, 0, 1]})
    result = rerun_noise(rows)
    assert result.loc[0, "n"] == 2
    assert result.loc[0, "flip_rate"] == 0.5
    assert result.loc[0, "correct_flip"] == 0.5
    assert result.loc[0, "abs_delta_accuracy"] == 0.5


def test_transition_counts_cover_all_four_outcomes():
    rows = pd.DataFrame({"dataset": ["a"] * 4, "item_id": ["1", "2", "3", "4"],
                         "R": [1, 1, 1, 1], "correct": [1, 0, 1, 0]})
    later = pd.DataFrame({"dataset": ["a"] * 4, "item_id": ["1", "2", "3", "4"],
                          "R": [2, 2, 2, 2], "correct": [1, 1, 0, 0]})
    counts = transition_table(pd.concat([rows, later], ignore_index=True), pairs=[(1, 2)]).iloc[0]
    assert [counts[key] for key in ("right_right", "wrong_right", "right_wrong", "wrong_wrong")] == [1, 1, 1, 1]


def test_recovery_share_is_fraction_of_items_losing_to_compression():
    rows = pd.DataFrame({"dataset": ["a"] * 6, "method": ["m"] * 6, "item_id": ["1", "2", "3"] * 2,
                         "k": [0.5] * 3 + [1.0] * 3, "R": [1, 1, 1, 1, 1, 1],
                         "correct": [0, 0, 1, 0, 1, 1]})
    rows = pd.concat([rows, pd.DataFrame({"dataset": ["a"] * 3, "method": ["m"] * 3, "item_id": ["1", "2", "3"],
                                        "k": [0.5] * 3, "R": [2] * 3, "correct": [0, 1, 1]})])
    result = recovery_table(rows)
    assert result.loc[0, "n_loss"] == 1
    assert result.loc[0, "recovery_share"] == 1


def test_retention_has_no_verdict_when_margin_is_unset():
    rows = pd.DataFrame({"dataset": ["a", "a"], "item_id": ["1", "1"], "method": ["none", "lowres"],
                         "k": [1.0, 0.5], "R": [3, 3], "correct": [1, 1],
                         "flops_vit": [100, 50], "flops_total": [200, 150]})
    result = retention_table(rows, {"retention": {"margin": None, "mode": None, "use_ci_bound": None}}, 50, 1)
    assert "verdict" not in result.columns


def _paper_fixture():
    records = []
    for item, scores in (("1", (1, 1, 1, 1, 1)), ("2", (1, 1, 1, 1, 1)),
                         ("3", (1, 1, 1, 1, 1)), ("4", (1, 1, 1, 1, 1))):
        for R, correct in enumerate(scores, start=1):
            records.append({"dataset": "a", "capability": "reasoning", "item_id": item,
                            "method": "none", "k": 1.0, "R": R, "correct": correct,
                            "n_vis": 100, "flops_vit": 1000, "flops_total": 1000 * R,
                            "latency_s": 0.1 * R, "rerun_id": 0})
    for item, scores in (("1", (1, 1, 1, 1, 1)), ("2", (0, 0, 1, 1, 1)),
                         ("3", (0, 0, 0, 1, 1)), ("4", (0, 0, 0, 0, 1))):
        for R, correct in enumerate(scores, start=1):
            records.append({"dataset": "a", "capability": "reasoning", "item_id": item,
                            "method": "lowres", "k": 0.5, "R": R, "correct": correct,
                            "n_vis": 50, "flops_vit": 500, "flops_total": 500 * R,
                            "latency_s": 0.08 * R, "rerun_id": 0})
    return pd.DataFrame(records)


def test_loop_depth_analysis_functions():
    from adaloop.analysis.loop_depth import accuracy_by_r, best_r_comparison, loop_gain_table, transition_to_best

    rows = _paper_fixture()
    summary = accuracy_by_r(rows, 30, 2)
    assert len(summary) == 10
    assert {"gflops_vit", "gflops_total", "latency_s"}.issubset(summary.columns)
    gains = loop_gain_table(rows, 30, 2)
    assert set(gains["from_R"]) == {1, 3}
    assert not best_r_comparison(rows, 2).empty
    assert transition_to_best(rows)["n"].eq(4).all()


def test_best_r_noise_oracle_uses_single_rerun_pair():
    from adaloop.analysis.loop_depth import best_r_comparison

    rows = _paper_fixture()
    reruns = rows[rows["method"] == "none"].assign(rerun_id=1)
    result = best_r_comparison(pd.concat([rows[rows["method"] == "none"], reruns]), 2)
    assert result["noise_oracle_gain"].notna().all()


def test_best_r_noise_oracle_uses_first_32_complete_reruns():
    from adaloop.analysis.loop_depth import best_r_comparison

    records = []
    for item in range(128):
        for R in range(1, 6):
            correct = int((item + R) % 5 == 0)
            records.append({"dataset": "fixture", "item_id": str(item), "method": "none", "k": 1.0,
                            "R": R, "correct": correct, "rerun_id": 0})
            if item < 32:
                records.append({"dataset": "fixture", "item_id": str(item), "method": "none", "k": 1.0,
                                "R": R, "correct": int((item + R + 1) % 5 == 0), "rerun_id": 1})
    result = best_r_comparison(pd.DataFrame(records), 2).iloc[0]
    assert result["n_noise"] == 32
    assert np.isfinite(result["noise_oracle_gain"])
    assert np.isfinite(result["noise_corrected_oracle_gain"])


def test_compression_analysis_functions():
    from adaloop.analysis.compression import capability_sensitivity, compression_table, interpretation_note, matched_cost_summary

    rows = _paper_fixture()
    table = compression_table(rows)
    assert len(table) == 10
    assert capability_sensitivity(rows)["drop_vs_full"].notna().all()
    assert not matched_cost_summary(rows, "flops_total").empty
    assert "Only lowres" in interpretation_note()


def test_kr_grid_analysis_functions():
    from adaloop.analysis.kr_grid import (allocation_headroom_table, best_r_by_k, equal_compute_table,
                                          kr_accuracy, oracle_headroom, recovery_table)

    rows = _paper_fixture()
    assert len(kr_accuracy(rows)) == 10
    assert recovery_table(rows).iloc[0]["recovery_share"] == 1
    assert not best_r_by_k(rows).empty
    assert not equal_compute_table(rows, [1500, 5000]).empty
    values = np.array([[1., 0.], [0., 1.], [0., 0.]])
    costs = np.array([[1., 2.], [1., 2.], [1., 2.]])
    result = oracle_headroom(values, costs, values, costs, 2.)
    assert set(result) == {"oracle_gain", "noise_oracle", "headroom"}
    reruns = pd.concat([rows, rows.assign(rerun_id=1)], ignore_index=True)
    assert not allocation_headroom_table(reruns, [5000]).empty


def test_paper_plot_functions_accept_fixture_tables():
    import matplotlib
    matplotlib.use("Agg")
    from adaloop.core.plots.accuracy_vs_r import plot_accuracy_by_capability
    from adaloop.core.plots.compression import plot_compression_table
    from adaloop.core.plots.pareto_paper import plot_pareto_panels, plot_retention_scatter
    from adaloop.core.plots.grid_surface import plot_kr_heatmaps
    from adaloop.core.plots.transitions import plot_headroom_paper, plot_transitions

    assert plot_accuracy_by_capability(pd.DataFrame({"capability": ["reasoning"], "R": [1], "accuracy": [50.],
                                                      "ci_low": [40.], "ci_high": [60.]}))
    assert plot_compression_table(pd.DataFrame({"method": ["none", "lowres"], "k": [1., .5],
                                                 "accuracy": [80., 75.], "n_vis": [100, 50]}))
    assert plot_pareto_panels(pd.DataFrame({"method": ["none", "lowres"], "k": [1., .5], "accuracy": [80., 75.],
                                            "n_vis": [100, 50], "flops_vit": [1000, 500],
                                            "flops_total": [2000, 1000], "latency_s": [.2, .1]}))
    assert plot_kr_heatmaps(pd.DataFrame({"dataset": ["a", "a"], "k": [1., .5], "R": [1, 1],
                                           "accuracy": [80., 75.]}))
    assert plot_transitions(pd.DataFrame({"right_right": [1], "wrong_right": [1],
                                          "right_wrong": [1], "wrong_wrong": [1]}))
    assert plot_headroom_paper(pd.DataFrame({"dataset": ["a"], "flops_cap": [1.], "headroom": [.1]}))
    assert plot_retention_scatter(pd.DataFrame({"method": ["lowres"], "accuracy_diff": [-.02],
                                               "vision_flops_reduction": [.5]}))


def test_save_helpers_write_metadata_sidecars(tmp_path, monkeypatch):
    import json
    import matplotlib.pyplot as plt
    import adaloop.core.plots.save as save_module

    monkeypatch.setattr(save_module, "_out_dir", lambda kind, final: tmp_path / kind)
    meta = {"experiment": "fixture", "config": "fixture.yaml", "split": "dev", "n": 2}
    figure = plt.figure()
    save_module.save_figure(figure, "fixture_figure", meta=meta)
    save_module.save_table(pd.DataFrame({"accuracy": [1.]}), "fixture_table", meta=meta)
    assert json.loads((tmp_path / "figures" / "fixture_figure.meta.json").read_text()) == meta
    assert json.loads((tmp_path / "tables" / "fixture_table.meta.json").read_text()) == meta
    plt.close(figure)
