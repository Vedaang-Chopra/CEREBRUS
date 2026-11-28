"""Pure CPU pieces of the grounding analysis on hand-made inputs: sinks, AIR / lift, stop rule, needs-loop."""
import numpy as np
import pandas as pd
import torch

from adaloop.core.controller.grounding_stop import cross_fit_stops, fit_threshold, fixed_mix, stop_passes
from adaloop.core.eval.cluster_boot import cluster_bootstrap
from adaloop.core.inspect.grounding import region_scores, sink_positions
from adaloop.orchestration.grounding_trends import needs_loop


def test_sink_positions_keep_what_is_high_in_most_other_maps():
    maps = torch.full((4, 10), 0.01)
    maps[:, 0] = 1.0   # high in every map
    maps[0, 5] = 1.0   # high in one map only
    assert sink_positions(maps, mult=3.0, item_frac=0.5).nonzero().flatten().tolist() == [0]


def test_air_and_lift_with_and_without_sinks():
    attn = torch.tensor([6.0, 2.0, 1.0, 1.0])
    gold = torch.tensor([False, True, False, False])
    air, lift = region_scores(attn, gold)
    assert np.isclose(air, 0.2) and np.isclose(lift, 0.8)
    sinks = torch.tensor([True, False, False, False])
    air, lift = region_scores(attn, gold, sinks)
    assert np.isclose(air, 0.5) and np.isclose(lift, 1.5)


def test_air_is_undefined_when_the_region_is_all_sinks():
    both = torch.tensor([True, False])
    assert np.isnan(region_scores(torch.tensor([1.0, 1.0]), both, both)).all()


def test_stop_at_first_pass_over_the_threshold_else_last():
    values = np.array([[0.1, 0.9, 0.2], [0.9, 0.1, 0.1], [0.1, 0.1, 0.1], [np.nan, np.nan, 0.9]])
    assert stop_passes(values, 0.5).tolist() == [2, 1, 3, 3]
    assert stop_passes(values, fit_threshold(values, 1.0)).mean() == stop_passes(values, -np.inf).mean()


def test_cross_fit_never_uses_the_held_out_cluster():
    values = np.array([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [4.0, 0.0]])
    clusters = np.array(["a", "a", "b", "c"])
    before = cross_fit_stops(values, clusters, 1.5)
    changed = values.copy()
    changed[3, 0] = 100.0  # only cluster c's own value: its threshold must not move
    after = cross_fit_stops(changed, clusters, 1.5)
    assert before[3] == after[3] == 1


def test_fixed_mix_costs_the_same_mean_passes():
    correct = np.array([[0.0, 1.0, 1.0]])
    assert fixed_mix(correct, 1.25)[0] == 0.25
    assert fixed_mix(correct, 3.0)[0] == 1.0


def test_needs_loop_is_wrong_then_right():
    correct = pd.DataFrame([[0, 0, 1], [1, 0, 0], [1, 1, 1], [0, 0, 0], [1, 0, 1]])
    assert needs_loop(correct).tolist() == [True, False, False, False, True]


def test_cluster_bootstrap_resamples_whole_clusters():
    values = np.array([0.0, 0.0, 1.0, 1.0])
    seen = set()
    cluster_bootstrap(lambda i: seen.add(round(values[i].mean(), 2)) or 0.0, np.array(["t"] * 4),
                      np.array(["a", "a", "b", "b"]), n_boot=50, seed=0)
    assert seen <= {0.0, 0.5, 1.0}
