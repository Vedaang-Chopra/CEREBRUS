import numpy as np

from adaloop.core.controller.linear_adaptor import (
    fit_head, head_probs, pick_threshold, stop_labels, stop_metrics,
)


def test_stop_labels_choose_best_future_utility():
    correct = np.array([[0, 0, 0, 0, 0], [0, 0, 1, 0, 0]], dtype=float)
    cost = np.tile(np.arange(1, 6), (2, 1)).astype(float)
    assert stop_labels(correct, cost, 0.1)[0, 0] == 1
    labels = stop_labels(correct, cost, 0.0)
    assert labels[1].tolist() == [0, 0, 1, 1, 1]
    assert (labels[:, -1] == 1).all()


def test_fit_head_overfits_small_sample():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(32, 16)).astype(np.float32)
    x[:, 0] = np.linspace(-2, 2, len(x))
    y = (x[:, 0] > 0).astype(np.float32)
    weights = np.ones(len(x), dtype=np.float32)
    settings = {"seed": 0, "lr": 0.05, "weight_decay": 0.0, "epochs": 1500}
    model, mean, std, rows = fit_head(x, y, weights, x, y, weights, settings)
    p = head_probs(model, mean, std, x[:, None])[:, 0]
    assert rows[-1]["train_loss"] < 0.1
    assert np.mean((p >= 0.5) == y) == 1.0


def test_stop_metrics_hand_calculation():
    correct = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]], dtype=float)
    exits = np.array([0, 2, 1])
    result = stop_metrics(correct, exits)
    assert result["mean_passes"] == 2.0
    assert np.isclose(result["premature_stop"], 1 / 3)
    assert np.isclose(result["unneeded_loop"], 1 / 3)


def test_pick_threshold_prefers_best_exit():
    p = np.array([[0.9, 0.8, 0.2], [0.6, 0.7, 0.1]])
    weights = np.ones(2)
    later = np.tile([0.0, 0.0, 1.0], (2, 1))
    early = np.tile([1.0, 0.0, 0.0], (2, 1))
    assert np.isinf(pick_threshold(p, later, weights))
    assert np.isfinite(pick_threshold(p, early, weights))
