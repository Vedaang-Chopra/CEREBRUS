"""CPU checks for the variable-depth loss and its detached regression term."""
import pytest
import pandas as pd
import torch

from adaloop.analysis.depth_sft import depth_accuracy_table, depth_transition_table
from adaloop.core.train import depth_sft


def test_depth_weights() -> None:
    """Uniform and linear depth weights sum to one."""
    assert sum(depth_sft.depth_weights("uniform", 5)) == pytest.approx(1)
    linear = depth_sft.depth_weights("linear", 5)
    assert sum(linear) == pytest.approx(1)
    assert linear == pytest.approx([r / 15 for r in range(1, 6)])


def test_sample_backward_detaches_previous_depth(monkeypatch: pytest.MonkeyPatch) -> None:
    """Regression gradients only flow through the current depth."""
    parameter = torch.tensor(2.0, requires_grad=True)
    monkeypatch.setattr(depth_sft, "depth_nll", lambda vlm, inputs, ids, r: parameter * r)
    result = depth_sft.sample_backward(None, {}, torch.tensor([0]), [0.0, 0.0], 1.0, 2, 1.0)
    assert result["regress"] == pytest.approx(2.0)
    assert parameter.grad.item() == pytest.approx(2.0)


def test_sample_backward_uniform_gradient(monkeypatch: pytest.MonkeyPatch) -> None:
    """Uniform supervision matches the gradient of the mean NLL."""
    parameter = torch.tensor(2.0, requires_grad=True)
    monkeypatch.setattr(depth_sft, "depth_nll", lambda vlm, inputs, ids, r: parameter * r)
    depth_sft.sample_backward(None, {}, torch.tensor([0]), depth_sft.depth_weights("uniform", 5), 0.0, 5, 1.0)
    assert parameter.grad.item() == pytest.approx(3.0)


def test_analysis_fixture() -> None:
    """Two tasks have one wrong-to-right and one right-to-wrong transition."""
    rows = []
    for task in ("gqa", "textvqa"):
        for item in range(4):
            for r in range(1, 6):
                for rerun in (0, 1):
                    for model in ("base", "uniform"):
                        correct = ([0, 1, 1, 0] if r == 1 else [1, 0, 1, 0])[item]
                        rows.append({"dataset": task, "item_id": str(item), "R": r, "rerun_id": rerun,
                                     "model_variant": model, "correct": correct, "k": 1.0})
    frame = pd.DataFrame(rows)
    accuracy = depth_accuracy_table(frame, 100, 0)
    selected = accuracy[(accuracy.dataset == "gqa") & (accuracy.model_variant == "uniform") & (accuracy.R == 1)].iloc[0]
    assert selected.accuracy == pytest.approx(0.5)
    assert selected.diff_base == pytest.approx(0.0)
    transitions = depth_transition_table(frame)
    selected = transitions[(transitions.dataset == "gqa") & (transitions.model_variant == "base")
                           & (transitions.R_from == 1)].iloc[0]
    assert selected.wrong_right == 1
    assert selected.right_wrong == 1
    assert selected.wrong_right_rate == pytest.approx(0.25)
