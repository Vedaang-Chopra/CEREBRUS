"""CPU fixtures for the learned halting gate."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from adaloop.core.controller.halting import HaltGate, calibrate_tau, exit_distribution, halting_losses, policy_tables
from adaloop.core.model.hooks import record_pass_states


def test_uniform_gate_initialization():
    gate = HaltGate(4, 5)
    h = torch.randn(3, 4)
    p = torch.stack([gate(h, r) for r in range(1, 5)], dim=1)
    assert torch.equal(gate.weight, torch.zeros_like(gate.weight))
    assert torch.allclose(exit_distribution(p), torch.full((3, 5), 0.2), atol=1e-6)


def test_exit_distribution():
    p = torch.tensor([[1., 0., 0., 0.], [0.2, 0.3, 0.4, 0.5]])
    q = exit_distribution(p)
    assert torch.allclose(q.sum(dim=1), torch.ones(2))
    assert torch.equal(q[0], torch.tensor([1., 0., 0., 0., 0.]))


@pytest.mark.parametrize("lam, expected", [(0., 5), (10., 1)])
def test_gate_loss_gradient(lam, expected):
    gate = HaltGate(4, 5)
    h = torch.ones(1, 4)
    ce = torch.tensor([[4., 3., 2., 1., 0.]], requires_grad=True)
    cost = torch.arange(1, 6) / 5
    prior = torch.full((5,), 0.2)
    p = torch.stack([gate(h, r) for r in range(1, 5)], dim=1)
    q = exit_distribution(p)
    halting_losses(q, ce, cost, lam, 0., prior)["gate"].backward()
    assert ce.grad is None
    with torch.no_grad():
        gate.bias -= 0.01 * gate.bias.grad
        gate.weight -= 0.01 * gate.weight.grad
    after = exit_distribution(torch.stack([gate(h, r) for r in range(1, 5)], dim=1))
    assert after[0, expected - 1] > q[0, expected - 1]


def test_policy_tables_and_tie():
    p = np.array([[0.8], [0.1], [0.8], [0.1]])
    correct = np.array([[1., 0.], [0., 1.], [0., 1.], [1., 0.]])
    cost = np.array([0.5, 1.0])
    table = policy_tables(p, correct, cost, [0.5]).set_index("policy")
    assert table.loc["threshold", "accuracy"] == 0.5
    assert table.loc["threshold", "cost"] == 0.75
    assert table.loc["probabilistic", "accuracy"] == pytest.approx(0.5)
    assert table.loc["probabilistic", "cost"] == pytest.approx(0.775)
    assert table.loc["fixed_R1", "accuracy"] == 0.5
    assert table.loc["fixed_R2", "accuracy"] == 0.5
    assert table.loc["oracle", "accuracy"] == 1.0
    assert table.loc["oracle", "cost"] == 0.75
    assert calibrate_tau(p, correct, cost, 0., [0.2, 0.3]) == 0.3


def test_record_pass_states_position():
    layer = nn.Identity()
    language = SimpleNamespace(layers=[layer], config=SimpleNamespace(loop_layer_index_end=1))
    vlm = SimpleNamespace(model=SimpleNamespace(model=SimpleNamespace(language_model=language)))
    output = torch.arange(12).reshape(1, 3, 4)
    with record_pass_states(vlm) as default:
        layer(output)
    with record_pass_states(vlm, position=1) as chosen:
        layer(output)
    assert torch.equal(default[0], output[0, -1].float())
    assert torch.equal(chosen[0], output[0, 1].float())
