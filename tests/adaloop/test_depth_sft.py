"""CPU checks for the variable-depth loss and its detached regression term."""
from types import SimpleNamespace

import pytest
import pandas as pd
import torch

from adaloop.analysis.depth_sft import depth_accuracy_table, depth_transition_table
from adaloop.core.train import depth_sft
from adaloop.core.eval.actions import format_action
from adaloop.core.eval.targets import best_target, item_score
from adaloop.schemas.items import Item
from adaloop.orchestration.depth_sft import check_eval_splits, is_better_checkpoint, validation_scores
from scripts import depth_sft as depth_sft_script


def test_best_target_grader_matches() -> None:
    """Choose the best candidate, with normalized frequency breaking ties."""
    def item(benchmark, answers, meta=None):
        return Item("1", benchmark, "dev", "image", None, "question", tuple(answers), meta=meta or {})

    graders = ["exact", "mc"]
    text = item("textvqa", ["red"] + ["blue"] * 5 + ["green"] * 4)
    assert best_target(text, graders) == ("blue", 1.0)
    assert best_target(item("gqa", ["yes"]), graders) == ("yes", 1.0)
    tied = item("textvqa", ["red"] * 4 + ["blue"] * 6)
    assert best_target(tied, graders) == ("blue", 1.0)
    first = item("textvqa", ["red"] * 5 + ["blue"] * 5)
    assert best_target(first, graders) == ("red", 1.0)
    choice = item("choice", ["B", "blue"], {"grader": "mc", "choices": ["red", "blue"]})
    assert best_target(choice, graders) == ("B", 1.0)
    assert best_target(item("choice", [], {"grader": "judge"}), graders) is None


def test_action_item_score() -> None:
    """Android actions use the recorded action and target box."""
    action = {"action_type": "click", "x": 50, "y": 50}
    answer = format_action(action, 100, 100)
    item = Item("1", "androidcontrol", "sft_val", "image", None, "question", (answer,),
                meta={"grader": "action", "action": action, "box": [0.4, 0.4, 0.6, 0.6]})
    assert item_score(item, answer) == 1.0
    assert item_score(item, "long_press(500,500)") == 0.0
    assert best_target(item, ["action"]) == (answer, 1.0)


def test_schedule_and_epoch_budget() -> None:
    """Warmup and cosine reach their specified endpoints."""
    assert depth_sft.training_steps({"epochs": 3, "eff_batch": 16}, 20) == 4
    assert depth_sft.training_steps({"steps": 96}, 20) == 96
    assert depth_sft.lr_multiplier(0, 100, 20, "cosine", 0.1) == 0
    assert depth_sft.lr_multiplier(20, 100, 20, "cosine", 0.1) == 1
    assert depth_sft.lr_multiplier(100, 100, 20, "cosine", 0.1) == pytest.approx(0.1)
    assert depth_sft.lr_multiplier(100, 100, 0, "constant", 0.1) == 1


def test_validation_score_and_tie() -> None:
    """Macro score weights sources equally and a tie keeps the earlier checkpoint."""
    rows = [{"R": 1, "benchmark": "a", "correct": 1.0},
            {"R": 1, "benchmark": "a", "correct": 0.0},
            {"R": 1, "benchmark": "b", "correct": 1.0},
            {"R": 2, "benchmark": "a", "correct": 0.0},
            {"R": 2, "benchmark": "b", "correct": 1.0}]
    result = validation_scores(rows, 2)
    assert result["acc_1"] == pytest.approx(0.75)
    assert result["acc_2"] == pytest.approx(0.5)
    assert result["select_score"] == pytest.approx(0.625)
    assert is_better_checkpoint(0.625, None)
    assert not is_better_checkpoint(0.625, result)
    assert is_better_checkpoint(0.626, result)


def test_eval_split_guard() -> None:
    """Development and validation are permitted, test stays sealed."""
    def item(split):
        return Item("1", "gqa", split, "image", None, "question", ("yes",))
    check_eval_splits([item("dev"), item("sft_val")])
    with pytest.raises(ValueError, match="test"):
        check_eval_splits([item("test")])


def test_eval_accepts_upstream_test_but_not_project_test(monkeypatch: pytest.MonkeyPatch) -> None:
    """Upstream names do not change the sealed project-partition rule."""
    extra = {"extra_benchmarks": {"sizes": {"ctrl_train": 1, "dev": 1}, "sets": {
        "realworldqa": {"source_split": "test"}, "mathvision": {"source_split": "testmini"}}}}
    monkeypatch.setattr(depth_sft_script, "load_config", lambda path: extra)
    cfg = {"depth_sft": {"eval": {"heldout": {"realworldqa": 1, "mathvision": 1}}}}
    seen = []

    def load_extra(cfg, source, root):
        seen.append(source)
        return [Item(source, source, "dev", "image", None, "question", ("yes",))]

    api = SimpleNamespace(load_extra_train=load_extra)
    assert len(depth_sft_script.eval_items(api, cfg, "heldout")) == 2
    assert seen == ["realworldqa", "mathvision"]
    extra["extra_benchmarks"]["sets"]["mathvision"]["sizes"] = {"dev": 1, "test": 1}
    with pytest.raises(AssertionError, match="test partition"):
        depth_sft_script.eval_items(api, cfg, "heldout")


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
