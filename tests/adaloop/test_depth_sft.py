"""CPU checks for the variable-depth loss and its detached regression term."""
from types import SimpleNamespace

import pytest
import pandas as pd
import torch

from adaloop.analysis.depth_sft import depth_accuracy_table, depth_transition_table, training_cost_table
from adaloop.core.cost.flops import flops_prefill
from adaloop.core.train import depth_sft
from adaloop.core.eval.actions import format_action
from adaloop.core.eval.targets import best_target, item_score
from adaloop.schemas.items import Item
from adaloop.orchestration.depth_sft import average_sample_metrics, check_eval_splits, is_better_checkpoint, validation_scores
from adaloop.schemas.cost import CostParams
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
    assert depth_sft.depth_weights("single:3", 5) == [0, 0, 1, 0, 0]
    for variant in ("single:0", "single:6", "single:x"):
        with pytest.raises(ValueError):
            depth_sft.depth_weights(variant, 5)


def test_standard_backward_runs_only_depth_three(monkeypatch: pytest.MonkeyPatch) -> None:
    """Standard supervision runs one forward/backward and forbids regression."""
    parameter = torch.tensor(2.0, requires_grad=True)
    calls = []

    def fake_nll(vlm, inputs, ids, r):
        calls.append(r)
        return parameter * r

    monkeypatch.setattr(depth_sft, "depth_nll", fake_nll)
    weights = depth_sft.depth_weights("single:3", 5)
    result = depth_sft.sample_backward(None, {}, torch.tensor([0]), weights, 0.0, 5, 1.0)
    assert calls == [3]
    assert set(result) == {"nll_3", "regress", "loss"}
    assert parameter.grad.item() == pytest.approx(3.0)
    with pytest.raises(ValueError, match="single-depth"):
        depth_sft.sample_backward(None, {}, torch.tensor([0]), weights, 0.5, 5, 1.0)


def test_training_flops_ratio() -> None:
    """Standard cost is the R3 forward cost over the sum of all depths."""
    params = CostParams(1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, (4, 4, 4),
                        (None, None, None), (4, 4, 4), 1, 4, 1)
    standard = depth_sft.train_flops(params, 20, [3], 3.0)
    uniform = depth_sft.train_flops(params, 20, range(1, 6), 3.0)
    assert standard < uniform
    assert standard / uniform == pytest.approx(flops_prefill(params, 20, 3) /
                                                sum(flops_prefill(params, 20, r) for r in range(1, 6)))


def test_average_missing_nll() -> None:
    """Only recorded depths contribute to their averages."""
    result = average_sample_metrics([{"loss": 1.0, "nll_3": 2.0}, {"loss": 3.0, "nll_3": 4.0, "nll_1": 5.0}])
    assert result == {"loss": 2.0, "nll_3": 3.0, "nll_1": 5.0}


def test_training_cost_table(tmp_path) -> None:
    """Summaries count saved samples, tokens, FLOPs and validation time."""
    import json

    for variant, flops in (("standard", 100), ("uniform", 500)):
        path = tmp_path / variant
        path.mkdir()
        (path / "run.json").write_text(json.dumps({"variant": variant}))
        (path / "history.jsonl").write_text(json.dumps({"samples": 2, "train_tokens": 20,
                                                        "train_flops": flops, "step_s": 30}) + "\n")
        (path / "val_history.jsonl").write_text(json.dumps({"wall_s": 6}) + "\n")
    table = training_cost_table([tmp_path / "standard", tmp_path / "uniform"]).set_index("variant")
    assert table.loc["uniform", "flops_ratio_vs_standard"] == 5
    assert table.loc["standard", "samples"] == 2
    assert table.loc["standard", "train_tokens"] == 20
    assert table.loc["standard", "wall_hours"] == pytest.approx(0.01)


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
                    for model in ("base", "standard", "uniform", "progressive"):
                        correct = ([0, 1, 1, 0] if r == 1 else [1, 0, 1, 0])[item]
                        rows.append({"dataset": task, "item_id": str(item), "R": r, "rerun_id": rerun,
                                     "model_variant": model, "correct": correct, "k": 1.0})
    frame = pd.DataFrame(rows)
    accuracy = depth_accuracy_table(frame, 100, 0)
    selected = accuracy[(accuracy.dataset == "gqa") & (accuracy.model_variant == "uniform") & (accuracy.R == 1)].iloc[0]
    assert selected.accuracy == pytest.approx(0.5)
    assert selected.diff_base == pytest.approx(0.0)
    assert selected.diff_standard == pytest.approx(0.0)
    assert selected.standard_ci_low == pytest.approx(0.0)
    assert selected.standard_ci_high == pytest.approx(0.0)
    assert selected.n_paired_standard == 4
    transitions = depth_transition_table(frame)
    selected = transitions[(transitions.dataset == "gqa") & (transitions.model_variant == "base")
                           & (transitions.R_from == 1)].iloc[0]
    assert selected.wrong_right == 1
    assert selected.right_wrong == 1
    assert selected.wrong_right_rate == pytest.approx(0.25)
