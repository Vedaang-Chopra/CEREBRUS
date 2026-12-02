"""Fixture-only checks for the depth-SFT mixture."""
import json
from copy import deepcopy
from unittest.mock import MagicMock

import pytest
from PIL import Image

from adaloop.core.eval.targets import item_score
from adaloop.data import sft_mix
from adaloop.orchestration import inputs
from adaloop.schemas.items import Item
from scripts.build_depth_sft_mix import smoke_config


def item(source: str, index: int, kind: str, *, bad: bool = False) -> Item:
    """Make a small source row with repeated image or episode groups."""
    meta = {"grader": "exact", "choices": None}
    if kind == "episode":
        meta.update(episode_id=str(index // 2), image_path="screen.png")
    return Item(item_id=str(index), benchmark=source, split="lora_train" if kind == "main" else "sft_train",
                image_id=str(index // 2) if kind in ("main", "extra", "episode") else "",
                image=None, question=f"q{index}", answers=("bad" if bad else "ok",), meta=meta)


def settings(kind: str, train: int = 3, val: int = 2, dev: int = 2) -> tuple[dict, dict]:
    """Make the selection config and its one source specification."""
    spec = {"group": "fixture", "kind": kind, "origin": "lora_train" if kind == "main" else "full_pool",
            "train": train, "val": val, "dev": dev}
    cfg = {"depth_sft": {"scored_graders": ["exact"], "min_target_score": 1.0},
           "sft_mix": {"seed": 17, "sources": {"fixture": spec}}}
    return cfg, spec


@pytest.mark.parametrize("kind", ["main", "extra", "text", "episode"])
def test_disjoint_deterministic_counts(kind, monkeypatch) -> None:
    cfg, spec = settings(kind)
    items = [item("fixture", i, kind) for i in range(30)]
    monkeypatch.setattr(sft_mix, "best_target", lambda entry, graders: (entry.answers[0], 1.0))
    first, dropped = sft_mix.select_source(items, "fixture", spec, cfg, set())
    second, _ = sft_mix.select_source(items, "fixture", spec, cfg, set())
    assert first == second and not dropped
    assert [len(first[name]) for name in sft_mix.SPLITS] == [3, 2, 2]
    def group(row):
        if kind in ("main", "extra"):
            return row["image_id"]
        if kind == "episode":
            return row["meta"]["episode_id"]
        return row["item_id"]
    groups = [{group(row) for row in first[name]} for name in sft_mix.SPLITS]
    assert all(groups[i].isdisjoint(groups[j]) for i in range(3) for j in range(i + 1, 3))
    changed = deepcopy(cfg)
    changed["sft_mix"]["seed"] = 19
    other, _ = sft_mix.select_source(items, "fixture", spec, changed, set())
    assert first != other


def test_drop_replace_and_shortfall(monkeypatch) -> None:
    cfg, spec = settings("text", train=3, val=1, dev=0)
    items = [item("fixture", i, "text", bad=i == 0) for i in range(7)]
    monkeypatch.setattr(sft_mix, "best_target", lambda entry, graders: (entry.answers[0], 0.5 if entry.answers[0] == "bad" else 1.0))
    selected, dropped = sft_mix.select_source(items, "fixture", spec, cfg, set())
    assert dropped == {"low_score": 1}
    assert len(selected["sft_train"]) == 3 and len(selected["sft_val"]) == 1
    assert all(row["target_score"] == 1 for rows in selected.values() for row in rows)
    with pytest.raises(ValueError, match="shortfall") as error:
        sft_mix.select_source(items[:3], "fixture", spec, cfg, set())
    assert "'sft_train': 1" in str(error.value) and "'sft_val': 1" in str(error.value)


def test_builder_loader_and_resume(tmp_path, monkeypatch) -> None:
    cfg, spec = settings("text", train=3, val=2, dev=1)
    cfg["sft_mix"].update(out_dir="mix", extra_config="extra.yaml", data_config="data.yaml",
                          prompts={"text_system": "text system"})
    monkeypatch.setattr(sft_mix, "load_config", lambda path: {"sources": {"fixture": {"split": "train"}}}
                        if path.name == "data.yaml" else {})
    monkeypatch.setattr(sft_mix, "eval_ids", lambda cfg, root: {("fixture", "0")})
    monkeypatch.setattr(sft_mix, "source_items", lambda cfg, root, source, spec:
                        [item(source, i, "text") for i in range(15)])
    monkeypatch.setattr(sft_mix, "best_target", lambda entry, graders: (entry.answers[0], 1.0))
    meta = sft_mix.build_mix(cfg, tmp_path)
    assert meta["counts"]["fixture"] == {"sft_train": 3, "sft_val": 2, "sft_dev": 1}
    assert meta["upstream_splits"]["fixture"] == "train" and meta["dropped"]["fixture"]["held_out"] == 1
    rows = sft_mix._read_rows(tmp_path / "mix" / "sft_val.jsonl")
    loaded = sft_mix.load_mix(cfg, tmp_path, "sft_val")
    assert [entry.item_id for entry in loaded] == [row["item_id"] for row in rows]
    assert all(entry.split == "sft_val" and entry.image is None and entry.meta["system"] == "text system"
               for entry in loaded)
    assert sft_mix.build_mix(cfg, tmp_path) == meta
    with pytest.raises(ValueError, match="unknown mixture"):
        sft_mix.load_mix(cfg, tmp_path, "test")


def test_main_images_are_lazy_and_split_is_checked(tmp_path, monkeypatch) -> None:
    from functools import partial
    from adaloop.schemas.items import LazyItem

    cfg, spec = settings("main", train=1, val=0, dev=0)
    cfg["sft_mix"]["out_dir"] = "mix"
    folder = tmp_path / "mix"
    folder.mkdir()
    row = {"source": "fixture", "group": "fixture", "benchmark": "fixture", "item_id": "1",
           "image_id": "image", "question": "q", "answers": ["a"], "question_type": "",
           "grader": None, "choices": None, "meta": {}}
    (folder / "sft_train.jsonl").write_text(json.dumps(row) + "\n")
    calls = []
    def image():
        calls.append(True)
        return Image.new("RGB", (1, 1))
    def loader(cfg, split, root, lazy):
        assert split == "lora_train" and lazy
        return [LazyItem(item_id="1", benchmark="fixture", split=split, image_id="image",
                         image=partial(image), question="q", answers=("a",))]
    monkeypatch.setitem(sft_mix.LOADERS, "fixture", loader)
    loaded = sft_mix.load_mix(cfg, tmp_path, "sft_train")
    assert loaded[0].split == "sft_train" and not calls
    assert loaded[0].image.size == (1, 1) and len(calls) == 1
    spec["origin"] = "test"
    with pytest.raises(AssertionError, match="sealed"):
        sft_mix.load_mix(cfg, tmp_path, "sft_train")


def test_extra_test_partition_forbidden() -> None:
    extra = {"extra_benchmarks": {"sizes": {"ctrl_train": 1, "dev": 1},
                                   "sets": {"chartqa": {"source_split": "test"}}}}
    sft_mix._assert_extra_splits(extra, "chartqa", {"origin": "ctrl_train"})
    extra["extra_benchmarks"]["sizes"]["test"] = 1
    with pytest.raises(AssertionError, match="sealed"):
        sft_mix._assert_extra_splits(extra, "chartqa", {"origin": "ctrl_train"})


def test_eval_ids_includes_test_without_loading_examples(tmp_path, monkeypatch) -> None:
    (tmp_path / "main.json").touch()
    (tmp_path / "extra.json").touch()
    configs = {
        "sets.yaml": {"main_config": "main.yaml", "extra_config": "extra.yaml"},
        "main.yaml": {"benchmarks": {"gqa": {"manifest": "main.json"}}},
        "extra.yaml": {"extra_benchmarks": {"sets": {"chartqa": {"manifest": "extra.json"}}}},
    }
    monkeypatch.setattr(sft_mix, "load_config", lambda path: configs[path.name])
    monkeypatch.setattr(sft_mix, "load_manifest", lambda path: {"splits": {"dev": [path.stem], "test": ["held"]}})
    assert sft_mix.eval_ids({"sft_mix": {"sets_config": "sets.yaml"}}, tmp_path) == {
        ("gqa", "main"), ("gqa", "held"), ("chartqa", "extra"), ("chartqa", "held")}


def test_textvqa_uses_benchmark_scorer_after_load(tmp_path, monkeypatch) -> None:
    from functools import partial
    from adaloop.schemas.items import LazyItem

    cfg, spec = settings("main", train=1, val=0, dev=0)
    cfg["sft_mix"]["sources"] = {"textvqa": spec}
    cfg["sft_mix"]["out_dir"] = "mix"
    source = LazyItem(item_id="q", benchmark="textvqa", split="lora_train", image_id="im",
                      image=partial(Image.new, "RGB", (1, 1)), question="q",
                      answers=("red",) * 3 + ("blue",) * 7, meta={"grader": "exact"})
    selected, _ = sft_mix.select_source([source], "textvqa", spec, cfg, set())
    row = selected["sft_train"][0]
    assert row["grader"] is None and "grader" not in row["meta"]
    assert row["target"] == "blue" and row["target_score"] == 1.0
    folder = tmp_path / "mix"
    folder.mkdir()
    (folder / "sft_train.jsonl").write_text(json.dumps(row) + "\n")
    monkeypatch.setitem(sft_mix.LOADERS, "textvqa", lambda cfg, split, root, lazy: [source])
    loaded = sft_mix.load_mix(cfg, tmp_path, "sft_train")[0]
    assert "grader" not in loaded.meta
    assert item_score(loaded, "red") == pytest.approx(0.9)


def test_smoke_separate_directory() -> None:
    cfg, _ = settings("text")
    cfg["sft_mix"].update(out_dir="mix", smoke_out_dir="smoke", smoke_items=5)
    smoke = smoke_config(cfg)
    assert smoke["sft_mix"]["out_dir"] == "smoke" and cfg["sft_mix"]["out_dir"] == "mix"
    assert [smoke["sft_mix"]["sources"]["fixture"][key] for key in ("train", "val", "dev")] == [5, 5, 5]


def test_item_prompt_and_system_overrides(monkeypatch) -> None:
    cfg = {"prompts": {"system": "default system", "question_suffix": " suffix"},
           "res_px": 100, "reasoning_effort": "low"}
    entry = Item(item_id="1", benchmark="textvqa", split="dev", image_id="", image=None,
                 question="hELLO", answers=("a",))
    assert inputs.item_prompt(entry, cfg) == "Hello suffix"
    calls = []
    vlm = MagicMock()
    monkeypatch.setattr(inputs, "prepare_inputs", lambda *args, **kwargs: calls.append((args, kwargs)))
    inputs.item_inputs(vlm, entry, cfg)
    assert calls[-1][1]["system"] == "default system"
    entry.meta.update(prompt="Exact PROMPT", system="custom system")
    assert inputs.item_prompt(entry, cfg) == "Exact PROMPT"
    inputs.item_inputs(vlm, entry, cfg)
    assert calls[-1][0][1] == "Exact PROMPT" and calls[-1][1]["system"] == "custom system"


def test_android_history_uses_earlier_pool_steps(tmp_path, monkeypatch) -> None:
    prompts = {"system": "android system", "first_turn": "Task: {goal}\nWhat is the next action?"}
    monkeypatch.setattr(sft_mix, "load_config", lambda path: prompts)
    def step(index, episode, action):
        return Item(item_id=f"{episode}-{index}", benchmark="androidcontrol", split="sft_train",
                    image_id="screen", image=None, question="Open app", answers=("ok",),
                    meta={"episode_id": episode, "step": index, "action": action, "size": [100, 200],
                          "grader": "exact", "choices": None, "image_path": "screen.png"})
    first = step(1, "a", {"action_type": "open_app", "app_name": "WinZip"})
    second = step(2, "a", {"action_type": "click", "x": 50, "y": 100})
    third = step(3, "a", {"action_type": "wait"})
    other = step(1, "b", {"action_type": "wait"})
    entries = [third, other, second, first]
    sft_mix.apply_source_prompts(entries, "episode", {"androidcontrol": "android.yaml"}, tmp_path)
    assert first.meta["prompt"] == "Task: Open app\nWhat is the next action?"
    assert second.meta["prompt"] == ('Task: Open app\nActions so far:\n1. open_app("WinZip")'
                                     '\nWhat is the next action?')
    assert '2. click(500,500)' in third.meta["prompt"]
    assert "Actions so far" not in other.meta["prompt"]
    assert all(entry.meta["system"] == "android system" for entry in entries)
    cfg, spec = settings("episode", train=4, val=0, dev=0)
    monkeypatch.setattr(sft_mix, "best_target", lambda entry, graders: (entry.answers[0], 1.0))
    selected, _ = sft_mix.select_source(entries, "androidcontrol", spec, cfg, set())
    rows = {row["item_id"]: row for row in selected["sft_train"]}
    assert rows[second.item_id]["meta"]["prompt"] == second.meta["prompt"]
