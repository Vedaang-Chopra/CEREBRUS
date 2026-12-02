"""Fixture checks for the depth-SFT row parsers and verifiers."""
from functools import partial
from dataclasses import replace
import json
import random

from PIL import Image

from adaloop.core.eval.actions import grade_action, parse_action
from adaloop.core.eval.sft_scorers import score_function_call, score_numeric_final
from adaloop.data.sft_agentic import android_near_eval_count, android_sft_item, xlam_sft_item
from adaloop.data.sft_text import math_short_answer, normalize_question, split_sft_items, text_sft_item
from adaloop.schemas.items import LazyItem


def test_text_rows() -> None:
    gsm = text_sft_item("gsm8k", {"question": "How many?", "answer": "Work. #### 1,200"}, 0)
    assert gsm is not None
    assert gsm.answers == ("1,200",)
    assert gsm.meta["grader"] == "numeric_final"
    arc = text_sft_item("arc_challenge", {"id": "q", "question": "Which?", "answerKey": "2",
                         "choices": {"label": ["1", "2"], "text": ["one", "two"]}}, 0)
    assert arc is not None
    assert arc.item_id == "q" and arc.answers == ("B",)
    assert "(B) two" in arc.question
    trivia = text_sft_item("triviaqa", {"question": "Who?", "answer": {"aliases": ["Ada", "Lovelace"]}}, 0)
    assert trivia is not None
    assert trivia.answers == ("Ada", "Lovelace") and trivia.meta["grader"] == "exact"
    math = text_sft_item("math_short", {"problem": "What?", "solution": r"Result: \boxed{42}"}, 0, "algebra")
    assert math is not None
    assert math.answers == ("42",) and math.item_id == "algebra:0"
    assert math_short_answer(r"\boxed{\frac{1}{2}}") is None


def test_numeric_final() -> None:
    assert score_numeric_final("Work: 10 + 2 = 12.0", ["12"]) == 1
    assert score_numeric_final("1,200", ["1200"]) == 1
    assert score_numeric_final("13", ["12"]) == 0
    assert score_numeric_final("no answer", ["12"]) == 0


def test_function_call() -> None:
    gold = ['{"name":"search","arguments":{"q":"cat","n":2}}']
    assert score_function_call('{"arguments": {"n": 2, "q": "cat"}, "name": "search"}', gold) == 1
    assert score_function_call('{"name":"search","arguments":{"q":"dog","n":2}}', gold) == 0
    assert score_function_call("not json", gold) == 0
    assert score_function_call('{"name":"search","arguments":{"q":"cat","n":true}}', gold) == 0


def test_agentic_rows() -> None:
    row = {"id": 9, "query": "Find cats", "tools": '[{"name":"search"}]',
           "answers": '[{"name":"search","arguments":{"q":"cat"}}]'}
    item = xlam_sft_item(row, 0)
    assert item is not None and item.benchmark == "xlam" and item.meta["grader"] == "function_call"
    assert score_function_call(item.answers[0], item.answers) == 1
    assert xlam_sft_item({**row, "answers": "[]"}, 0) is None
    image_path = "/fixture/screen.png"
    original = LazyItem(item_id="1_0", benchmark="androidcontrol", split="probe", image_id="1",
                        image=partial(Image.open, image_path), question="Open app", answers=("wait",),
                        meta={"episode_id": "1", "action": {"action_type": "wait"}, "box": None,
                              "size": (100, 100), "step": 1})
    action_item = android_sft_item(original)
    assert action_item is not None and action_item.meta["image_path"] == image_path
    assert action_item.answers == ("wait()",)
    assert grade_action(parse_action(action_item.answers[0]), action_item.meta["action"], None) == 1


def test_split_and_normalization() -> None:
    items = [text_sft_item("gsm8k", {"question": f"Question {i}", "answer": "#### 42"}, i)
             for i in range(20)]
    assert all(item is not None for item in items)
    valid = [item for item in items if item is not None]
    first = split_sft_items(valid, 20, 42, 0.1)
    second = split_sft_items(valid, 20, 42, 0.1)
    assert {name: len(rows) for name, rows in first.items()} == {"sft_train": 18, "sft_val": 2}
    assert first == second
    assert normalize_question("  HELLO   World  ") == normalize_question("hello world")
    grouped = [replace(item, meta={**item.meta, "episode_id": str(i // 2)}) for i, item in enumerate(valid)]
    episodes = split_sft_items(grouped, 20, 42, 0.1, by_episode=True)
    train_ids = {item.meta["episode_id"] for item in episodes["sft_train"]}
    val_ids = {item.meta["episode_id"] for item in episodes["sft_val"]}
    assert train_ids.isdisjoint(val_ids)


def test_android_near_eval_count() -> None:
    rows = [{"episode_id": i} for i in range(6)]
    order = list(range(6))
    random.Random(42).shuffle(order)
    accepted_ids = [order[1], order[3]]
    item = text_sft_item("gsm8k", {"question": "Q", "answer": "#### 1"}, 0)
    assert item is not None
    episodes = [[replace(item, meta={"episode_id": str(i)})] for i in accepted_ids]
    assert android_near_eval_count(episodes, rows, 42) == 2


def test_rebuild_pilot_to_full(tmp_path, monkeypatch) -> None:
    from scripts import build_depth_sft_data as builder

    cfg = {"out_dir": "output", "seed": 42, "val_fraction": 0.1, "smoke_items": 5,
           "sources": {"gsm8k": {"repo": "fixture", "split": "train", "pilot": 10, "full": 20}}}
    items = [text_sft_item("gsm8k", {"question": f"Q{i}", "answer": "#### 1"}, i) for i in range(20)]
    assert all(item is not None for item in items)
    monkeypatch.setattr(builder, "source_items", lambda *args: (items, {}))
    builder.build_source("gsm8k", cfg, tmp_path, "pilot", False, set())
    builder.build_source("gsm8k", cfg, tmp_path, "full", False, set())
    folder = tmp_path / "output" / "gsm8k"
    assert len((folder / "sft_train.jsonl").read_text().splitlines()) == 18
    assert len((folder / "sft_val.jsonl").read_text().splitlines()) == 2
    assert json.loads((folder / "meta.json").read_text())["counts"] == {"sft_train": 18, "sft_val": 2}
