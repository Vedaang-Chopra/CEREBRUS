"""Verifiers and the LLM judge with a stub model: `python tests/adaloop/test_judge.py` (CPU, no pytest, no download)."""
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import torch

from adaloop import api
from adaloop.core.eval.extra_scorers import anls, grade
from adaloop.core.eval.judge import judge_batch
from adaloop.core.eval.judge_labels import apply_labels, balanced_sample
from adaloop.orchestration.judge import LABELS, judge_folder, merge_judge, pending_rows, read_labels, validate_judge
from utils.io import load_config
from utils.paths import find_repo_root

ROOT = find_repo_root()
YES, NO, YES_CAP, NO_CAP, OTHER = 1, 2, 3, 4, 5


class StubTokenizer:
    """One token per character; the four answer words are single tokens. Pad is 0."""

    words = {"yes": YES, "no": NO, "Yes": YES_CAP, "No": NO_CAP}
    padding_side = "right"

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        return "\n".join(m["content"] for m in messages)

    def encode(self, text, add_special_tokens):
        return [self.words[text]] if text in self.words else [10 + ord(c) for c in text]

    def __call__(self, texts, return_tensors, padding, add_special_tokens):
        assert self.padding_side == "left"
        rows = [[10 + ord(c) for c in text] for text in texts]
        width = max(map(len, rows))
        return {"input_ids": torch.tensor([[0] * (width - len(r)) + r for r in rows]),
                "attention_mask": torch.tensor([[0] * (width - len(r)) + [1] * len(r) for r in rows])}

    def decode(self, ids):
        return {YES: "yes", NO: "no", YES_CAP: "Yes", NO_CAP: "No", OTHER: "maybe"}[ids[0]]


class StubModel:
    """Says yes if the prompt holds "SAME" (its capital form wins); the raw argmax is another token for "ODD"."""

    device = torch.device("cpu")

    def __init__(self):
        self.calls = 0

    def __call__(self, input_ids, attention_mask, position_ids, use_cache, logits_to_keep):
        self.calls += 1
        assert logits_to_keep == 1 and (position_ids.max(-1).values == attention_mask.sum(-1) - 1).all()
        logits = torch.zeros(len(input_ids), 1, 200)
        for b, row in enumerate(input_ids.tolist()):
            text = "".join(chr(t - 10) for t in row if t)
            assert row[-1] != 0  # padding is on the left
            logits[b, 0, YES_CAP if "SAME" in text else NO] = 5.0
            if "ODD" in text:
                logits[b, 0, OTHER] = 9.0
        return SimpleNamespace(logits=logits)


def test_graders():
    cases = [
        ("exact", "The cat.", ["cat"], None, 1), ("exact", "three", ["3"], None, 1), ("exact", "dog", ["cat"], None, 0),
        ("exact", "b", ["a b", "b"], None, 1), ("exact", None, ["cat"], None, 0), ("exact", "  ", ["cat"], None, 0),
        ("exact_num", "1,200", ["1200"], None, 1), ("exact_num", "3.50.", ["3.5"], None, 1),
        ("exact_num", "three", ["3"], None, 1), ("exact_num", "101", ["100"], None, 0),
        ("exact_num", "about 5", ["5"], None, 0), ("exact_num", "none", ["none"], None, 1),
        ("relaxed", "104", ["100"], None, 1), ("relaxed", "106", ["100"], None, 0), ("relaxed", "Red", ["red"], None, 1),
        ("anls", "Coca Cola", ["coca-cola"], None, 1), ("anls", "cola", ["coca cola"], None, 0),
        ("anls", "ab", ["abcd"], None, 0),  # NL = 0.5 is not below the threshold
        ("anls", "abc", ["zzz", "abcd"], None, 1),
        ("mc", "(B)", ["B"], ["cat", "dog"], 1), ("mc", "B. dog", ["B"], ["cat", "dog"], 1),
        ("mc", "The answer is (B).", ["B"], ["cat", "dog"], 1), ("mc", "dog.", ["B"], ["cat", "dog"], 1),
        ("mc", "B", ["dog"], ["cat", "dog"], 1), ("mc", "A", ["B"], ["cat", "dog"], 0),
        ("mc", "A dog", ["A"], ["cat", "dog"], 0), ("mc", "the answer is A dog", ["A"], ["cat", "dog"], 0),
        ("mc", "box b", ["B", "Box B"], None, 1), ("mc", "E. coli", ["A"], ["E. coli", "yeast"], 1),  # E is no option letter here
        ("mc", "yeast", ["A"], ["E. coli", "yeast"], 0),
        ("yesno", "Yes, it is.", ["yes"], None, 1), ("yesno", "no", ["yes"], None, 0),
        ("yesno", "yesterday", ["yes"], None, 0), ("yesno", None, ["no"], None, 0),
    ]
    for grader, pred, answers, choices, want in cases:
        assert grade(grader, pred, answers, choices) == want, (grader, pred, answers, choices, want)
    assert grade("judge", "x", ["y"]) is None and grade("judge", None, ["y"]) is None
    assert anls("ab", ["abcd"]) == 0.0 and anls("abc", ["abcd"]) == 0.75
    assert api.grade is grade
    for bad in (("nope", "a", ["a"]), ("exact", "a", [])):
        try:
            grade(*bad)
        except ValueError:
            continue
        raise AssertionError(bad)


def judge_cfg():
    cfg = load_config(ROOT / "configs/judge.yaml")
    cfg["judge"]["batch_size"] = 2
    return cfg


def test_config():
    cfg = load_config(ROOT / "configs/judge.yaml")
    judge = cfg["judge"]
    assert judge["yes_tokens"] == ["yes", "Yes"] and judge["no_tokens"] == ["no", "No"]  # strings, not YAML booleans
    assert len(judge["revision"]) == 40 and cfg["gpu_groups"] and cfg["splits"]["seed"] == judge["validate"]["seed"]


def test_judge_batch():
    out = judge_batch(StubModel(), StubTokenizer(), ["SAME", "a much longer prompt", "SAME ODD"], judge_cfg()["judge"])
    assert [r["label"] for r in out] == ["yes", "no", "yes"]
    assert [r["raw_output"] for r in out] == ["Yes", "no", "maybe"]
    assert out[0]["yes_logit"] == 5 and out[0]["no_logit"] == 0 and out[0]["p_yes"] > 0.99


def row(item_id, pred, correct=None, k=1.0, benchmark="open", **extra):
    return {"benchmark": benchmark, "item_id": item_id, "split": "dev", "k": k, "R": 1, "pred": pred,
            "answers": ["gold"], "choices": None, "grid_hw": [16, 12], "question": f"q{item_id}?", "correct": correct, "correct_lmms": correct, **extra}


def test_judge_folder():
    cfg, model = judge_cfg(), StubModel()
    loads = []

    def load(_):
        loads.append(1)
        return model, StubTokenizer()

    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        rows = [row("1", "SAME"), row("1", "SAME", k=0.25), row("2", "other"), row("3", None), row("4", "x", 1.0)]
        path = folder / "grid_base.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        before = path.read_text()
        pd.DataFrame(rows).to_parquet(folder / "grid.parquet", index=False)

        assert judge_folder(folder, cfg, ROOT, load) == 3  # distinct ungraded predictions
        assert path.read_text() == before and model.calls == 1  # the missing prediction needs no model
        labels = {label["item_id"]: label for label in read_labels(folder, cfg)}
        assert labels["1"]["correct"] == 1 and labels["2"]["correct"] == 0 and labels["3"]["correct"] == 0
        assert labels["1"]["revision"] == cfg["judge"]["revision"] and "q1?" in labels["1"]["prompt"]
        assert labels["1"]["raw_output"] == "Yes" and labels["3"]["prompt"] is None
        assert sorted(p.name for p in folder.glob("*.jsonl")) == ["grid_base.jsonl"]

        ### Resume: nothing to do, no model load; a cut last line is redone
        assert judge_folder(folder, cfg, ROOT, load) == 0 and len(loads) == 1
        text = (folder / LABELS).read_text()
        (folder / LABELS).write_text(text[:-20])
        assert len(pending_rows(rows[:4], folder, cfg)) == 1
        assert judge_folder(folder, cfg, ROOT, load) == 1
        assert len(read_labels(folder, cfg)) == 3

        ### Merge: only the ungraded rows are filled
        assert merge_judge(folder, cfg) == {"grid.parquet": (4, 0)}
        table = pd.read_parquet(folder / "grid.parquet")
        assert table.correct.tolist() == [1, 1, 0, 0, 1] and table.correct_lmms.tolist() == [1, 1, 0, 0, 1]
        assert merge_judge(folder, cfg) == {"grid.parquet": (0, 0)}

        ### Other judge settings judge again
        changed = {**cfg, "judge": {**cfg["judge"], "system": "other"}}
        assert len(pending_rows(rows[:4], folder, changed)) == 3


def test_apply_labels_all_empty():
    table = pd.DataFrame([row("1", "a"), row("2", None)])
    labels = [{"benchmark": "open", "item_id": "1", "pred": "a", "correct": 1.0}]
    out, filled, left = apply_labels(table, labels)
    assert (filled, left) == (1, 1) and out.correct.iloc[0] == 1 and pd.isna(out.correct.iloc[1])


def test_validate():
    rows = [row(f"{b}{i}", "SAME" if i % 2 == 0 else "other", float(i % 2 == 0), benchmark=b)
            for b in ("gqa", "textvqa") for i in range(20)]
    rows += [row("p", "z", 0.3, benchmark="textvqa")]
    sample = balanced_sample(rows, ["gqa", "textvqa"], 16, 42)
    counts = pd.DataFrame(sample).groupby(["benchmark", "correct"]).size()
    assert len(sample) == 16 and counts.tolist() == [4, 4, 4, 4]
    cfg = judge_cfg()
    cfg["judge"]["validate"].update(n_rows=16, n_show=6)
    with tempfile.TemporaryDirectory() as tmp:
        cfg["out_dir"] = tmp  # absolute: ROOT / tmp is tmp
        folder = Path(tmp) / cfg["judge"]["validate"]["rows"]
        folder.mkdir(parents=True)
        (folder / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        agreement, confusion, shown, decisions = validate_judge(cfg, ROOT, lambda _: (StubModel(), StubTokenizer()))
        assert agreement.set_index("benchmark").loc["all", "agreement"] == 100 and len(decisions) == 16
        assert confusion.set_index("benchmark").loc["all"].tolist() == [8, 0, 0, 8] and len(shown) == 6
        assert (Path(tmp) / "judge_validate" / "shown.csv").is_file()


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"PASS {name}")
