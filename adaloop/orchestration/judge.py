"""Run the LLM judge over saved rows (after generation, its own process), and check it against exact-match grades.

Labels go to `<folder>/judge/labels.jsonl` (a subfolder, so no `*.jsonl` reader of the rows picks them up); the row files
are only read. Resumable: a (benchmark, item_id, pred) already labelled under the same judge settings is skipped.
"""
import json
from collections.abc import Callable, Sequence
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from adaloop.core.eval.judge import judge_batch, judge_hash, judge_prompt
from adaloop.core.eval.judge_labels import (
    agreement_tables,
    apply_labels,
    balanced_sample,
    label_key,
    needs_judge,
    shown_decisions,
)
from adaloop.data.judge_questions import Loaders, row_questions
from adaloop.orchestration.evaluate import read_results
from utils.hashing import git_hash

LABELS = Path("judge") / "labels.jsonl"


def load_judge(cfg: dict) -> tuple:
    """(model, tokenizer) of the pinned judge, all on the first visible GPU."""
    judge = cfg["judge"]
    tokenizer = AutoTokenizer.from_pretrained(judge["model_id"], revision=judge["revision"])
    model = AutoModelForCausalLM.from_pretrained(judge["model_id"], revision=judge["revision"],
                                                 dtype=getattr(torch, judge["dtype"]), device_map={"": 0}).eval()
    print(f"judge {judge['model_id']} @ {judge['revision'][:8]} on {model.device}")
    return model, tokenizer


def folder_rows(folder: str | Path) -> list[dict]:
    """The rows of every result file directly in `folder`."""
    paths = sorted(Path(folder).glob("*.jsonl"))
    if not paths:
        raise ValueError(f"no result files (*.jsonl) in {folder}")
    return [row for path in paths for row in read_results(path)]


def read_labels(folder: str | Path, cfg: dict) -> list[dict]:
    """The labels of `folder` made with the current judge settings."""
    path = Path(folder) / LABELS
    digest = judge_hash(cfg["judge"])
    return [label for label in read_results(path) if label["judge_hash"] == digest] if path.exists() else []


def pending_rows(rows: Sequence[dict], folder: str | Path, cfg: dict) -> list[dict]:
    """One row per (benchmark, item_id, pred) of `rows` that has no label in `folder` yet."""
    done = {label_key(label) for label in read_labels(folder, cfg)}
    return list({label_key(row): row for row in rows if label_key(row) not in done}.values())


def run_judge(rows: Sequence[dict], folder: str | Path, cfg: dict, root: str | Path,
              load: Callable[[dict], tuple] = load_judge, loaders: Loaders | None = None) -> int:
    """Label the unlabelled predictions of `rows` in batches, appending to `folder`; return how many were labelled.

    A missing or blank prediction is "no" without a model call. The model is loaded only if there is work.
    """
    judge = cfg["judge"]
    todo = pending_rows(rows, folder, cfg)
    print(f"judge: {len(todo)} predictions to label ({len(rows)} rows)")
    if not todo:
        return 0
    questions = row_questions(todo, cfg, Path(root), loaders)
    todo.sort(key=lambda row: len(questions[(row["benchmark"], str(row["item_id"]))]))  # less padding per batch
    model, tokenizer = load(cfg)
    meta = {"model_id": judge["model_id"], "revision": judge["revision"], "judge_hash": judge_hash(judge),
            "git_hash": git_hash()}

    path = Path(folder) / LABELS
    path.parent.mkdir(parents=True, exist_ok=True)
    kept = read_results(path) if path.exists() else []
    with path.open("w") as handle:  # rewrite the readable labels: a half-written last line is dropped
        handle.writelines(json.dumps(label) + "\n" for label in kept)
        for start in range(0, len(todo), judge["batch_size"]):
            batch = todo[start : start + judge["batch_size"]]
            records, asked = [], []
            for row in batch:
                benchmark, item_id, pred = label_key(row)
                record = {"benchmark": benchmark, "item_id": item_id, "pred": pred,
                          "question": questions[(benchmark, item_id)], "answers": list(row["answers"]),
                          "prompt": None, "label": "no", "raw_output": None}
                if pred and pred.strip():
                    record["prompt"] = judge_prompt(tokenizer, judge, record["question"], record["answers"], pred)
                    asked.append(record)
                records.append(record)
            if asked:
                for record, result in zip(asked, judge_batch(model, tokenizer, [r["prompt"] for r in asked], judge)):
                    record.update(result)
            handle.writelines(json.dumps({**r, "correct": float(r["label"] == "yes"), **meta}) + "\n" for r in records)
            handle.flush()
            print(f"[{start + len(batch)}/{len(todo)}] labelled")
    return len(todo)


def judge_folder(folder: str | Path, cfg: dict, root: str | Path, load: Callable[[dict], tuple] = load_judge,
                 loaders: Loaders | None = None) -> int:
    """Label every ungraded row of the result files in `folder`; return how many predictions were labelled."""
    rows = [row for row in folder_rows(folder) if needs_judge(row)]
    return run_judge(rows, folder, cfg, root, load, loaders)


def merge_judge(folder: str | Path, cfg: dict) -> dict[str, tuple[int, int]]:
    """Fill `correct` of the judge rows in the merged tables (`grid*.parquet`) of `folder`.

    Returns name -> (rows filled, rows still empty). Run again after `merge_grid`, which rebuilds the table from the rows.
    """
    labels = read_labels(folder, cfg)
    counts = {}
    for path in sorted(Path(folder).glob("grid*.parquet")):
        table, filled, left = apply_labels(pd.read_parquet(path), labels)
        if filled:
            table.to_parquet(path, index=False)
        counts[path.name] = (filled, left)
    return counts


def validate_judge(cfg: dict, root: str | Path, load: Callable[[dict], tuple] = load_judge,
                   loaders: Loaders | None = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Judge a balanced sample of rows that already have exact-match grades.

    Returns (agreement, confusion, shown decisions, all decisions) and saves them under <out_dir>/<validate.out>.
    """
    settings = cfg["judge"]["validate"]
    base = Path(root) / cfg["out_dir"]
    out_dir = base / settings["out"]
    rows = [row for row in folder_rows(base / settings["rows"])
            if row["split"] == settings["split"] and row["benchmark"] in settings["benchmarks"]]
    sample = balanced_sample(rows, settings["benchmarks"], settings["n_rows"], settings["seed"])
    run_judge(sample, out_dir, cfg, root, load, loaders)
    labels = {label_key(label): label for label in read_labels(out_dir, cfg)}
    decisions = pd.DataFrame([
        {"benchmark": row["benchmark"], "item_id": row["item_id"], "question": labels[label_key(row)]["question"],
         "gold": " | ".join(dict.fromkeys(row["answers"])), "pred": row["pred"], "exact": int(row["correct"]),
         "judge": int(labels[label_key(row)]["correct"]), "raw_output": labels[label_key(row)]["raw_output"]}
        for row in sample])
    agreement, confusion = agreement_tables(decisions)
    shown = shown_decisions(decisions, settings["n_show"], settings["seed"])
    for name, table in (("agreement", agreement), ("confusion", confusion), ("shown", shown), ("decisions", decisions)):
        table.to_csv(out_dir / f"{name}.csv", index=False)
    return agreement, confusion, shown, decisions
