"""Build set A from saved grid rows and check its rule verifiers."""
import json
from pathlib import Path
from typing import Any

import pandas as pd

from adaloop.core.eval.extra_scorers import grade
from adaloop.core.eval.scorers import score
from adaloop.data.splits import load_manifest
from adaloop.orchestration.evaluate import read_results
from adaloop.orchestration.results import result_path


def _dataset_name(path: Path) -> str:
    """The benchmark name represented by one split manifest path."""
    return path.stem.removeprefix("mvp_").removeprefix("extra_")


def _manifest_paths(settings: dict[str, Any], root: Path) -> list[Path]:
    """The main manifests first, then the extra manifests in name order."""
    folder = root / settings["manifest_dir"]
    main = [folder / name for name in settings["main_manifests"]]
    return [*main, *sorted(folder.glob(settings["extra_manifest_glob"]))]


def _row_files(folder: Path) -> list[Path]:
    """Result files under one grid folder, newest first."""
    files = [*folder.rglob("*.jsonl"), *folder.rglob("grid.parquet")]
    return sorted(files, key=lambda path: path.stat().st_mtime, reverse=True)


def _file_rows(path: Path) -> list[dict]:
    """Rows of one supported grid result file."""
    if path.suffix == ".jsonl":
        return read_results(path)
    return pd.read_parquet(path).to_dict("records")


def _saved_rows(dataset: str, item_ids: list[str], roots: list[Path]) -> dict[str, dict]:
    """One newest saved dev row for each requested item id."""
    found: dict[str, dict] = {}
    wanted = set(item_ids)
    for folder in roots:
        if not folder.exists():
            continue
        for path in _row_files(folder):
            for row in _file_rows(path):
                item_id = str(row.get("item_id", ""))
                if (item_id in wanted and item_id not in found and row.get("benchmark") == dataset
                        and row.get("split") == "dev" and row.get("rerun_id", 0) == 0):
                    found[item_id] = row
            if len(found) == len(wanted):
                return found
    return found


def load_set_a(settings: dict[str, Any], root: str | Path = ".") -> dict[str, Any]:
    """Load the first n_a dev ids per manifest from saved grid rows and name any missing items."""
    base = Path(root)
    rows, missing, datasets = [], {}, []
    for path in _manifest_paths(settings, base):
        dataset = _dataset_name(path)
        datasets.append(dataset)
        manifest = load_manifest(path)
        item_ids = [str(item_id) for item_id in manifest["splits"]["dev"][: settings["n_b"]][: settings["n_a"]]]
        if dataset in ("gqa", "textvqa"):
            roots = [result_path(settings["main_result"], base)]
        else:
            roots = [result_path(settings["extra_result"], base, dataset)]
        found = _saved_rows(dataset, item_ids, roots)
        rows.extend(found[item_id] for item_id in item_ids if item_id in found)
        missing[dataset] = [item_id for item_id in item_ids if item_id not in found]
    return {"datasets": datasets, "rows": rows, "missing": missing}


def save_set_a(set_a: dict[str, Any], settings: dict[str, Any], root: str | Path = ".") -> Path:
    """Write the selected set A rows as JSONL at the configured output path."""
    path = Path(root) / settings["output"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in set_a["rows"]))
    return path


def _gold_prediction(row: dict) -> str:
    """A prediction that the row's rule verifier should accept from its gold answer."""
    grader, answers = row.get("grader"), [str(answer) for answer in row["answers"]]
    if grader == "point":
        x1, y1, x2, y2 = (float(answer) for answer in answers)
        return f"{500 * (x1 + x2):.6f}, {500 * (y1 + y2):.6f}"
    if grader == "mc":
        gold, choices = answers[0], row.get("choices") or []
        if len(gold) == 1 and gold.isalpha():
            return gold.upper()
        for index, choice in enumerate(choices):
            if str(choice).strip().lower() == gold.strip().lower():
                return chr(65 + index)
    if grader is None:
        return max(answers, key=answers.count)
    return answers[0]


def _score_row(row: dict, prediction: str) -> float | None:
    """Apply the row's extra-dataset rule or its main-benchmark scorer."""
    if row.get("grader"):
        return grade(row["grader"], prediction, row["answers"], row.get("choices"))
    return score(row["benchmark"], prediction, row["answers"])


def _gold_passes(row: dict) -> bool:
    """Whether the constructed gold prediction is accepted by this row's verifier."""
    prediction = _gold_prediction(row)
    value = _score_row(row, prediction)
    assert value is not None, "a non-judge verifier must return a score"
    if row.get("grader"):
        return value == 1.0
    reference_scores = [score(row["benchmark"], str(answer), row["answers"]) for answer in row["answers"]]
    return value == max(reference_scores) and value > 0.0


def _wrong_prediction(row: dict) -> str:
    """A prediction that the row's rule verifier rejects."""
    grader, answers = row.get("grader"), [str(answer) for answer in row["answers"]]
    if grader == "point":
        return "1001, 1001"
    if grader == "mc":
        gold, choices = answers[0].upper(), row.get("choices") or []
        letters = [chr(65 + index) for index in range(max(len(choices), ord(gold) - 64 if len(gold) == 1 else 0))]
        return next((letter for letter in letters if letter != gold), "Z")
    if grader == "yesno":
        return "no" if answers[0].strip().lower().startswith("yes") else "yes"
    for prediction in ("not the gold answer", "__wrong__", "1001"):
        if _score_row(row, prediction) == 0.0:
            return prediction
    raise ValueError(f"{row['benchmark']} {row['item_id']}: could not build a clearly wrong prediction")


def check_set_verifiers(set_a: dict[str, Any]) -> list[dict[str, Any]]:
    """Return one verifier result record per selected dataset without calling any judge."""
    rows_by_dataset: dict[str, list[dict]] = {dataset: [] for dataset in set_a["datasets"]}
    for row in set_a["rows"]:
        rows_by_dataset[row["benchmark"]].append(row)

    records = []
    for dataset in set_a["datasets"]:
        rows, missing = rows_by_dataset[dataset], set_a["missing"][dataset]
        checked = [row for row in rows if row.get("grader") != "judge"]
        judges = [row["item_id"] for row in rows if row.get("grader") == "judge"]
        gold_passes = sum(_gold_passes(row) for row in checked)
        wrong_fails = sum(_score_row(row, _wrong_prediction(row)) == 0.0 for row in checked)
        verifiers = sorted({row.get("grader") or f"score:{row['benchmark']}" for row in rows})
        if missing:
            status = "missing"
        elif checked and (gold_passes != len(checked) or wrong_fails != len(checked)):
            status = "FAIL"
        elif judges:
            status = "judge, not checked yet"
        else:
            status = "PASS"
        records.append({"dataset": dataset, "verifier": ", ".join(verifiers), "items": len(rows),
                        "gold passes": gold_passes, "wrong fails": wrong_fails, "status": status,
                        "missing_items": missing, "judge_items": judges})
    return records
