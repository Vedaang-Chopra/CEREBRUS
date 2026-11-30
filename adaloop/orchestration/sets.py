"""Build dataset sets from frozen manifests and check their verifiers."""
import json
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from adaloop.core.eval.extra_scorers import grade
from adaloop.core.eval.scorers import score
from adaloop.data.extra_train import load_extra_train
from adaloop.data.gqa import load_gqa
from adaloop.data.splits import load_manifest
from adaloop.data.textvqa import load_textvqa
from adaloop.schemas.items import Item
from utils.io import load_config


def _dataset_name(path: Path) -> str:
    """The benchmark name represented by one split manifest path."""
    return path.stem.removeprefix("mvp_").removeprefix("extra_")


def _manifest_paths(settings: dict[str, Any], root: Path) -> list[Path]:
    """The main manifests first, then the extra manifests in name order."""
    folder = root / settings["manifest_dir"]
    main = [folder / name for name in settings["main_manifests"]]
    return [*main, *sorted(folder.glob(settings["extra_manifest_glob"]))]


def set_ids(settings: dict[str, Any], n: int, root: str | Path = ".") -> dict[str, list[str]]:
    """Return the first `n` dev ids per dataset in manifest order."""
    if n < 1:
        raise ValueError(f"n must be positive, got {n}")
    selected = settings.get("b128_datasets") if n == settings.get("n_b128") else None
    paths = _manifest_paths(settings, Path(root))
    ids = {_dataset_name(path): [str(item_id) for item_id in load_manifest(path)["splits"]["dev"][:n]]
           for path in paths}
    missing = sorted(set(selected or ()) - set(ids))
    if missing:
        raise ValueError(f"B128 manifests are missing configured datasets: {missing}")
    return {name: ids[name] for name in selected} if selected else ids


def set_items(settings: dict[str, Any], n: int, root: str | Path = ".") -> tuple[list[Item], dict[str, list[str]]]:
    """Load the first `n` dev items per manifest; extras use the configured training loader."""
    base = Path(root)
    ids = set_ids(settings, n, base)
    main_cfg = load_config(base / settings.get("main_config", "configs/mvp.yaml"))
    extra_cfg = load_config(base / settings.get("extra_config", "configs/extra_datasets.yaml"))
    items, missing = [], {}
    for dataset, wanted in ids.items():
        if dataset in {"gqa", "textvqa"}:
            loader = load_gqa if dataset == "gqa" else load_textvqa
            loaded = loader(main_cfg, "dev", limit=n, root=base, lazy=True)
        else:
            if dataset not in extra_cfg["extra_benchmarks"]["sets"]:
                missing[dataset] = wanted.copy()
                continue
            loaded = [item for item in load_extra_train(extra_cfg, dataset, root=base) if item.split == "dev"][:n]
        by_id = {str(item.item_id): item for item in loaded}
        items.extend(by_id[item_id] for item_id in wanted if item_id in by_id)
        missing[dataset] = [item_id for item_id in wanted if item_id not in by_id]
    return items, missing


def set_rows(items: list[Item]) -> list[dict[str, Any]]:
    """Convert dataset items to JSON-safe records without carrying image bytes."""
    rows = []
    for item in items:
        meta = item.meta or {}
        rows.append({"benchmark": item.benchmark, "item_id": str(item.item_id), "split": item.split,
                     "question": item.question, "answers": list(item.answers), "grader": meta.get("grader"),
                     "choices": meta.get("choices"), "image_id": str(item.image_id)})
    return rows


def save_set(set_: dict[str, Any], path: str | Path) -> Path:
    """Write set rows as JSONL at `path`."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in set_["rows"]))
    return path


def read_set(path: str | Path) -> dict[str, Any]:
    """Read JSONL set rows and group them in manifest order by benchmark."""
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    datasets = list(dict.fromkeys(row["benchmark"] for row in rows))
    return {"datasets": datasets, "rows": rows, "missing": {dataset: [] for dataset in datasets}}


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
            status = "judge, not checked"
        else:
            status = "PASS"
        records.append({"dataset": dataset, "verifier": ", ".join(verifiers), "items": len(rows),
                        "gold passes": gold_passes, "wrong fails": wrong_fails, "status": status,
                        "missing_items": missing, "judge_items": judges})
    return records


def check_judge_verifiers(set_a: dict[str, Any], settings: dict[str, Any], root: str | Path = ".",
                          opener: Any = urlopen) -> list[dict[str, Any]]:
    """Ask the configured OpenAI-style judge about gold and wrong answers for judge rows."""
    endpoint = settings["judge_endpoint"]
    judge = load_config(Path(root) / settings["judge_prompt_config"])["judge"]
    records = []
    for row in (row for row in set_a["rows"] if row.get("grader") == "judge"):
        answers = " | ".join(dict.fromkeys(map(str, row["answers"])))
        replies, verdicts = {}, {}
        for name, prediction in (("right", _gold_prediction(row)), ("wrong", "not the gold answer")):
            user = judge["user"].format(question=row["question"], answers=answers, pred=prediction)
            payload = {"model": endpoint["model"], "messages": [
                {"role": "system", "content": judge["system"]}, {"role": "user", "content": user}],
                "temperature": 0, "max_tokens": endpoint["max_tokens"],
                "chat_template_kwargs": {"enable_thinking": False}}
            request = Request(endpoint["url"], data=json.dumps(payload).encode(),
                              headers={"Content-Type": "application/json"})
            try:
                response = opener(request, timeout=endpoint["timeout"])
                content = json.loads(response.read().decode())["choices"][0]["message"]["content"]
                if not isinstance(content, str):
                    raise TypeError("judge response content must be a string")
            except (HTTPError, URLError, TimeoutError, OSError) as error:
                return [{"status": f"judge server not reachable: {error}"}]
            except (json.JSONDecodeError, KeyError, IndexError, TypeError, AttributeError):
                content = ""
            replies[name] = content
            verdicts[name] = content.split(maxsplit=1)[0].strip(".,!?;:").lower() if content.split() else "invalid"
            if verdicts[name] not in {"yes", "no"}:
                verdicts[name] = "invalid"
        status = "INVALID" if "invalid" in verdicts.values() else "PASS" if verdicts == {"right": "yes", "wrong": "no"} else "FAIL"
        records.append({"dataset": row["benchmark"], "item_id": row["item_id"],
                        "right_answer": _gold_prediction(row), "right_reply": replies["right"],
                        "right_verdict": verdicts["right"], "wrong_answer": "not the gold answer",
                        "wrong_reply": replies["wrong"], "wrong_verdict": verdicts["wrong"], "status": status})
    return records
