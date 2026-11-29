"""Set A selection and rule-verifier checks on saved-grid-shaped fake rows."""
import json
from pathlib import Path

from adaloop import api
from adaloop.data.splits import manifest_hash


def _manifest(root, name: str, item_ids: list[str]) -> None:
    splits = {"dev": item_ids}
    data = {"splits": splits, "images": {"dev": item_ids}, "hash": manifest_hash(splits)}
    (root / "configs" / "splits" / name).write_text(json.dumps(data))


def _row(dataset: str, item_id: str, grader: str | None, answers: list[str], choices: list[str] | None = None) -> dict:
    row = {"item_id": item_id, "benchmark": dataset, "split": "dev", "question": f"{dataset} question",
           "answers": answers, "pred": answers[0], "rerun_id": 0}
    if grader:
        row.update(grader=grader, choices=choices)
    return row


def _settings() -> dict:
    return {"n_a": 2, "n_b": 3, "manifest_dir": "configs/splits", "main_manifests": ["mvp_gqa.json", "mvp_textvqa.json"],
            "extra_manifest_glob": "extra_*.json", "main_result": "grid_main", "extra_result": "grid_extra",
            "output": "execution_results/sets/A.jsonl"}


def _results_config(root: Path) -> None:
    (root / "configs" / "results.yaml").write_text("grid_main:\n  - mvp/grid\ngrid_extra:\n  - mvp/extra\n")


def test_sets_config_paths() -> None:
    root = Path(__file__).resolve().parents[2]
    settings = api.load_config(root / "configs" / "sets.yaml")
    assert settings["main_result"] == "grid_main"
    assert settings["extra_result"] == "grid_extra"
    assert "main_roots" not in settings and "extra_roots" not in settings
    assert settings["output"].startswith("execution_results/")


def test_set_a_and_verifiers(tmp_path) -> None:
    split_dir = tmp_path / "configs" / "splits"
    split_dir.mkdir(parents=True)
    _results_config(tmp_path)
    rows = [
        ("gqa", None, ["blue"], None),
        ("textvqa", None, ["gold"] * 4, None),
        ("anls", "anls", ["receipt"], None),
        ("clean_num", "clean_num", ["7"], None),
        ("exact", "exact", ["blue"], None),
        ("exact_num", "exact_num", ["7"], None),
        ("judge", "judge", ["long answer"], None),
        ("mc", "mc", ["B", "beta"], ["alpha", "beta"]),
        ("ocr", "ocr", ["TEXT"], None),
        ("ocr_math", "ocr_math", ["x = 4"], None),
        ("point", "point", ["0.2", "0.2", "0.4", "0.4"], None),
        ("relaxed", "relaxed", ["100"], None),
        ("relaxed_clean", "relaxed_clean", ["100"], None),
        ("yesno", "yesno", ["yes"], None),
    ]
    main_rows = []
    for dataset, grader, answers, choices in rows:
        item_ids = [f"{dataset}-1", f"{dataset}-2"]
        _manifest(tmp_path, f"mvp_{dataset}.json" if dataset in {"gqa", "textvqa"} else f"extra_{dataset}.json", item_ids)
        selected = [_row(dataset, item_id, grader, answers, choices) for item_id in item_ids]
        if dataset in {"gqa", "textvqa"}:
            main_rows.extend(selected)
        else:
            folder = tmp_path / "execution_results" / "mvp" / "extra" / dataset
            folder.mkdir(parents=True)
            (folder / "rows.jsonl").write_text("".join(json.dumps(row) + "\n" for row in selected))
    main_folder = tmp_path / "execution_results" / "mvp" / "grid"
    main_folder.mkdir(parents=True)
    reruns = [{**row, "pred": "rerun", "rerun_id": 1} for row in main_rows]
    (main_folder / "rows.jsonl").write_text("".join(json.dumps(row) + "\n" for row in [*main_rows, *reruns]))

    set_a = api.load_set_a(_settings(), tmp_path)
    assert len(set_a["rows"]) == len(rows) * 2
    assert all(not ids for ids in set_a["missing"].values())
    assert {row["rerun_id"] for row in set_a["rows"]} == {0}
    output = api.save_set_a(set_a, _settings(), tmp_path)
    assert len(api.read_results(output)) == len(set_a["rows"])

    checks = {row["dataset"]: row for row in api.check_set_verifiers(set_a)}
    assert checks["judge"]["status"] == "judge, not checked yet"
    for dataset, grader, _, _ in rows:
        if grader != "judge":
            assert checks[dataset]["status"] == "PASS"
            assert checks[dataset]["gold passes"] == checks[dataset]["wrong fails"] == 2
    print("✓ PASS sets: set A rows saved; every rule grader accepts gold and rejects wrong")


def test_missing_set_a_item_is_named(tmp_path) -> None:
    split_dir = tmp_path / "configs" / "splits"
    split_dir.mkdir(parents=True)
    _results_config(tmp_path)
    _manifest(tmp_path, "mvp_gqa.json", ["gqa-1", "gqa-2"])
    _manifest(tmp_path, "mvp_textvqa.json", ["textvqa-1", "textvqa-2"])
    _manifest(tmp_path, "extra_exact.json", ["exact-1", "exact-2"])
    (tmp_path / "execution_results" / "mvp" / "extra" / "exact").mkdir(parents=True)
    folder = tmp_path / "execution_results" / "mvp" / "grid"
    folder.mkdir(parents=True)
    rows = [_row("gqa", "gqa-1", None, ["blue"]), _row("textvqa", "textvqa-1", None, ["gold"] * 4)]
    (folder / "rows.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))

    set_a = api.load_set_a(_settings(), tmp_path)
    checks = {row["dataset"]: row for row in api.check_set_verifiers(set_a)}
    assert checks["gqa"]["missing_items"] == ["gqa-2"]
    assert checks["textvqa"]["missing_items"] == ["textvqa-2"]
    assert checks["exact"]["missing_items"] == ["exact-1", "exact-2"]
    assert {row["status"] for row in checks.values()} == {"missing"}
    print("✓ PASS sets: missing grid items are named, never silently skipped")


def test_textvqa_uses_the_most_common_reference() -> None:
    answers = ["minority", "park", "park", "park", "river", "road", "tree", "store", "school", "house"]
    set_a = {"datasets": ["textvqa"], "rows": [_row("textvqa", "textvqa-1", None, answers)],
             "missing": {"textvqa": []}}
    check, = api.check_set_verifiers(set_a)
    assert api.score("textvqa", answers[0], answers) < api.score("textvqa", "park", answers)
    assert check["status"] == "PASS"
    assert check["gold passes"] == check["wrong fails"] == 1
