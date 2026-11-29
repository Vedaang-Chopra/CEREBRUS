"""CPU tests for manifest-backed set construction and verifier rows."""
import json
from pathlib import Path

from adaloop import api
from adaloop.data.splits import manifest_hash
from adaloop.schemas.items import Item
from PIL import Image


def _manifest(root: Path, name: str, ids: list[str]) -> None:
    splits = {"dev": ids}
    data = {"splits": splits, "images": {"dev": ids}, "hash": manifest_hash(splits)}
    (root / "configs" / "splits" / name).write_text(json.dumps(data))


def _settings() -> dict:
    return {"manifest_dir": "configs/splits", "main_manifests": ["mvp_gqa.json"],
            "extra_manifest_glob": "extra_*.json", "main_config": "configs/main.yaml",
            "extra_config": "configs/extra.yaml"}


def _item(benchmark: str, item_id: str, split: str = "dev") -> Item:
    return Item(item_id=item_id, benchmark=benchmark, split=split, image_id=f"image-{item_id}", image=Image.new("RGB", (1, 1)),
                question="What is shown?", answers=("blue",), meta={"grader": "exact", "choices": None})


def test_set_ids_items_rows_and_jsonl_roundtrip(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "configs" / "splits").mkdir(parents=True)
    _manifest(tmp_path, "mvp_gqa.json", ["g1", "g2", "g3"])
    _manifest(tmp_path, "extra_demo.json", ["d1", "d2", "d3"])
    (tmp_path / "configs" / "main.yaml").write_text("benchmarks: {}\n")
    (tmp_path / "configs" / "extra.yaml").write_text("extra_benchmarks:\n  sets:\n    demo: {}\n")
    monkeypatch.setattr("adaloop.orchestration.sets.load_gqa", lambda *a, **k: [_item("gqa", "g1"), _item("gqa", "g2")])
    monkeypatch.setattr("adaloop.orchestration.sets.load_extra_train", lambda *a, **k: [
        _item("demo", "d1", "ctrl_train"), _item("demo", "d1"), _item("demo", "d2")])

    settings = _settings()
    ids = api.set_ids(settings, 2, tmp_path)
    assert ids == {"gqa": ["g1", "g2"], "demo": ["d1", "d2"]}
    items, missing = api.set_items(settings, 2, tmp_path)
    assert [(item.benchmark, item.item_id) for item in items] == [("gqa", "g1"), ("gqa", "g2"), ("demo", "d1"), ("demo", "d2")]
    assert missing == {"gqa": [], "demo": []}
    rows = api.set_rows(items)
    assert rows[0] == {"benchmark": "gqa", "item_id": "g1", "split": "dev", "question": "What is shown?",
                       "answers": ["blue"], "grader": "exact", "choices": None, "image_id": "image-g1"}
    set_ = {"datasets": list(ids), "rows": rows, "missing": missing}
    path = api.save_set(set_, tmp_path / "execution_results" / "sets" / "A.jsonl")
    assert api.read_set(path) == set_
    assert "image" not in json.loads(path.read_text().splitlines()[0])


def test_verifier_consumes_plain_dataset_rows() -> None:
    set_ = {"datasets": ["demo"], "rows": [{"benchmark": "demo", "item_id": "d1", "split": "dev",
             "question": "Q?", "answers": ["blue"], "grader": "exact", "choices": None, "image_id": "i1"}],
            "missing": {"demo": []}}
    result, = api.check_set_verifiers(set_)
    assert result["status"] == "PASS"
    assert result["gold passes"] == result["wrong fails"] == 1


def test_missing_loader_item_is_reported(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "configs" / "splits").mkdir(parents=True)
    _manifest(tmp_path, "mvp_gqa.json", ["g1", "g2"])
    (tmp_path / "configs" / "main.yaml").write_text("benchmarks: {}\n")
    (tmp_path / "configs" / "extra.yaml").write_text("extra_benchmarks:\n  sets: {}\n")
    monkeypatch.setattr("adaloop.orchestration.sets.load_gqa", lambda *a, **k: [_item("gqa", "g1")])
    _, missing = api.set_items(_settings(), 2, tmp_path)
    assert missing == {"gqa": ["g2"]}


def test_set_c_has_proposal_for_every_manifest() -> None:
    root = Path(__file__).resolve().parents[2]
    settings = api.load_config(root / "configs" / "sets.yaml")
    folder = root / settings["manifest_dir"]
    paths = [folder / name for name in settings["main_manifests"]]
    paths.extend(sorted(folder.glob(settings["extra_manifest_glob"])))
    names = [path.stem.removeprefix("mvp_").removeprefix("extra_") for path in paths]
    assert set(names) == set(settings["set_c"])
    for path, name in zip(paths, names):
        manifest = api.load_manifest(path)
        available = len(manifest["splits"].get("ctrl_train", [])) + len(manifest["splits"].get("lora_train", []))
        assert settings["set_c"][name] <= available
