"""CPU-only synthetic checks for append-only extra dev-manifest growth."""

import json
from pathlib import Path

from adaloop.data import extra_train
from adaloop.data.splits import grow_dev_manifest, load_manifest, manifest_hash


def _manifest(path: Path) -> dict:
    splits = {"ctrl_train": ["train-0"], "dev": ["dev-0"], "test": ["test-0"]}
    images = {"ctrl_train": ["image-0"], "dev": ["image-1"], "test": ["image-2"]}
    data = {"seed": 17, "splits": splits, "images": images, "hash": manifest_hash(splits)}
    path.write_text(json.dumps(data))
    return data


def test_growth_preserves_prefix_and_image_disjointness(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    old = _manifest(path)
    grown = grow_dev_manifest(path, ["dev-0", "new-1", "new-2"], ["image-1", "image-3", "image-4"],
                              3, 17, {"dev-0", "new-1", "new-2"})
    assert grown["splits"]["dev"][0] == old["splits"]["dev"][0]
    assert grown["splits"]["ctrl_train"] == old["splits"]["ctrl_train"]
    assert grown["splits"]["test"] == old["splits"]["test"]
    image_lists = list(grown["images"].values())
    assert not (set(image_lists[0]) & set(image_lists[1]))
    assert not (set(image_lists[1]) & set(image_lists[2]))
    assert grown["splits"]["dev"][:1] == old["splits"]["dev"]


def test_growth_records_pool_shortfall_and_hashes(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    old = _manifest(path)
    grown = grow_dev_manifest(path, ["dev-0", "new-1"], ["image-1", "image-3"], 4, 17,
                              {"dev-0", "new-1"}, ["first.parquet", "second.parquet"])
    assert grown["hash"] != old["hash"]
    assert grown["grown_from"] == old["hash"]
    assert grown["n_pool"] == 1
    assert grown["grow_shortfall"] == 2
    assert grown["files"] == ["first.parquet", "second.parquet"]
    assert load_manifest(path)["hash"] == grown["hash"]


def test_growth_preserves_set_b_prefix(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    old_ids = [f"dev-{index}" for index in range(32)]
    old_images = [f"dev-image-{index}" for index in range(32)]
    splits = {"ctrl_train": ["train-0"], "dev": old_ids, "test": ["test-0"]}
    images = {"ctrl_train": ["train-image"], "dev": old_images, "test": ["test-image"]}
    path.write_text(json.dumps({"seed": 17, "splits": splits, "images": images, "hash": manifest_hash(splits)}))
    questions = [*old_ids, "new-0"]
    image_ids = [*old_images, "new-image"]
    grown = grow_dev_manifest(path, questions, image_ids, 33, 17, set(questions))
    assert grown["splits"]["dev"][:32] == old_ids
    assert grown["grown_dev_prefix"] == old_ids


def test_recorded_growth_shortfall_is_a_valid_loaded_size(tmp_path: Path) -> None:
    cfg = {"splits": {"seed": 17}, "extra_benchmarks": {
        "sizes": {"ctrl_train": 0, "dev": 64}, "image_fracs": {"ctrl_train": 0.0, "dev": 1.0},
        "grow_dev": {"demo": 128},
        "sets": {"demo": {"sizes": {"ctrl_train": 0, "dev": 32},
                            "image_fracs": {"ctrl_train": 0.0, "dev": 1.0}}}}}
    manifest = {"splits": {"ctrl_train": [], "dev": [str(i) for i in range(126)]},
                "grown_from": "previous", "grow_shortfall": 2}
    extra_train._check_extra_sizes(cfg, "demo", manifest, tmp_path / "manifest.json")


def test_legacy_manifest_size_is_accepted_without_growth_metadata(tmp_path: Path) -> None:
    cfg = {"splits": {"seed": 17}, "extra_benchmarks": {
        "sizes": {"ctrl_train": 0, "dev": 64}, "image_fracs": {"ctrl_train": 0.0, "dev": 1.0},
        "grow_dev": {"demo": 128},
        "sets": {"demo": {"sizes": {"ctrl_train": 0, "dev": 32},
                            "image_fracs": {"ctrl_train": 0.0, "dev": 1.0}}}}}
    manifest = {"splits": {"ctrl_train": [], "dev": [str(i) for i in range(32)]}}
    extra_train._check_extra_sizes(cfg, "demo", manifest, tmp_path / "manifest.json")


def test_load_cauldron_accepts_recorded_shortfall(tmp_path: Path, monkeypatch) -> None:
    cfg = {"splits": {"seed": 17}, "extra_benchmarks": {
        "sizes": {"ctrl_train": 0, "dev": 64}, "image_fracs": {"ctrl_train": 0.0, "dev": 1.0},
        "grow_dev": {"demo": 128}, "sets": {"demo": {
            "manifest": "manifest.json", "cauldron": "demo", "files": ["shard.parquet"],
            "sizes": {"ctrl_train": 0, "dev": 32},
            "image_fracs": {"ctrl_train": 0.0, "dev": 1.0}}}}}
    splits = {"ctrl_train": [], "dev": [str(i) for i in range(126)]}
    (tmp_path / "manifest.json").write_text(json.dumps({"splits": splits, "images": {"ctrl_train": [], "dev": []},
                                                          "grown_from": "previous", "grow_shortfall": 2,
                                                          "hash": manifest_hash(splits)}))
    seen = []
    monkeypatch.setattr(extra_train, "load_cauldron", lambda name, path, bcfg, split_cfg, limit:
                        seen.append(split_cfg) or [])

    assert extra_train.load_extra_train(cfg, "demo", root=tmp_path) == []
    assert seen[0]["sizes"]["dev"] is None


def test_cauldron_growth_without_post_store_marks_pending(tmp_path: Path, monkeypatch) -> None:
    path = tmp_path / "cauldron.json"
    splits = {"ctrl_train": [], "dev": ["0"]}
    images = {"ctrl_train": [], "dev": ["image-0"]}
    path.write_text(json.dumps({"seed": 17, "files": ["shard.parquet"], "splits": splits, "images": images,
                                "hash": manifest_hash(splits)}))
    monkeypatch.setattr(extra_train, "cauldron_table", lambda cfg: object())
    monkeypatch.setattr(extra_train, "seeded_rows", lambda *args: [0, 1])
    monkeypatch.setattr(extra_train, "cauldron_row", lambda table, index: {
        "images": [{"bytes": bytes([index])}], "texts": []})
    monkeypatch.setattr(extra_train, "cauldron_turn", lambda *args: (1, ("question", ["answer"], "exact", None)))
    monkeypatch.setattr(extra_train, "_image_id", lambda name, row, value: f"image-{value['bytes'][0]}")
    monkeypatch.setattr(extra_train, "_decode", lambda value: object())
    monkeypatch.setattr(extra_train, "phash", lambda image: 0)
    monkeypatch.setattr(extra_train, "dhash", lambda image: 0)
    dedupe_calls = []
    monkeypatch.setattr(extra_train, "near_eval", lambda *args: dedupe_calls.append(args[2]) or False)

    cfg = {"splits": {"seed": 17}, "extra_benchmarks": {
        "sizes": {"ctrl_train": 0, "dev": 64}, "image_fracs": {"ctrl_train": 0.0, "dev": 1.0},
        "grow_dev": {"cauldron_demo": 2}, "post_store_missing": "pending",
        "sets": {"cauldron_demo": {"cauldron": "demo", "manifest": "cauldron.json",
                                    "files": ["shard.parquet"], "sizes": {"ctrl_train": 0, "dev": 2},
                                    "image_fracs": {"ctrl_train": 0.0, "dev": 1.0}}}}}
    grown = extra_train.build_extra_train_splits(cfg, "cauldron_demo", [], {}, tmp_path,
                                                 post_hashes=None, grow=True)

    assert grown is not None
    assert grown["splits"]["dev"] == ["0", "1"]
    assert grown["s8_check"] == "pending"
    assert grown["n_post_images"] == 0
    assert dedupe_calls == [[]]
