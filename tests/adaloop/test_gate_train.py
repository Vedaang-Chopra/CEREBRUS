"""t1 on CPU: the batch-1 feature capture equals the grid's, item selection stays off dev / probe images, and the saved
folders read like grid folders."""
import io
import json

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from PIL import Image
from test_loop_inspect import _cfg, _vlm

from adaloop import api
from adaloop.data import gate_train as data
from adaloop.data.splits import save_manifest
from adaloop.orchestration import gate_train
from adaloop.orchestration.cells import ChunkInputs
from adaloop.orchestration.features import load_features, run_item_cells
from adaloop.orchestration.grid import COLUMNS
from adaloop.schemas.items import Item
from utils.paths import find_repo_root

ROOT = find_repo_root()
NO_NEAR = {"phash_max": -1, "dhash_max": -1}


def _item(item_id, benchmark="mmstar", split="ctrl_train", meta=None):
    return Item(item_id=item_id, benchmark=benchmark, split=split, image_id=item_id, image=Image.new("RGB", (32, 24)),
                question=f"{item_id}?", answers=("A",), meta=meta or {"grader": "mc", "choices": None})


def _png(seed: int) -> bytes:
    torch.manual_seed(seed)
    pixels = (torch.rand(8, 8) * 255).to(torch.uint8).numpy()
    buffer = io.BytesIO()
    Image.fromarray(pixels).resize((64, 64), Image.NEAREST).convert("RGB").save(buffer, "PNG")
    return buffer.getvalue()


def _readable(folder, vlm, digest):
    """The folder through the controller's tree builder, as the gate reads a grid folder (k = 1 only)."""
    rows = pd.read_parquet(folder / "grid.parquet")
    features = {(b, i): load_features(folder / "features" / "base" / digest / f"{b}_{i}.pt")
                for b, i in rows[["benchmark", "item_id"]].drop_duplicates().itertuples(index=False)}
    ctrl = api.load_config(ROOT / "configs" / "controller.yaml")
    tree = api.build_tree(rows, features, api.cost_params(vlm.model), ctrl, k0s=[1.0])
    assert len(tree) == 5 * len(features) and set(tree.split) == {"ctrl_train"}
    return rows, features


def test_capture_cells_equals_the_grids_features():
    vlm, cfg = _vlm(), {**_cfg(), "k_grid": [1.0]}
    item = _item("a")
    rows, features = run_item_cells(vlm, item, cfg)
    packed = ChunkInputs(vlm, [item], cfg).compressed(0, cfg["compressor"], 1.0)[0]
    found = api.capture_cells(vlm, packed, cfg, [1, 2, 3, 4, 5])
    for row in rows:
        gen, mine = found[row["R"]]
        theirs = features[1.0, row["R"]]
        assert gen.token_ids.tolist() == row["token_ids"] and mine.keys() == theirs.keys()
        for name, value in theirs.items():
            same = torch.equal(mine[name], value) if torch.is_tensor(value) else mine[name] == value
            assert same or (value != value and mine[name] != mine[name]), (row["R"], name)


def test_new_extra_items_stay_off_dev_images(tmp_path):
    questions = [(str(n), seed) for n, seed in enumerate([1, 1, 2, 3, 3, 4])]  # image of seed 1 is the dev image
    pq.write_table(pa.table({"id": [q for q, _ in questions], "question": ["Is it?"] * 6, "answer": ["yes"] * 6,
                             "category": ["c"] * 6, "image": [{"bytes": _png(s), "path": None} for _, s in questions]}),
                   tmp_path / "pope.parquet")
    dev_image = data._image_id("pope", {}, _png(1))
    save_manifest(tmp_path / "pope.json", {"dev": ["0"]}, {"images": {"dev": [dev_image]}, "seed": 42})
    cfg = {"splits": {"seed": 42}, "extra_benchmarks": {"sets": {"pope": {
        "repo": str(tmp_path), "files": ["pope.parquet"], "manifest": "pope.json"}}}}
    items = data.new_extra_items(cfg, "pope", "ctrl_train", 10, [], NO_NEAR, tmp_path)
    assert sorted(i.item_id for i in items) == ["2", "3", "4", "5"] and {i.split for i in items} == {"ctrl_train"}
    assert dev_image not in {i.image_id for i in items} and items[0].meta["grader"] == "yesno"
    again = data.new_extra_items(cfg, "pope", "ctrl_train", 2, [], NO_NEAR, tmp_path)
    assert [i.item_id for i in again] == [i.item_id for i in data.new_extra_items(
        cfg, "pope", "ctrl_train", 2, [], NO_NEAR, tmp_path)] and len(again) == 2


def test_muirbench_and_android_skip_probe_images(tmp_path, monkeypatch):
    seeds = {str(i): [100 + i, 200 + i] for i in range(8)}
    shared = dict(seeds)
    cfg = api.load_config(ROOT / "configs" / "multiimage.yaml")
    cfg = {**cfg, "multiimage": {**cfg["multiimage"], "repo": str(tmp_path), "files": ["m.parquet"], "n_items": 3}}

    def write():
        pq.write_table(pa.table({
            "idx": list(shared), "task": ["t"] * 8, "question": ["<image> <image> which?"] * 8,
            "options": [["a", "b"]] * 8, "answer": ["A"] * 8,
            "image_list": [[{"bytes": _png(s), "path": None} for s in images] for images in shared.values()]}),
            tmp_path / "m.parquet")

    write()
    probe = [i.item_id for i in api.load_multiimage(cfg, [], NO_NEAR)]
    after = [i.item_id for i in data.new_muirbench_items(cfg, "ctrl_train", 99, [], NO_NEAR)]
    assert len(after) == 5 and not set(probe) & set(after)
    shared[after[0]] = [seeds[probe[0]][1], 999]  # now it shows a probe image
    write()
    exact = {"phash_max": 0, "dhash_max": 0}
    assert [i.item_id for i in data.new_muirbench_items(cfg, "ctrl_train", 99, [], exact)] == after[1:]

    def step(episode, n, seed):
        image = Image.open(io.BytesIO(_png(seed))).convert("RGB")
        return Item(item_id=f"{episode}_{n}", benchmark="androidcontrol", split="probe", image_id=str(episode),
                    image=image, question="goal", answers=("click",))

    episodes = [[step(1, 0, 1)], [step(2, 0, 1), step(2, 1, 5)], [step(3, 0, 6), step(3, 1, 7)]]
    monkeypatch.setattr(data, "load_androidcontrol", lambda cfg, hashes, dedupe, n: episodes[:n])
    further, chosen = data.new_androidcontrol_steps({"agentic": {"n_items": 1}}, "ctrl_train", 2, 2, [], exact)
    assert chosen == ["2_1", "3_0"] and [len(e) for e in further] == [2, 2]  # 2_0 shows the probe's screen
    assert {i.split for e in further for i in e} == {"ctrl_train"}


def test_run_folders_read_like_grid_folders(tmp_path, monkeypatch):
    vlm, cfg = _vlm(), _cfg()
    settings = api.load_config(ROOT / "configs" / "gate_train.yaml")
    settings = {**settings, "n_items": 3, "manifest_sets": ["mmstar"], "existing": "extra_b8_padded"}
    items = [_item("j", meta={"grader": "judge", "choices": None}), *(_item(i) for i in "abcd"), _item("d1", split="dev")]
    monkeypatch.setattr(gate_train, "load_extra_train", lambda cfg, name, **kwargs: items)
    monkeypatch.setattr(gate_train, "grid_config", lambda c: {**api.grid_config(c), "max_new_tokens": 3})
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *args: "stub")
    digest = api.config_hash(cfg)
    root = tmp_path / "root"
    (root / "configs").mkdir(parents=True)
    for name in ("extra_datasets.yaml", "mvp.yaml", "prompts.yaml"):
        (root / "configs" / name).write_text((ROOT / "configs" / name).read_text())
    existing = root / cfg["out_dir"] / "extra_b8_padded" / "mmstar"  # another job already ran item "a"
    existing.mkdir(parents=True)
    (existing / f"grid_base_shard0of1_copy0_{digest}.jsonl").write_text("".join(
        json.dumps({"item_id": "a", "benchmark": "mmstar", "rerun_id": 0, "k": 1.0, "R": R}) + "\n" for R in range(1, 6)))
    before = sorted(p.name for p in existing.iterdir())

    out = tmp_path / "t1"
    assert api.run_gate_train(vlm, cfg, settings, root, out, ["mmstar"]) == []
    plan = json.loads((out / "mmstar" / "items.json").read_text())
    assert plan["chosen"] == ["a", "b", "c"] and plan["reused"] == ["a"] and plan["run"] == ["b", "c"]
    rows, features = _readable(out / "mmstar", vlm, digest)
    assert len(rows) == 10 and set(rows.k) == {1.0} and len(features) == 2
    assert sorted(p.name for p in existing.iterdir()) == before
    assert api.run_gate_train(vlm, cfg, settings, root, out, ["mmstar"]) == []

    ### Step-2:- A conversation source: two images, batch 1, the same columns
    multi = [Item(item_id=i, benchmark="muirbench", split="ctrl_train", image_id=i, image=Image.new("RGB", (32, 24)),
                  question="<image> <image> which?", answers=("A",),
                  meta={"images": [Image.new("RGB", (32, 24))] * 2, "choices": ["a"], "grader": "mc"}) for i in "xy"]
    monkeypatch.setattr(gate_train, "all_eval_hashes", lambda *args: [])
    monkeypatch.setattr(gate_train, "new_muirbench_items", lambda *args: multi)
    assert api.run_gate_train(vlm, cfg, settings, ROOT, out, ["muirbench"]) == []
    folder = out / "muirbench"
    multi_hash = json.loads(next(folder.glob("grid_*.jsonl")).read_text().splitlines()[0])["config_hash"]
    rows, features = _readable(folder, vlm, multi_hash)
    assert len(rows) == 10 and (rows.n_vis == 24).all() and list(rows.columns)[: len(COLUMNS)] == COLUMNS
    assert features["muirbench", "x"][1.0, 3]["h_last"].shape == (32,)
    lines = next(folder.glob("grid_*.jsonl")).read_text().splitlines()
    next(folder.glob("grid_*.jsonl")).write_text("\n".join(lines[:7]) + "\n")  # item y half written
    assert api.run_gate_train(vlm, cfg, settings, ROOT, out, ["muirbench"]) == []
    assert len(pd.read_parquet(folder / "grid.parquet")) == 10
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *args: "other")
    assert api.run_gate_train(vlm, cfg, settings, ROOT, out, ["muirbench"]) == ["muirbench"]
