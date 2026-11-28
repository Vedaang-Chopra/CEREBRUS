"""Validation-1 on CPU: the sink rule and kept patches, the key-patch run, the noise re-run and its report."""
import json

import torch
from PIL import Image
from test_loop_inspect import IMAGE, _cfg, _vlm

from adaloop import api
from adaloop.core.tokens.keypatch import keypatch_select, sink_patches
from adaloop.orchestration import keypatch, noise_check
from adaloop.schemas.items import Item
from utils.paths import find_repo_root

ROOT = find_repo_root()


def _items(n, split="dev"):
    return [Item(item_id=f"i{j}", benchmark="gqa", split=split, image_id=f"i{j}", image=Image.new("RGB", (32, 24)),
                 question=f"q{j}?", answers=("x",)) for j in range(n)]


def _settings():
    return api.load_config(ROOT / "configs" / "validation1.yaml")


def test_sinks_and_kept_patches_by_hand():
    own = torch.tensor([9.0, 8.0, 1.0, 7.0, 2.0, 6.0, 0.0, 3.0])
    probes = [torch.tensor([9.0, 8.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),   # top 2: patches 0, 1
              torch.tensor([9.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 0.0])]   # top 2: patches 0, 3
    sinks = sink_patches(probes, 0.25)
    assert sinks.nonzero().flatten().tolist() == [0]  # only patch 0 is high under every question
    assert keypatch_select(own, sinks, 3).tolist() == [1, 3, 5]  # 8, 7, 6, in image order; the sink's 9 is skipped
    assert keypatch_select(own, torch.zeros(8, dtype=torch.bool), 2).tolist() == [0, 1]


def test_keypatch_run_keeps_the_chosen_patches(tmp_path, monkeypatch):
    vlm, cfg, settings = _vlm(), _cfg(), _settings()
    item = _items(1)[0]
    seen = []
    real = keypatch.generate_cell

    def spy(vlm, inputs, cfg, R):
        seen.append((inputs[0], R))
        return real(vlm, inputs, cfg, R)

    monkeypatch.setattr(keypatch, "generate_cell", spy)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *args: "stub")
    out = tmp_path / "kp"
    assert api.run_keypatch(vlm, [item], cfg, settings, out) == []

    maps = torch.load(out / "maps" / "gqa_i0.pt", weights_only=True)
    n_vis, n_keep = 12, 3
    assert maps["scores"].shape == (n_vis,) and len(maps["probe_maps"]) == 3
    want = maps["scores"].masked_fill(maps["sinks"], -1).topk(n_keep).indices.sort().values
    assert maps["indices"].tolist() == want.tolist() and not maps["sinks"][maps["indices"]].any()

    # calls: full (map), 3 probes, keymap, divprune, all at R = 3
    assert len(seen) == 6 and {R for _, R in seen} == {3}
    full, kept = seen[0][0], seen[4][0]
    features = full["mm_encoder_outputs"]["image"].pooler_output[0]
    assert torch.equal(kept["mm_encoder_outputs"]["image"].pooler_output[0], features[maps["indices"]])
    assert int((kept["input_ids"] == IMAGE).sum()) == n_keep == int((seen[5][0]["input_ids"] == IMAGE).sum())

    # the map is the head-mean attention of the last prompt token at the last pass
    visual = full["input_ids"][0] == IMAGE
    api.set_loops(vlm, 3)
    with torch.inference_mode(), api.record_loop_layers(vlm, [17], visual) as record:
        vlm.model(**full, use_cache=False)
    assert torch.allclose(record[17]["attn"][-1].mean(0), maps["scores"], atol=1e-3)

    rows = [json.loads(line) for line in next(out.glob("rows_*.jsonl")).read_text().splitlines()]
    assert [r["method"] for r in rows] == ["full", "keymap", "divprune"] and [r["n_vis"] for r in rows] == [12, 3, 3]
    assert api.keypatch_report(out, cfg).n.tolist() == [1]
    seen.clear()
    assert api.run_keypatch(vlm, [item], cfg, settings, out) == [] and not seen  # resumed
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *args: "other")
    try:
        api.run_keypatch(vlm, [item], cfg, settings, out)
        raise AssertionError("a second GPU type was accepted")
    except ValueError as error:
        assert "other" in str(error)


def test_noise_rerun_is_separate_resumes_and_reports(tmp_path, monkeypatch):
    vlm, cfg, settings = _vlm(), {**_cfg(), "batch_grouping": None}, _settings()
    items = _items(16)
    settings["noise"] = {**settings["noise"], "n_items": 12, "extra_sets": [], "grid_roots": [str(tmp_path)]}
    monkeypatch.setattr(noise_check, "load_gqa", lambda cfg, split, **kwargs: items)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *args: "stub")

    ### Step-1:- The first run, then the check
    first_dir = api.grid_dir(cfg, tmp_path)
    api.run_grid([vlm], items, cfg, first_dir, ks=[1.0])
    first = next(first_dir.glob("grid_*.jsonl")).read_text()
    out = tmp_path / "noise"
    assert api.run_noise_check(vlm, cfg, settings, ROOT, out, ["gqa"]) == []
    rows = [json.loads(line) for line in next((out / "gqa").glob("grid_*.jsonl")).read_text().splitlines()]
    assert len(rows) == 12 * 5 and {(r["rerun_id"], r["k"]) for r in rows} == {(1, 1.0)}
    assert next(first_dir.glob("grid_*.jsonl")).read_text() == first  # untouched
    meta = json.loads((out / "gqa" / "meta.json").read_text())
    assert meta["gpu_type"] == "stub" and meta["rerun"] == "reshuffled batches" and meta["complete"]

    ### Step-2:- A finished grid run and re-run compute nothing again
    assert api.run_grid([vlm], items, cfg, first_dir, ks=[1.0]) == (0, 0.0)
    assert api.run_grid([vlm], items, cfg, out / "gqa", rerun_id=1, only=items[:12], ks=[1.0]) == (0, 0.0)

    report = api.noise_report(cfg, settings, ROOT, out)
    assert report.set.tolist() == ["gqa"] and report.n.tolist() == [12] and report.flips_max.tolist() == [0]
    assert report.gain.tolist() == report.gain_rerun.tolist()
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *args: "other")
    assert api.run_noise_check(vlm, cfg, settings, ROOT, out, ["gqa"]) == ["gqa"]  # skipped


def test_hash_is_unchanged():
    extra = api.load_config(ROOT / "configs" / "extra_datasets.yaml")
    cfg = api.grid_config({**api.load_config(ROOT / "configs" / "mvp.yaml"),
                           "extra_benchmarks": extra["extra_benchmarks"], "batch_grouping": None,
                           "gpu_memory_fraction": None})
    assert api.config_hash(cfg) == "9a2efe447ebd"


def test_noise_extra_set_and_muirbench_paths(tmp_path, monkeypatch):
    """The extra-set re-run (batches cut from ctrl_train + dev) and the MuirBench repeat, with stub loaders."""
    vlm, cfg, settings = _vlm(), {**_cfg(), "batch_grouping": None}, _settings()
    items = [Item(item_id=i.item_id, benchmark="pope", split=split, image_id=i.image_id, image=i.image,
                  question=i.question, answers=("yes",), meta={"grader": "yesno", "choices": None})
             for split, group in (("ctrl_train", _items(8)), ("dev", _items(24)[8:])) for i in group]
    settings["noise"] = {**settings["noise"], "n_items": 10, "extra_sets": ["pope"], "extra_roots": [str(tmp_path)]}
    monkeypatch.setattr(noise_check, "load_extra_train", lambda cfg, name, **kwargs: items)
    # the stub config caps answers at 3 tokens: the extra and multi-image configs must too, or the hashes differ
    monkeypatch.setattr(noise_check, "grid_config", lambda c: {**api.grid_config(c), "max_new_tokens": 3})
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *args: "stub")
    first_dir = api.extra_dir(cfg, tmp_path) / "pope"
    api.run_grid([vlm], items, cfg, first_dir, only=items[8:], ks=[1.0])
    out = tmp_path / "noise"
    assert api.run_noise_check(vlm, cfg, settings, ROOT, out, ["pope"]) == []
    rows = [json.loads(line) for line in next((out / "pope").glob("grid_*.jsonl")).read_text().splitlines()]
    assert {r["item_id"] for r in rows} == {i.item_id for i in items[8:18]} and {r["split"] for r in rows} == {"dev"}
    assert api.noise_report(cfg, settings, ROOT, out).n.tolist() == [10]

    ### Step-2:- MuirBench: k = 1 only, rerun_id 1, the first run's items or nothing
    first = tmp_path / cfg["out_dir"] / "multiimage_b1"
    first.mkdir(parents=True)
    (first / f"rows_{api.config_hash(cfg)}.jsonl").write_text(json.dumps({"item_id": "a", "k": 1.0, "R": 1}) + "\n")
    calls = []
    monkeypatch.setattr(noise_check, "all_eval_hashes", lambda *args: [])
    monkeypatch.setattr(noise_check, "load_multiimage", lambda *args: _items(1))
    monkeypatch.setattr(noise_check, "run_multiimage", lambda *args, **kwargs: calls.append(kwargs) or 5)
    assert api.run_noise_check(vlm, cfg, settings, ROOT, out, ["muirbench"]) == ["muirbench"]  # other items
    monkeypatch.setattr(noise_check, "load_multiimage", lambda *args: [Item(**{**_items(1)[0].__dict__, "item_id": "a"})])
    assert api.run_noise_check(vlm, cfg, settings, ROOT, out, ["muirbench"]) == []
    assert calls == [{"ks": [1.0], "Rs": [1, 2, 3, 4, 5], "rerun_id": 1}]
