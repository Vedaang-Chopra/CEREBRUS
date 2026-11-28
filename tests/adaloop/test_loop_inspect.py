"""Loop inspection on a tiny random Inkling2Loop model (CPU): hooks, passes, run, save and load, selection."""
import json
from types import SimpleNamespace

import matplotlib.pyplot as plt
import pandas as pd
import pytest
import torch
from PIL import Image
from transformers import BatchFeature

from adaloop import api
from adaloop.core.inspect.select import select_inspect
from adaloop.orchestration import loop_inspect, loop_tasks
from adaloop.schemas.items import Item
from utils.paths import find_repo_root

ROOT = find_repo_root()
IMAGE = 99


class Tokenizer:
    """One id per character (below 90); every special token is an id the tiny vocabulary can hold."""

    unk_token_id = -1

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [10 + ord(c) % 80 for c in text[:6]]}

    def decode(self, ids):
        return f"t{ids[0]}"

    def convert_tokens_to_ids(self, token):
        return {"<|end_message|>": 91, "<|content_text|>": 92, "<|content_thinking|>": 93}.get(token, 94)


class Processor:
    def __init__(self, side: int, channels: int):
        self.tokenizer, self.side, self.channels = Tokenizer(), side, channels

    def apply_chat_template(self, messages, **kwargs):
        h, w = 3, 4  # merged units of each image
        n = max(1, sum(isinstance(p, dict) and p.get("type") == "image"
                       for m in messages if isinstance(m["content"], list) for p in m["content"]))
        ids = torch.tensor([[5, 6] + [IMAGE] * (h * w * n) + [7, 8, 9]])
        torch.manual_seed(1)
        pixels = torch.rand(h * w * n, self.side, self.side, self.channels)
        return BatchFeature({"input_ids": ids, "attention_mask": torch.ones_like(ids),
                             "image_grid_thw": torch.tensor([[1, h, w]] * n), "pixel_values": pixels})

    def decode(self, ids, skip_special_tokens=False):
        return " ".join(str(int(i)) for i in ids)


def _vlm():
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Inkling2LoopConfig"):
        pytest.skip("this transformers has no inkling2_loop")
    text = dict(hidden_size=32, num_hidden_layers=24, vocab_size=100, unpadded_vocab_size=100, num_attention_heads=4,
                num_key_value_heads=2, head_dim=8, swa_head_dim=8, swa_num_attention_heads=4,
                swa_num_key_value_heads=2, sliding_window_size=64, intermediate_size=16, n_routed_experts=4,
                num_experts_per_tok=2, gate_rank=4, d_rel=4, rel_extent=64, pad_token_id=0, eos_token_id=2,
                loop_layer_index_start=6, loop_layer_index_end=18, loop_num_passes=3,
                local_layer_ids=[i for i in range(24) if i % 6 != 5])
    vision = dict(hidden_size=16, num_hidden_layers=1, num_attention_heads=2, text_hidden_size=32,
                  projection_hidden_dim=32)
    torch.manual_seed(0)
    config = transformers.Inkling2LoopConfig(text_config=text, vision_config=vision, image_token_id=IMAGE)
    model = transformers.Inkling2LoopForConditionalGeneration(config).eval()
    for param in model.parameters():  # an untrained config leaves some weights uninitialised
        torch.nn.init.normal_(param, std=0.02)
    model.generation_config.pad_token_id, model.generation_config.eos_token_id = 0, 2
    side = config.vision_config.patch_size * config.vision_config.spatial_merge_size
    return SimpleNamespace(model=model, processor=Processor(side, config.vision_config.num_channels), devices=None)


def _cfg():
    cfg = api.grid_config(api.load_config(ROOT / "configs" / "mvp.yaml"))
    return {**cfg, "max_new_tokens": 3}


def _record(item_id, split="dev"):
    return {"benchmark": "gqa", "split": split, "item_id": item_id, "pattern": "01111", "grid_pred": {"1": "x"}}


def test_run_save_load(tmp_path, monkeypatch):
    vlm, cfg = _vlm(), _cfg()
    settings = api.load_config(ROOT / "configs" / "loop_inspect.yaml")
    items = [Item(item_id=i, benchmark="gqa", split="dev", image_id=i, image=Image.new("RGB", (32, 24)),
                  question="what?", answers=("x",)) for i in ("a", "b")]
    monkeypatch.setitem(loop_inspect.LOADERS, "gqa", lambda cfg, split, **kwargs: items)
    records = {"inspect": [_record("a")], "summary": [_record("b")]}
    out = api.run_loop_inspect(vlm, records, cfg, settings, ROOT, tmp_path / "run", all_layers=True)
    saved = api.load_loop_inspect(out)
    assert saved["meta"]["shared_layers"] == list(range(6, 18)) and saved["meta"]["hidden_size"] == 32
    capture = saved["items"]["gqa_dev_a"]
    layers = capture["layers"]
    assert list(layers) == list(range(6, 18)) and capture["last_layer"] == 17 and capture["grid_hw"] == [3, 4]
    last = layers[17]
    assert last["h_last"].shape == (5, 32) and last["attn"].shape == (5, 12) and last["change"].shape == (4, 12)
    assert last["attn_heads"].shape == (5, 4, 12) and last["h_last"].dtype == torch.float16
    assert max(capture["pass_rel_diff"]) < 1e-5 and len(capture["preds"]) == 5
    assert (capture["readout"]["kl_last"][-1].abs() < 1e-6) and capture["readout"]["kl_prev"][1:].isfinite().all()
    assert (last["vis_mass"] > 0).all() and (last["vis_mass"] < 1).all()
    assert saved["images"]["gqa_dev_a"].exists() and list(saved["summary"][0]["layers"]) == [17]

    ### tables and figures draw from the saved tensors
    image = Image.open(saved["images"]["gqa_dev_a"])
    assert len(api.vector_table(capture)) == 5 and len(api.readout_table(capture)) == 5
    assert list(api.answers_table([capture])["same"])[1:] == [None] * 4
    assert len(api.summary_table(saved["summary"])) == 5
    for figure in (api.plot_pass_vectors(capture), api.plot_pass_geometry(capture), api.plot_readout(capture),
                   api.plot_attention(capture, image), api.plot_attention(capture, image, head=0),
                   api.plot_patch_change(capture, image), api.plot_layers(capture),
                   api.plot_inspect_summary(api.summary_table(saved["summary"]))):
        figure.canvas.draw()
        plt.close(figure)

    ### the hooks agree with the ones the grid features use
    inputs = loop_inspect.ChunkInputs(vlm, items[:1], cfg).compressed(0, cfg["compressor"], 1.0)[0]
    mask = inputs["input_ids"][0] == IMAGE
    api.set_loops(vlm, 5)
    with torch.inference_mode(), api.record_pass_states(vlm) as states, api.record_attention_mass(vlm, mask) as mass:
        vlm.model(**inputs, use_cache=False)
    assert torch.allclose(torch.stack(states), last["h_last"].float(), atol=1e-3)
    assert torch.allclose(torch.tensor(mass), last["vis_mass"], atol=1e-5)


def test_select_refuses_test_and_picks_patterns(tmp_path):
    settings = api.load_config(ROOT / "configs" / "loop_inspect.yaml")
    rows = [{"benchmark": "gqa", "split": split, "item_id": name, "k": 1.0, "R": R, "rerun_id": 0,
             "pred": "x", "correct": float(pattern[R - 1])}
            for split, name, pattern in (("dev", "n", "00111"), ("dev", "a", "11111"), ("ctrl_train", "z", "00000"),
                                         ("test", "t", "01111")) for R in range(1, 6)]
    picked = select_inspect(pd.DataFrame(rows), settings)
    assert [r["item_id"] for r in picked] == ["n", "a", "z"] and picked[0]["pattern"] == "00111"
    path = tmp_path / "list.json"
    path.write_text(json.dumps({"inspect": [_record("t", "test")], "summary": []}))
    with pytest.raises(ValueError, match="test"):
        api.loop_items(settings, _cfg(), ROOT, path)


def test_committed_list_and_hash():
    cfg = api.grid_config(api.load_config(ROOT / "configs" / "mvp.yaml"))
    assert api.config_hash(cfg) == "9a2efe447ebd"
    records = api.loop_items(api.load_config(ROOT / "configs" / "loop_inspect.yaml"), cfg, ROOT)
    assert len(records["inspect"]) == 3 and len(records["summary"]) == 32


def test_task_capture_multiimage_skip_and_resume(tmp_path, monkeypatch, capsys):
    vlm, cfg = _vlm(), _cfg()
    settings = api.load_config(ROOT / "configs" / "loop_inspect.yaml")
    images = [Image.new("RGB", (32, 24)) for _ in range(2)]
    items = {"gqa": Item(item_id="a", benchmark="gqa", split="dev", image_id="a", image=images[0], question="what?",
                         answers=("x",)),
             "muirbench": Item(item_id="m", benchmark="muirbench", split="probe", image_id="m", image=images[0],
                               question="<image> or <image>?", answers=("A",),
                               meta={"images": images, "choices": ["a", "b"]})}

    def load(record, cfg, root):
        if record["task"] == "broken":
            raise ValueError("no data")
        return items[record["task"]], cfg

    monkeypatch.setattr(loop_tasks, "load_task_item", load)
    records = [{**_record("a"), "task": "gqa", "source": "grid", "label": "needs_loop"},
               {**_record("z"), "task": "broken", "source": "grid", "label": "other"},
               {**_record("m", "probe"), "benchmark": "muirbench", "task": "muirbench", "source": "multiimage",
                "label": "needs_loop"}]
    out = tmp_path / "tasks"
    assert api.run_loop_tasks(vlm, records, cfg, settings, ROOT, out) == ["broken"]
    saved = api.load_loop_inspect(out)
    assert list(saved["tasks"]) == ["gqa_dev_a", "muirbench_probe_m"] and saved["items"] == {}
    multi = saved["tasks"]["muirbench_probe_m"]
    assert multi["grid_hw"] == [[3, 4], [3, 4]] and multi["n_vis"] == 24 and multi["task"] == "muirbench"
    assert saved["tasks"]["gqa_dev_a"]["grid_hw"] == [3, 4] and (out / "items" / "muirbench_probe_m_1.jpg").exists()
    ### one sample for the notebook: picked by task, images split per patch grid
    assert list(api.loop_samples(saved)["images"]) == [1, 2]
    name, capture, shown = api.pick_sample(saved, "muirbench")
    assert name == "muirbench_probe_m" and capture["label"] == "needs_loop" and len(shown) == 2
    flat = torch.arange(24).repeat(5, 1)  # the second image's tokens follow the first's
    first, second = api.split_by_image(flat, capture["grid_hw"])
    assert first.shape == second.shape == (5, 3, 4) and first[0, 0, 0] == 0 and second[0, 0, 0] == 12
    assert len(api.item_answers(capture)) == 5
    for figure in (api.plot_item_images(capture, shown), api.plot_attention(capture, shown),
                   api.plot_attention(capture, shown, head=0), api.plot_patch_change(capture, shown),
                   api.plot_top_tokens(capture), api.plot_task_signals(api.loop_task_table(saved))):
        figure.canvas.draw()
        plt.close(figure)
    with pytest.raises(ValueError, match="no saved item"):
        api.pick_sample(saved, "pope")

    capsys.readouterr()
    api.run_loop_tasks(vlm, records, cfg, settings, ROOT, out)
    assert capsys.readouterr().out.count("already saved") == 2

    ### summary: only what summary.pt lacks is computed
    monkeypatch.setitem(loop_inspect.LOADERS, "gqa", lambda cfg, split, **kwargs: [items["gqa"]])
    assert api.run_loop_summary(vlm, [_record("a")], cfg, settings, ROOT, out) == 1
    assert api.run_loop_summary(vlm, [_record("a")], cfg, settings, ROOT, out) == 0
    saved = api.load_loop_inspect(out)
    assert saved["meta"]["n_summary"] == 1 and len(saved["summary"]) == 1 and len(saved["tasks"]) == 2
    assert set(api.loop_task_table(saved)["group"]) == {"gqa", "muirbench", "summary set (1)"}

    ### a summary item is selectable by name: slim, no saved image; a task item of the same name comes first
    assert list(api.loop_samples(saved)["source"]) == ["task", "task"]
    slim = {**saved["summary"][0], "item_id": "never", "pattern": "00000"}
    both = {**saved, "summary": saved["summary"] + [slim]}
    table = api.loop_samples(both)
    assert list(table["label"])[-1] == "never_right" and list(table["source"])[-1] == "summary"
    name, capture, shown = api.pick_sample(both, "muirbench", "gqa_dev_never")  # a name overrides the task
    assert name == "gqa_dev_never" and shown is None and len(api.missing_plots(capture)) == 3
    assert api.missing_plots(saved["tasks"]["gqa_dev_a"]) == ["Step-8 other shared layers (layer 17 only)"]
    canvas, found = api.sample_images({**capture, "item_id": "not-an-id"}, cfg)
    assert not found and canvas[0].size == (4 * 32, 3 * 32)
    for figure in (api.plot_attention(capture, canvas), api.plot_patch_change(capture, canvas),
                   api.plot_readout(capture), api.plot_item_images(capture, canvas)):
        figure.canvas.draw()
        plt.close(figure)

    ### an item listed in meta.json whose files are not copied yet is left out
    (out / "items" / "gqa_dev_a.pt").unlink()
    assert list(api.load_loop_inspect(out)["tasks"]) == ["muirbench_probe_m"]


def test_committed_task_list():
    records = json.loads((ROOT / "configs" / "loop_inspect_tasks.json").read_text())["tasks"]
    assert len(records) == 33 and {r["split"] for r in records} == {"dev", "probe"}
    for task in {r["task"] for r in records}:  # needs_loop first (`--per-task 1` is the old list), then the extremes
        own = [(r["label"], r["pattern"]) for r in records if r["task"] == task]
        assert [label for label, _ in own] == ["needs_loop", "never_right", "always_right"], task
        assert (own[1][1], own[2][1]) == ("00000", "11111")
    cfg = api.grid_config(api.load_config(ROOT / "configs" / "mvp.yaml"))
    for name in {r["config"] for r in records if "config" in r}:
        assert api.config_hash(api.grid_config(api.load_config(ROOT / name))) == api.config_hash(cfg)
