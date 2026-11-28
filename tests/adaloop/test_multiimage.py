"""Multi-image probe with a stub model and tiny images: selection, per-image pruning, run and resume."""
import io
import json
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from PIL import Image
from transformers import BatchFeature
from transformers.modeling_outputs import BaseModelOutputWithPooling

from adaloop import api
from adaloop.core.controller.synthetic import SYNTHETIC_PARAMS
from adaloop.core.model.conversation import interleaved_content
from adaloop.orchestration import multiimage
from adaloop.schemas.items import Item
from adaloop.schemas.vlm import GenerationResult
from utils.paths import find_repo_root

ROOT = find_repo_root()
IMAGE = 1


class Processor:
    """One placeholder per 8x8 pixel cell of an image, one id per text character; features encode the pixels."""

    def __init__(self):
        self.tokenizer = lambda text, add_special_tokens=False: {"input_ids": [100 + ord(c) for c in text]}

    def apply_chat_template(self, messages, **kwargs):
        ids, grids, pixels = [], [], []
        for message in messages:
            for part in message["content"]:
                if part["type"] == "text":
                    ids += [100 + ord(c) for c in part["text"]]
                    continue
                w, h = part["image"].size
                grids.append([1, h // 8, w // 8])
                n = (h // 8) * (w // 8)
                ids += [IMAGE] * n
                torch.manual_seed(w * 1000 + h)
                pixels.append(torch.randn(n, 4))
        ids = torch.tensor([ids])
        return BatchFeature({"input_ids": ids, "attention_mask": torch.ones_like(ids),
                             "image_grid_thw": torch.tensor(grids), "pixel_values": torch.cat(pixels)})


def _vlm():
    def features(pixel_values, image_grid_thw, return_dict=True):
        return BaseModelOutputWithPooling(pooler_output=pixel_values.split(image_grid_thw.prod(-1).tolist()))

    language = SimpleNamespace(get_input_embeddings=lambda: None, config=SimpleNamespace(hidden_size=4))
    model = SimpleNamespace(
        device="cpu", model=SimpleNamespace(get_image_features=features, language_model=language),
        config=SimpleNamespace(image_token_id=IMAGE, vision_config=SimpleNamespace(
            hidden_size=8, num_attention_heads=2, spatial_merge_size=2)))
    return SimpleNamespace(model=model, processor=Processor(), devices=None)


def _answer(vlm, inputs_list, cfg, batched=False):
    assert cfg["max_new_tokens"] == 64 and not batched
    ids = torch.tensor([5, 6])
    return [GenerationResult(token_ids=ids, text="B", raw_text=" B", n_input_tokens=1, n_visual_tokens=1,
                             hit_limit=False, ttft_s=0.1, generate_s=0.2, peak_mem_gb=None, n_think_tokens=0,
                             n_answer_tokens=2) for _ in inputs_list]


def _png(width: int, sigma: int) -> dict:
    buffer = io.BytesIO()
    Image.effect_noise((width, 24), sigma).convert("RGB").save(buffer, "PNG")
    return {"bytes": buffer.getvalue(), "path": None}


def _cfg(tmp_path) -> dict:
    rows = {"idx": [], "task": [], "question": [], "options": [], "answer": [], "image_list": []}
    for i, n in enumerate([2, 3, 4, 5, 2, 1, 3]):  # 5 and 1 images are not eligible
        rows["idx"].append(str(i))
        rows["task"].append("t")
        rows["question"].append("<image> which?")
        rows["options"].append(["<image>"] * (n - 1) + ["none"])
        rows["answer"].append("B")
        rows["image_list"].append([_png(32 + 8 * j, 60 + i) for j in range(n)])
    pq.write_table(pa.table(rows), tmp_path / "test.parquet")  # images as {bytes, path}, as the Hub stores them
    cfg = api.grid_config(api.load_config(ROOT / "configs" / "multiimage.yaml"))
    return {**cfg, "multiimage": {**cfg["multiimage"], "repo": str(tmp_path), "files": ["test.parquet"], "n_items": 3}}


def test_hash_is_the_grids():
    mvp, mine = (api.load_config(ROOT / "configs" / name) for name in ("mvp.yaml", "multiimage.yaml"))
    assert api.config_hash(api.grid_config(mine)) == api.config_hash(api.grid_config(mvp))


def test_interleave():
    a, b = Image.new("RGB", (8, 8)), Image.new("RGB", (16, 8))
    content = interleaved_content("x <image> y <image>", [a, b])
    assert [p["type"] for p in content] == ["text", "image", "text", "image"] and content[3]["image"] is b
    assert [p["type"] for p in interleaved_content("x", [a, b])] == ["image", "image", "text"]


def test_load_run_resume(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    dedupe = {"phash_max": -1, "dhash_max": -1}
    items = api.load_multiimage(cfg, [], dedupe)
    assert [i.item_id for i in items] == [i.item_id for i in api.load_multiimage(cfg, [], dedupe)]
    assert len(items) == 3 and all(2 <= len(i.meta["images"]) <= 4 for i in items)
    with pytest.raises(ValueError, match="add shards"):  # everything is "near" an eval image
        api.load_multiimage(cfg, [(0, 0)], {"phash_max": 64, "dhash_max": 64})

    monkeypatch.setattr(multiimage, "generate_answers", _answer)
    monkeypatch.setattr(multiimage, "set_loops", lambda vlm, R: None)
    monkeypatch.setattr(multiimage, "cost_params", lambda model: SYNTHETIC_PARAMS)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *args: "stub")
    out = tmp_path / "run"
    assert api.run_multiimage(_vlm(), items, cfg, out) == 3 * 15
    path = next(out.glob("rows_*.jsonl"))
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row in rows:
        assert row["n_vis"] == [max(1, int(n * row["k"])) for n in row["n_vis_full"]]
        assert row["n_images"] == len(row["n_vis"]) >= 2 and row["correct"] == 1.0 and row["flops_total"] > 0
    check = json.loads((out / "meta.json").read_text())["check"]
    assert check["max_abs_feature_diff_alone"] == [0.0] * len(check["n_vis_full"])
    assert min(check["kept_overlap_alone"]) == 1.0

    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[:-2]) + "\n" + lines[-2][:20])
    assert api.run_multiimage(_vlm(), items, cfg, out) == 2
    assert len(path.read_text().splitlines()) == 45
    assert len(api.multiimage_table(out, cfg)) == 15

    # the repeat of validation-1: only k = 1, marked, under the same hash, first-run file untouched
    before, again = path.read_text(), tmp_path / "again"
    assert api.run_multiimage(_vlm(), items, cfg, again, ks=[1.0], Rs=[1, 3], rerun_id=1) == 6
    repeat = [json.loads(line) for line in next(again.glob("rows_*.jsonl")).read_text().splitlines()]
    assert next(again.glob("rows_*.jsonl")).name == path.name and path.read_text() == before
    assert {(r["k"], r["rerun_id"]) for r in repeat} == {(1.0, 1)} and "rerun_id" not in rows[0]
    assert api.run_multiimage(_vlm(), items, cfg, again, ks=[1.0], Rs=[1, 3], rerun_id=1) == 0


def test_tiny_real_model_takes_two_pruned_images():
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Inkling2LoopConfig"):
        pytest.skip("this transformers has no inkling2_loop")
    text = dict(hidden_size=32, num_hidden_layers=24, vocab_size=100, unpadded_vocab_size=100, num_attention_heads=4,
                num_key_value_heads=2, head_dim=8, swa_head_dim=8, swa_num_attention_heads=4,
                swa_num_key_value_heads=2, sliding_window_size=8, intermediate_size=16, n_routed_experts=4,
                num_experts_per_tok=2, gate_rank=4, d_rel=4, rel_extent=16, pad_token_id=0, eos_token_id=2,
                loop_layer_index_start=6, loop_layer_index_end=18, loop_num_passes=3,
                local_layer_ids=[i for i in range(24) if i % 6 != 5])
    vision = dict(hidden_size=16, num_hidden_layers=1, num_attention_heads=2, text_hidden_size=32,
                  projection_hidden_dim=32)
    torch.manual_seed(0)
    config = transformers.Inkling2LoopConfig(text_config=text, vision_config=vision, image_token_id=99)
    model = transformers.Inkling2LoopForConditionalGeneration(config).eval()
    for param in model.parameters():  # an untrained config leaves some weights uninitialised
        torch.nn.init.normal_(param, std=0.02)
    vlm = SimpleNamespace(model=model, devices=None)
    grid = torch.tensor([[1, 3, 4], [1, 2, 2]])
    side = config.vision_config.patch_size * config.vision_config.spatial_merge_size
    pixels = torch.rand(16, side, side, config.vision_config.num_channels)
    ids = torch.tensor([[5, 6] + [99] * 12 + [7] + [99] * 4 + [8, 9]])
    inputs = {"input_ids": ids, "attention_mask": torch.ones_like(ids), "image_grid_thw": grid, "pixel_values": pixels}
    item = Item(item_id="1", benchmark="muirbench", split="probe", image_id="1", image=Image.new("RGB", (8, 8)),
                question="q", answers=("A",))
    cfg = api.grid_config(api.load_config(ROOT / "configs" / "multiimage.yaml"))
    with torch.inference_mode():
        outputs = api.extract_visual_tokens(vlm, inputs)[1]
        packed, infos = multiimage.compress_per_image(vlm, inputs, outputs, item, 0.5, cfg)
        assert [i["n_vis"] for i in infos] == [6, 2] and [i["grid_hw"] for i in infos] == [(3, 4), (2, 2)]
        assert packed["input_ids"][0].tolist() == [5, 6] + [99] * 6 + [7] + [99] * 2 + [8, 9]
        assert model(**packed, use_cache=False).logits.shape[1] == packed["input_ids"].shape[1]
        full = multiimage.compress_per_image(vlm, inputs, outputs, item, 1.0, cfg)[0]
        assert torch.allclose(model(**full, use_cache=False).logits, model(**inputs, use_cache=False).logits, atol=1e-5)
