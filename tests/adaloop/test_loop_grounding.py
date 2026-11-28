"""Grounding capture on CPU: box -> patch mapping, token targets, decode-step attention on a tiny model, run/resume."""
import json

import pytest
import torch
from PIL import Image, ImageDraw
from test_loop_inspect import IMAGE, _cfg, _vlm

from adaloop import api
from adaloop.core.inspect.answer_tokens import kept_steps, target_tokens, token_texts
from adaloop.core.inspect.boxes import box_coverage, image_share, patch_grid, region_means
from adaloop.core.inspect.hooks import record_decode_attention
from adaloop.core.inspect.select import pick_extreme
from adaloop.orchestration import grounding_cases, loop_grounding
from adaloop.schemas.grounding import GroundingCase
from adaloop.schemas.items import Item
from utils.paths import find_repo_root

ROOT = find_repo_root()


def test_box_coverage_by_hand():
    # image 100 x 90 in patches of 40: grid 3 x 3, the last column 20 px and the last row 10 px of image
    assert patch_grid((100, 90), 40) == (3, 3)
    share = image_share((100, 90), 40)
    assert torch.allclose(share, torch.tensor([[1, 1, 0.5], [1, 1, 0.5], [0.25, 0.25, 0.125]]))
    # pixels x 40..60, y 0..40: half of patch (0, 1)
    cover = box_coverage([(0.4, 0.0, 0.6, 40 / 90)], (100, 90), 40)
    assert cover.flatten().nonzero().flatten().tolist() == [1] and cover[0, 1] == 0.5
    union = box_coverage([(0.0, 0.0, 0.4, 40 / 90), (0.0, 0.0, 0.4, 40 / 90)], (100, 90), 40)
    assert union[0, 0] == 1.0 and union.sum() == 1.0  # overlapping boxes count once
    assert box_coverage([(0.999, 0.999, 1.0, 1.0)], (100, 90), 40)[2, 2] > 0  # a tiny box still marks its patch
    z = torch.arange(18.0).reshape(9, 2)
    gold, rest = region_means(z, cover.flatten())
    assert gold.tolist() == [2.0, 3.0] and torch.allclose(rest, (z.sum(0) - z[1]) / 8)


def test_box_coverage_matches_the_image_processor():
    """The patches the real processor cuts from a white box are the patches `box_coverage` marks, row by row."""
    module = pytest.importorskip("transformers.models.inkling2.image_processing_inkling2")
    processor = module.Inkling2ImageProcessor()
    width, height = 300, 170
    image = Image.new("RGB", (width, height))
    box = (90, 50, 170, 90)  # pixels
    ImageDraw.Draw(image).rectangle((box[0], box[1], box[2] - 1, box[3] - 1), fill=(255, 255, 255))
    out = processor(images=image, return_tensors="pt")
    pixels, grid = out["pixel_values"], out["image_grid_thw"][0, 1:].tolist()
    unit = pixels.shape[1]
    assert grid == list(patch_grid((width, height), unit))
    white = (pixels > 0.99).all(dim=-1).float().mean(dim=(1, 2))  # share of white pixels per patch
    fractions = (box[0] / width, box[1] / height, box[2] / width, box[3] / height)
    assert torch.allclose(white, box_coverage([fractions], (width, height), unit).flatten(), atol=0.03)


def test_target_tokens_and_steps():
    texts = [" (", "90", "5", ",", " 305", ")", "<|end_message|>"]
    targets = target_tokens(texts, True)
    assert targets == {1: "x", 2: "x", 4: "y"}
    assert kept_steps(targets, len(texts)) == [0, 1, 2, 3, 4, 5]
    assert target_tokens([" (", "B", ")", "<|end_message|>"], False) == {1: "answer"}
    assert target_tokens(["none", "<|end_message|>"], True) == {0: "answer"}  # no numbers
    assert target_tokens(["<|end_message|>", "5"], True) == {} and kept_steps({}, 2) == [0]
    assert token_texts(lambda ids, skip_special_tokens: "".join(map(str, ids)), [1, 23]) == ["1", "23"]


def _sliding_vlm(window: int):
    vlm = _vlm()
    vlm.model.model.language_model.config.sliding_window_size = window
    # the numbers of a pointing answer: every generated token decodes to " <id>"
    vlm.processor.tokenizer.decode = lambda ids, skip_special_tokens=False: "".join(f" {int(i)}" for i in ids)
    return vlm


def test_decode_attention_equals_a_fresh_forward():
    """Every step's map equals the last row of a no-cache forward on prompt + tokens so far (sliding layer too)."""
    window = 8
    vlm = _vlm()
    for layer in vlm.model.model.language_model.layers:
        if getattr(layer.self_attn, "sliding_window", None):
            layer.self_attn.sliding_window = window
    vlm.model.config.text_config.sliding_window_size = window
    vlm.model.model.language_model.config.sliding_window_size = window
    cfg = {**_cfg(), "max_new_tokens": 3}
    item = Item(item_id="a", benchmark="gqa", split="dev", image_id="a", image=Image.new("RGB", (32, 24)),
                question="what?", answers=("x",))
    inputs = loop_grounding.ChunkInputs(vlm, [item], cfg).compressed(0, cfg["compressor"], 1.0)[0]
    visual = inputs["input_ids"][0] == IMAGE
    R, layers = 3, [10, 17]
    api.set_loops(vlm, R)
    with record_decode_attention(vlm, layers, visual, R) as record:
        gen = loop_grounding.generate_answers(vlm, [inputs], cfg)[0]
    n = len(gen.token_ids)
    assert n >= 2 and all(record[i]["calls"] == {"h": R * n, "attn": R * n} for i in layers)
    for step in range(n):
        ids = torch.cat([inputs["input_ids"], gen.token_ids[None, :step]], dim=1)
        fresh = {"input_ids": ids, "attention_mask": torch.ones_like(ids),
                 "mm_encoder_outputs": inputs["mm_encoder_outputs"]}
        mask = torch.cat([visual, torch.zeros(step, dtype=torch.bool)])
        with torch.inference_mode(), api.record_loop_layers(vlm, layers, mask) as full:
            vlm.model(**fresh, use_cache=False)
        for i in layers:
            h, attn = full[i]["h_last"][-1], full[i]["attn"][-1]
            assert torch.allclose(record[i]["h"][step], h, atol=1e-4), (i, step)
            assert torch.allclose(record[i]["attn"][step], attn, atol=1e-5), (i, step)
            seen = record[i]["in_window"][step]
            assert attn[:, ~seen].abs().max() == 0 if (~seen).any() else True
    sliding = 10 in vlm.model.model.language_model.config.local_layer_ids
    assert sliding and not record[10]["in_window"][0].all() and record[17]["in_window"][0].all()
    with pytest.raises(ValueError, match="shared"):
        with record_decode_attention(vlm, [3], visual, R):
            pass


def test_capture_run_resume_and_skip(tmp_path, monkeypatch, capsys):
    vlm, cfg = _sliding_vlm(64), _cfg()
    settings = api.load_config(ROOT / "configs" / "loop_grounding.yaml")
    side = vlm.processor.side  # the stub processor always cuts 3 x 4 patches
    item = Item(item_id="a", benchmark="screenspot", split="dev", image_id="a",
                image=Image.new("RGB", (4 * side, 3 * side)), question="where?", answers=("0", "0", "0.25", "0.3"),
                meta={"grader": "point", "choices": None})
    boxes = [tuple(float(v) for v in item.answers)]
    good = GroundingCase("screenspot", item, boxes, True, cfg)
    wrong_grid = Item(**{**item.__dict__, "item_id": "b", "image": Image.new("RGB", (side, side))})
    cases = [good, GroundingCase("screenspot", wrong_grid, boxes, True, cfg)]
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *args: "stub")
    out = tmp_path / "grounding"
    assert api.run_loop_grounding(vlm, cases, settings, out) == ["screenspot_b"]
    assert json.loads((out / "meta.json").read_text())["gpu_type"] == "stub"
    saved = torch.load(out / "items" / "screenspot_a.pt", weights_only=True)
    assert saved["grid_hw"] == [3, 4] and saved["box_mask"].shape == (12,) and saved["box_mask"][0] > 0
    assert saved["sliding"] == [True, True, False] and list(saved["passes"]) == [1, 2, 3, 4, 5]
    for run in saved["passes"].values():
        S = len(run["steps"])
        assert run["attn"].shape == (3, S, 4, 12) and run["attn_mean"].shape == (3, S, 12)
        assert run["attn"].dtype == torch.float16 and run["h"].shape == (3, S, 32)
        assert run["in_window"].shape == (3, S, 12)
        assert run["z_gold"].shape == run["z_rest"].shape == (3, 32) and run["patch_norm"].shape == (3, 12)
        assert run["predicts_role"][run["steps"].index(0)] == "x" and "y" in run["reads_role"]
        assert run["correct"] in (0.0, 1.0) and len(run["predicts"]) == len(run["reads"]) == S

    capsys.readouterr()
    assert api.run_loop_grounding(vlm, cases[:1], settings, out) == []
    assert "right at" not in capsys.readouterr().out  # resumed: nothing run again
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *args: "other")
    with pytest.raises(ValueError, match="other"):
        api.run_loop_grounding(vlm, cases[:1], settings, out)


def test_click_cases_and_failed_task(monkeypatch):
    cfg = api.load_config(ROOT / "configs" / "agentic_androidcontrol.yaml")
    image = Image.new("RGB", (100, 200))

    def step(episode, n, kind):
        action = {"action_type": kind, "x": 50, "y": 100, "direction": "down"}
        return Item(item_id=f"{episode}_{n}", benchmark="androidcontrol", split="probe", image_id=str(episode),
                    image=image, question="goal", answers=(kind,), question_type=kind,
                    meta={"episode_id": str(episode), "step": n + 1, "action": action, "size": (100, 200),
                          "box": [0.4, 0.4, 0.6, 0.6] if kind == "click" else None})

    episodes = [[step(1, 0, "click"), step(1, 1, "scroll"), step(1, 2, "click")], [step(2, 0, "click")]]
    cases = grounding_cases.click_cases(episodes, cfg, 3)
    assert [c.item.item_id for c in cases] == ["1_0", "2_0", "1_2"] and cases[0].pointing
    assert len(cases[2].call.turns) == 5  # gold history of two steps, then the current screen
    assert loop_grounding._grade(cases[0], "click(500,500)") == 1.0

    def broken(*args):
        raise OSError("not cached")

    monkeypatch.setitem(grounding_cases.CASES, "screenspot", broken)
    monkeypatch.setitem(grounding_cases.CASES, "vstar", lambda *args: [])
    monkeypatch.setitem(grounding_cases.CASES, "androidcontrol", lambda *args: cases)
    settings = api.load_config(ROOT / "configs" / "loop_grounding.yaml")
    assert api.load_grounding_cases(settings, _cfg(), ROOT) == cases


def test_pick_extreme():
    import pandas as pd

    settings = api.load_config(ROOT / "configs" / "loop_inspect.yaml")
    rows = [{"benchmark": "pope", "split": "dev", "item_id": name, "k": 1.0, "R": R, "rerun_id": 0, "pred": "x",
             "correct": float(pattern[R - 1])}
            for name, pattern in (("n", "00000"), ("m", "01111")) for R in range(1, 6)]
    table = pd.DataFrame(rows)
    assert pick_extreme(table, settings, "never_right")["item_id"] == "n"
    assert pick_extreme(table, settings, "always_right") is None


def test_agentic_case_and_vstar_boxes(monkeypatch):
    vlm = _sliding_vlm(64)
    side = vlm.processor.side
    image = Image.new("RGB", (4 * side, 3 * side))
    cfg = {**api.load_config(ROOT / "configs" / "agentic_vstar.yaml"), "max_new_tokens": 3}
    item = Item(item_id="7", benchmark="vstar", split="probe", image_id="7", image=image,
                question="which?\n(A) a\n(B) b",
                answers=("A",), question_type="c",
                meta={"choices": ["a", "b"], "boxes": [[side, 0, side, side]], "size": (4 * side, 3 * side)})
    monkeypatch.setattr(grounding_cases, "_agentic_source", lambda settings, root: (cfg, [], {}))
    monkeypatch.setattr(grounding_cases, "load_vstar", lambda cfg, hashes, dedupe, n: [item][:n])
    [case] = grounding_cases.vstar_cases({}, {}, ROOT, 64)
    assert case.boxes == [(0.25, 0.0, 0.5, 1 / 3)] and case.call.mode == "direct" and not case.pointing
    capture = loop_grounding.capture_grounding(vlm, case, api.load_config(ROOT / "configs" / "loop_grounding.yaml"))
    assert capture["box_mask"].reshape(3, 4)[0, 1] == 1.0 and capture["box_mask"].sum() == 1.0
    assert capture["passes"][5]["targets"] == {0: "answer"} and capture["passes"][5]["steps"][:2] == [0, 1]
