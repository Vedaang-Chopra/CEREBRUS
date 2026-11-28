"""Offline agentic tasks with synthetic rows and a stub model: graders, history, run, resume and tables."""
import json

import pandas as pd
import pytest
import torch
from PIL import Image
from test_multiimage import _vlm

from adaloop import api
from adaloop.core.controller.synthetic import SYNTHETIC_PARAMS
from adaloop.core.eval import actions
from adaloop.orchestration import agentic
from adaloop.schemas.vlm import GenerationResult
from utils.paths import find_repo_root

ROOT = find_repo_root()
NO_DEDUPE = {"phash_max": -1, "dhash_max": -1}


def _cfg(task: str, repo, n_items: int) -> dict:
    cfg = api.load_config(ROOT / "configs" / f"agentic_{task}.yaml")
    return {**cfg, "agentic": {**cfg["agentic"], "repo": str(repo), "n_items": n_items}}


def _stub(monkeypatch, reply) -> None:
    def answer(vlm, inputs_list, cfg, batched=False):
        assert cfg["max_new_tokens"] in (32, 48) and not batched
        text = reply(inputs_list[0])
        return [GenerationResult(token_ids=torch.tensor([5, 6]), text=text, raw_text=f" {text}<|end_message|>",
                                 n_input_tokens=1, n_visual_tokens=1, hit_limit=False, ttft_s=0.1, generate_s=0.2,
                                 peak_mem_gb=None, n_think_tokens=0, n_answer_tokens=2)]

    monkeypatch.setattr(agentic, "generate_answers", answer)
    monkeypatch.setattr(agentic, "set_loops", lambda vlm, R: None)
    monkeypatch.setattr(agentic, "cost_params", lambda model: SYNTHETIC_PARAMS)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *args: "stub")


def _android_repo(path) -> None:
    acts = [{"action_type": "open_app", "app_name": "Zoho Meeting"}, {"action_type": "click", "x": 50, "y": 100},
            {"action_type": "scroll", "direction": "down"}]
    rows = []
    for episode in (0, 20, 40):
        (path / "images" / f"episode_{episode}").mkdir(parents=True)
        for step, action in enumerate(acts):
            name = f"images/episode_{episode}/step_{step}.png"
            Image.effect_noise((32, 64), 50 + episode + step).convert("RGBA").save(path / name)
            box = {"target_bbox": [40, 90, 60, 110]} if action["action_type"] == "click" else None
            rows.append({"episode_id": episode, "step_idx": step, "total_steps": 3, "goal": f"goal {episode}",
                         "instruction": "SECRET", "action": action, "screenshot": name, "screenshot_width": 100,
                         "screenshot_height": 200, "grounding": box})
    (path / "steps.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_action_graders():
    box = [0.4, 0.45, 0.6, 0.55]
    click = {"action_type": "click", "x": 50, "y": 100}
    assert actions.format_action(click, 100, 200) == "click(500,500)"
    for pred, action, want in (
        ("click(500,500)", click, 1), ("click(900,500)", click, 0), ("long_press(500,500)", click, 0),
        (None, click, 0), ("click(500)", click, 0), ("scroll(Down)", {"action_type": "scroll", "direction": "down"}, 1),
        ("scroll(up)", {"action_type": "scroll", "direction": "down"}, 0),
        ('type("Welsh  Cakes")', {"action_type": "input_text", "text": "Welsh cakes"}, 1),
        ('type("a (b)")', {"action_type": "input_text", "text": "a (b)"}, 1),
        ('open_app("zoho meeting")', {"action_type": "open_app", "app_name": "Zoho Meeting"}, 1),
        ("wait()", {"action_type": "wait"}, 1), ("wait", {"action_type": "wait"}, 1),
        ("navigate_back()", {"action_type": "navigate_home"}, 0),
    ):
        assert actions.grade_action(actions.parse_action(pred), action, box) == want, (pred, action)


def test_zoom_rules():
    boxes, size = [[751, 1819, 195, 224]], (1500, 2250)
    crop = actions.gold_crop(boxes, size, 2.0, 448)
    assert crop == (624, 1707, 1072, 2155)
    assert actions.check_zoom(actions.parse_zoom(actions.format_zoom(crop, size)), boxes, size, 0.25)["zoom_hit"]
    assert actions.gold_crop([[0, 0, 10, 10]], (300, 200), 2.0, 448) == (0, 0, 300, 200)
    whole = actions.check_zoom(actions.parse_zoom("zoom(0,0,1000,1000)"), boxes, size, 0.25)
    assert whole["zoom_contains"] and not whole["zoom_hit"]
    assert actions.parse_zoom("zoom(5,5,1,1)") is None and actions.parse_zoom("B") is None
    with pytest.raises(ValueError, match="x, y, w, h"):
        actions.gold_crop([[200, 0, 200, 10]], (300, 200), 2.0, 448)


def test_hashes():
    mvp = api.load_config(ROOT / "configs" / "mvp.yaml")
    assert api.config_hash(api.grid_config(mvp)) == "9a2efe447ebd" and api.grid_config(mvp)["max_new_tokens"] == 64
    cfg = api.load_config(ROOT / "configs" / "agentic_androidcontrol.yaml")
    assert cfg["k_grid"] == [0.25, 0.5, 1.0] and cfg["R_grid"] == [1, 2, 3, 4, 5] and cfg["max_new_tokens"] == 48
    more = {**cfg, "k_grid": [1.0], "agentic": {**cfg["agentic"], "n_items": 128}}
    assert api.agentic_hash(cfg) == api.agentic_hash(more) != api.config_hash(api.grid_config(mvp))
    assert api.agentic_hash(cfg) != api.agentic_hash({**cfg, "max_new_tokens": 32})


def test_android_run_resume(tmp_path, monkeypatch):
    _android_repo(tmp_path)
    cfg = {**_cfg("androidcontrol", tmp_path, 2), "k_grid": [1.0]}
    episodes = api.load_androidcontrol(cfg, [], NO_DEDUPE)
    assert [e[0].image_id for e in episodes] == [api.load_androidcontrol(cfg, [], NO_DEDUPE, 1)[0][0].image_id,
                                                 episodes[1][0].image_id]
    with pytest.raises(ValueError, match="survive"):
        api.load_androidcontrol(cfg, [(0, 0)], {"phash_max": 64, "dhash_max": 64})
    units = [api.android_calls(episode, cfg) for episode in episodes]
    last = units[0][2].turns
    assert [role for role, _, _ in last] == ["user", "assistant", "user", "assistant", "user"]
    assert [text for role, text, _ in last if role == "assistant"] == [
        'ANSWER: open_app("Zoho Meeting")', "ANSWER: click(500,500)"]
    assert [len(images) for _, _, images in last] == [0, 0, 0, 0, 1] and "goal" in last[0][1]
    assert "SECRET" not in str([call.turns for calls in units for call in calls])

    _stub(monkeypatch, lambda inputs: "click(500,500)")
    out = tmp_path / "run"
    assert api.n_answers(units, cfg) == 30 == api.run_agentic(_vlm(), units, cfg, out)
    path = next(out.glob("rows_*.jsonl"))
    rows = pd.DataFrame([json.loads(line) for line in path.read_text().splitlines()])
    assert (rows.correct == (rows.step == 2)).all() and (rows.kv_tokens == rows.n_input + 1).all()
    assert (rows.flops_total > 0).all() and rows.n_vis.map(len).eq(1).all()
    table = api.agentic_table(out, cfg)
    assert table.R.tolist() == [1, 2, 3, 4, 5] and table.acc.round(2).eq(33.33).all() and (table.n_steps == 6).all()
    per_episode = pd.read_csv(out / "agentic_episodes.csv")
    assert len(per_episode) == 10 and (per_episode.output_tokens == 6).all()
    assert len(pd.read_csv(out / "agentic_steps.csv")) == 15

    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[:-2]) + "\n" + lines[-2][:20])
    assert api.run_agentic(_vlm(), units, cfg, out) == 2
    # more cells later go into the same file
    assert api.run_agentic(_vlm(), units, {**cfg, "k_grid": [0.5, 1.0]}, out) == 30
    pruned = [json.loads(line) for line in path.read_text().splitlines()][30:]
    assert all(row["n_vis"] == [max(1, int(row["n_vis_full"][0] * 0.5))] for row in pruned)


def test_vstar_run(tmp_path, monkeypatch):
    (tmp_path / "a").mkdir()
    rows = []
    for number in range(3):
        name = f"a/{number}.jpg"
        Image.effect_noise((640, 480), 40 + number).convert("RGB").save(tmp_path / name)
        (tmp_path / f"a/{number}.json").write_text(json.dumps({"bbox": [[100, 100, 40, 40]]}))
        rows.append({"image": name, "question_id": str(number), "category": "direct_attributes", "label": "B",
                     "text": "Color?\n(A) red\n(B) blue\nAnswer with the option's letter from the given choices directly."})
    (tmp_path / "test_questions.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    cfg = {**_cfg("vstar", tmp_path, 2), "k_grid": [1.0], "R_grid": [1, 3], "res_px": 128}
    items = api.load_vstar(cfg, [], NO_DEDUPE)
    assert items[0].meta["choices"] == ["red", "blue"]
    units = [api.vstar_calls(item, cfg) for item in items]
    direct, first, second = units[0]
    assert "zoom" not in direct.turns[0][1] and "zoom(" in first.turns[0][1]
    assert second.turns[1][1].startswith("ANSWER: zoom(") and second.turns[2][2][0].size == (448, 448)

    # the zoom prompt is longer than the control's; the crop turn has two images
    def reply(inputs):
        return "B" if len(inputs["input_ids"][0]) < 0 else "zoom(0,0,400,400)"

    _stub(monkeypatch, reply)
    out = tmp_path / "run"
    assert api.run_agentic(_vlm(), units, cfg, out) == 12
    saved = [json.loads(line) for line in next(out.glob("rows_*.jsonl")).read_text().splitlines()]
    assert {row["n_images"] for row in saved if (row["mode"], row["step"]) == ("zoom", 2)} == {2}
    table = api.agentic_table(out, cfg)
    assert table.zoom_rate.eq(100).all() and table.zoom_hit.eq(100).all() and table.acc_direct.eq(0).all()
    assert len(table) == 2 and (table.flops_loop > table.flops_direct).all()
