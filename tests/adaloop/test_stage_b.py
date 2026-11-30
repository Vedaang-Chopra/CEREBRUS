"""Stage B capture on CPU: hooks and NLL on a tiny random model of the real class, item choice, resume, refusals."""
import json
import math
from types import SimpleNamespace

import pytest
import torch
from PIL import Image
from test_loop_inspect import IMAGE, _cfg, _vlm

from adaloop import api
from adaloop.core.model import load
from adaloop.core.model.inference import generate_batch
from adaloop.orchestration import gate_train, stage_b
from adaloop.schemas.items import Item
from utils import gpus
from utils.paths import find_repo_root

ROOT = find_repo_root()
RS = [1, 2, 3, 4, 5]


def _item(item_id, split="ctrl_train", task="mmstar", grader="mc", answers=("A",), image_id=None):
    return Item(item_id=item_id, benchmark=task, split=split, image_id=image_id or item_id,
                image=Image.new("RGB", (32, 24)), question=f"{item_id}?", answers=answers,
                meta={"grader": grader, "choices": None})


def _settings(**changes):
    return {**api.load_config(ROOT / "configs" / "stage_b.yaml"), **changes}


def _inputs(vlm, cfg):
    return stage_b.ChunkInputs(vlm, [_item("a")], cfg).compressed(0, cfg["compressor"], 1.0)[0]


def _sharp_vlm():
    """The tiny model with logits that vary: its random final norm and head give almost uniform log-probs."""
    vlm = _vlm()
    with torch.no_grad():
        vlm.model.model.language_model.norm.weight.fill_(1.0)
        vlm.model.lm_head.weight.mul_(50.0)
    return vlm


def test_hooks_against_direct_reads():
    vlm, cfg = _vlm(), _cfg()
    inputs = _inputs(vlm, cfg)
    visual = inputs["input_ids"][0] == IMAGE
    layers = list(range(6, 18))
    attention = vlm.model.model.language_model.layers[17].self_attn
    projected = []  # (o_proj input, its second argument, its output)
    handle = attention.o_proj.register_forward_hook(
        lambda module, args, output: projected.append((args[0], args[1], output)))
    api.set_loops(vlm, 3)
    with torch.inference_mode(), api.record_pass_internals(vlm, layers, 17, visual) as record, \
            api.record_loop_layers(vlm, layers, visual) as direct, api.record_pass_states(vlm) as states, \
            api.record_attention_mass(vlm, visual) as masses:
        vlm.model(**inputs, use_cache=False)
    handle.remove()
    assert len(record["head_out"]) == len(record["head_attn"]) == 3
    for p in range(3):
        for i in layers:
            assert torch.equal(record["states"][i][p], direct[i]["h_last"][p])
        assert torch.equal(record["states"][17][p], states[p])
        assert record["head_out"][p].shape == (4, 8) and record["head_attn"][p].shape == (4, int(visual.sum()))
        # the heads, gated and projected as o_proj does, give the layer's attention output
        merged, hidden, output = projected[p]
        assert torch.equal(record["head_out"][p].flatten(), merged[0, -1].float())
        with torch.inference_mode():
            gate = torch.sigmoid(attention.o_proj.gate_proj(hidden[0, -1]).float())
            again = attention.o_proj.linear((record["head_out"][p].flatten() * gate).to(merged.dtype))
        assert torch.allclose(again, output[0, -1], atol=1e-5)
        mass, _ = api.head_attention_stats(record["head_attn"][p])
        assert mass.mean().item() == pytest.approx(masses[p], abs=1e-6)
    with pytest.raises(ValueError, match="looped"):
        with api.record_pass_internals(vlm, [5], 17, visual):
            pass


def test_attention_stats_by_hand():
    attn = torch.tensor([[0.1, 0.1, 0.1, 0.1], [0.6, 0.0, 0.0, 0.0], [0.2, 0.2, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]])
    mass, entropy = api.head_attention_stats(attn)
    assert torch.allclose(mass, torch.tensor([0.4, 0.6, 0.4, 0.0]))
    assert torch.allclose(entropy[:3], torch.tensor([math.log(4), 0.0, math.log(2)]), atol=1e-6)
    assert entropy[3].isnan()


def test_gold_targets():
    graders = ["mc", "exact", "yesno"]
    assert api.gold_targets("mc", ["B", "a dog"], graders) == ["B"]
    assert api.gold_targets("exact", ["2", " 2 ", "two"], graders) == ["2", "two"]
    assert api.gold_targets("point", ["0.1", "0.2", "0.3", "0.4"], graders) == []


def test_teacher_forced_equals_generation():
    """Forcing the generated tokens gives the generation's own log-probs (full forward = cached decode)."""
    vlm, cfg = _sharp_vlm(), {**_cfg(), "max_new_tokens": 4}
    inputs = _inputs(vlm, cfg)
    by_R = {}
    for R in (1, 3):
        api.set_loops(vlm, R)
        [gen], [logits] = generate_batch(vlm, [inputs], 4, return_logits=True)
        ids = gen.token_ids.tolist()
        want = torch.log_softmax(logits.float(), -1)[range(len(ids)), ids]
        got = api.teacher_forced_logp(vlm, inputs, ids)
        by_R[R] = api.teacher_forced_logp(vlm, inputs, [11, 12, 13])
        assert len(ids) >= 2 and torch.allclose(got, want, atol=1e-4)
        assert torch.allclose(api.teacher_forced_logp(vlm, inputs, ids[:1]), want[:1], atol=1e-5)
        # NLL by hand: each token against a plain forward on the prompt and the tokens before it
        for n in range(3):
            longer = {**inputs, "input_ids": torch.cat([inputs["input_ids"], torch.tensor([[11, 12, 13][:n]]).long()], 1)}
            longer["attention_mask"] = torch.ones_like(longer["input_ids"])
            with torch.inference_mode():
                last = vlm.model(**longer, use_cache=False).logits[0, -1]
            assert by_R[R][n].item() == pytest.approx(torch.log_softmax(last, -1)[[11, 12, 13][n]].item(), abs=1e-4)
    # the check can tell the loop counts apart, so equality above is not trivial
    assert (by_R[1] - by_R[3]).abs().max() > 1e-2 and by_R[1].std() > 0.1


def test_capture_item(monkeypatch):
    vlm, cfg, settings = _sharp_vlm(), _cfg(), _settings()
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *args: "stub")
    item = _item("a", grader="exact", answers=("yes", "no"))
    capture = api.capture_stage_b_item(vlm, item, cfg, settings, 1.0)
    assert capture["gold_targets"] == ["yes", "no"] and capture["gold_target_ids"][0][-1] == 91
    assert list(capture["passes"]) == RS and capture["n_vis"] == 12
    inputs = _inputs(vlm, cfg)
    for R, found in capture["passes"].items():
        assert found["states"].shape == (12, 32) and found["head_out"].shape == (4, 8)
        assert found["states"].dtype == torch.float16 and found["head_img_entropy"].shape == (4,)
        assert torch.equal(found["states"][-1], found["features"]["h_last"])  # layer 17 of pass R
        assert found["head_img_mass"].mean().item() == pytest.approx(found["features"]["vis_attn_mass"], abs=1e-6)
        assert found["gold_nll"] == pytest.approx(min(-v.sum().item() for v in found["gold_logp"]))
        assert [len(v) for v in found["gold_logp"]] == [len(v) for v in capture["gold_target_ids"]]
        first = max(v[0].item() for v in found["gold_logp"])
        assert found["gold_first_logp"] == pytest.approx(first, abs=1e-4)
        api.set_loops(vlm, R)  # the saved string score is the one of this R
        again = api.teacher_forced_logp(vlm, inputs, capture["gold_target_ids"][0])
        assert torch.allclose(found["gold_logp"][0], again, atol=1e-5)
    assert abs(capture["passes"][1]["gold_nll"] - capture["passes"][5]["gold_nll"]) > 1e-3

    ### pass p of the run at R = p equals pass p of an R = 5 run (states of every looped layer)
    api.set_loops(vlm, 5)
    with torch.inference_mode(), api.record_pass_internals(vlm, range(6, 18), 17, inputs["input_ids"][0] == IMAGE) as long:
        vlm.model(**inputs, use_cache=False)
    for R in RS:
        states = torch.stack([long["states"][i][R - 1] for i in range(6, 18)]).half()
        assert torch.equal(states, capture["passes"][R]["states"])

    off = api.capture_stage_b_item(vlm, item, cfg, _settings(full_nll=False), 1.0)
    assert off["passes"][3]["gold_nll"] is None and off["passes"][3]["gold_first_logp"] is not None
    point = _item("p", task="screenspot", grader="point", answers=("0", "0", "0.5", "0.5"))
    none = api.capture_stage_b_item(vlm, point, cfg, settings, 1.0)["passes"][3]
    assert none["gold_nll"] is None and none["gold_first_logp"] is None and none["gold_logp"] == []


def test_target_ids_must_match_a_gold_reply(monkeypatch):
    """A reply that reads as the gold string but has other token ids means the target is tokenized wrongly."""
    vlm, cfg = _vlm(), _cfg()
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *args: "stub")
    vlm.processor.decode = lambda ids, skip_special_tokens=False: " yes<|end_message|>"
    with pytest.raises(RuntimeError, match="are not what the model wrote"):
        api.capture_stage_b_item(vlm, _item("a", grader="yesno", answers=("yes",)), cfg, _settings(), 1.0)


def test_items_follow_the_gate_and_refuse_test(tmp_path, monkeypatch):
    cfg = api.grid_config(api.load_config(ROOT / "configs" / "mvp.yaml"))
    found = [*(_item(f"t{n}") for n in range(200)), *(_item(f"d{n}", "dev") for n in range(64))]
    found.insert(1, _item("j", grader="judge"))  # the gate skips judge-graded questions
    monkeypatch.setattr(stage_b, "load_extra_train", lambda cfg, name, **kwargs: found)
    monkeypatch.setattr(gate_train, "load_extra_train", lambda cfg, name, **kwargs: found)
    settings = _settings(out=str(tmp_path / "out"), gpu_lock_dir=str(tmp_path / "locks"))
    items = api.stage_b_items(cfg, settings, ROOT, "mmstar")
    gate = api.load_config(ROOT / "configs" / "gate_train.yaml")
    assert [i.item_id for i in items] == [f"t{n}" for n in range(gate["n_items"])] + [
        f"d{n}" for n in range(settings["n_dev"])
    ]
    sample = api.stage_b_items(cfg, settings, ROOT, "mmstar", limit=2)
    assert [i.item_id for i in sample] == ["t0", "t1", "d0", "d1"]
    with pytest.raises(ValueError, match="unknown task"):
        api.stage_b_items(cfg, settings, ROOT, "gqa")

    with pytest.raises(ValueError, match="sealed"):
        api.check_stage_b_items("mmstar", [_item("x", "test")])
    with pytest.raises(ValueError, match="images are in ctrl_train and dev"):
        api.check_stage_b_items("mmstar", [_item("x", image_id="i"), _item("y", "dev", image_id="i")])
    gate = api.load_config(ROOT / "configs" / "gate_train.yaml")
    monkeypatch.setattr(stage_b, "load_config", lambda path: {**gate, "split": "test"} if "gate_train" in str(path)
                        else api.load_config(path))
    found.append(_item("x", "test"))
    with pytest.raises(ValueError, match="sealed"):
        api.stage_b_items(cfg, settings, ROOT, "mmstar")


def test_real_manifests_give_the_dev_and_train_ids():
    """The committed manifests retain the original 32 dev ids as an ordered prefix."""
    gate = api.load_config(ROOT / "configs" / "gate_train.yaml")
    for task in ("mmstar", "clevr"):
        assert task in gate["manifest_sets"]
        assert len(api.load_manifest(ROOT / f"configs/splits/extra_{task}.json")["splits"]["ctrl_train"]) >= 128
    for task in ("screenspot", "pope"):
        assert task in gate["new_sets"]
        manifest = api.load_manifest(ROOT / f"configs/splits/extra_{task}.json")
        dev_ids, prefix = manifest["splits"]["dev"], manifest["grown_dev_prefix"]
        assert dev_ids[:len(prefix)] == prefix
        assert len(dev_ids) == len(manifest["splits"]["dev"])


def test_run_resume_and_refusals(tmp_path, monkeypatch, capsys):
    vlm, cfg = _vlm(), api.grid_config(api.load_config(ROOT / "configs" / "mvp.yaml"))
    real_config = gate_train.grid_config
    monkeypatch.setattr(stage_b, "single_image_config",
                        lambda cfg, gate, root: {**real_config(api.load_config(ROOT / "configs/extra_datasets.yaml")),
                                                 "max_new_tokens": 3})
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *args: "stub")
    settings = _settings(out=str(tmp_path / "stage_b"), Rs=[1, 2])
    items = {"mmstar": [_item("a"), _item("b", "dev")],
             "screenspot": [_item("a", task="screenspot", grader="point", answers=("0", "0", "1", "1"))]}
    assert api.run_stage_b(vlm, items, cfg, settings, ROOT) == []
    out = tmp_path / "stage_b"
    assert sorted(p.name for p in (out / "mmstar" / "items").iterdir()) == ["ctrl_train_a.pt", "dev_b.pt"]
    meta = json.loads((out / "mmstar" / "meta.json").read_text())
    assert meta["gpu_type"] == "stub" and meta["sample"] is False and meta["batch_size"] == 1
    saved = api.load_stage_b_item(out / "mmstar" / "items" / "dev_b.pt")
    assert saved["split"] == "dev" and saved["git_hash"] and saved["passes"][2]["gold_nll"] > 0

    ### resume: saved items are not run again, a missing one is
    before = (out / "mmstar" / "items" / "dev_b.pt").stat().st_mtime_ns
    (out / "mmstar" / "items" / "ctrl_train_a.pt").unlink()
    capsys.readouterr()
    assert api.run_stage_b(vlm, {"mmstar": items["mmstar"]}, cfg, settings, ROOT) == []
    assert capsys.readouterr().out.count("right at") == 1
    assert (out / "mmstar" / "items" / "dev_b.pt").stat().st_mtime_ns == before

    ### the sample has its own folder
    assert api.run_stage_b(vlm, {"mmstar": items["mmstar"][:1]}, cfg, settings, ROOT, limit=1) == []
    assert (tmp_path / "stage_b_sample" / "mmstar" / "items" / "ctrl_train_a.pt").exists()

    ### refused: other items, other settings, a locked folder, a test row, another GPU type (also for a new task)
    assert api.run_stage_b(vlm, {"mmstar": items["mmstar"][:1]}, cfg, settings, ROOT) == ["mmstar"]
    assert api.run_stage_b(vlm, {"mmstar": items["mmstar"]}, cfg, {**settings, "full_nll": False}, ROOT) == ["mmstar"]
    with stage_b._locked(out / "mmstar" / ".lock", wait=False):
        assert api.run_stage_b(vlm, {"mmstar": items["mmstar"]}, cfg, settings, ROOT) == ["mmstar"]
    assert api.run_stage_b(vlm, {"pope": [_item("z", "test", task="pope")]}, cfg, settings, ROOT) == ["pope"]
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *args: "other")
    assert api.run_stage_b(vlm, {"clevr": [_item("c", task="clevr")]}, cfg, settings, ROOT) == ["clevr"]
    assert not list((out / "clevr" / "items").iterdir()) and not list(out.glob("*/items/*.tmp"))


def test_two_runs_claim_different_gpu_groups(tmp_path, monkeypatch):
    cfg = api.load_config(ROOT / "configs" / "mvp.yaml")
    assert cfg["gpu_groups"] == [[0, 1], [2, 3]]
    monkeypatch.setattr(gpus, "free_gpu_mib", lambda: {i: 45000 for i in range(8)})
    monkeypatch.setattr(gpus, "_CLAIMS", [])
    monkeypatch.setattr(gpus, "sys", SimpleNamespace(modules={}))  # pretend CUDA is not initialized
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setenv("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    assert gpus.claim_gpu_group(cfg, tmp_path) == [0, 1]
    assert gpus.claim_gpu_group(cfg, tmp_path) == [2, 3]
    with pytest.raises(RuntimeError, match="no free GPU group"):
        gpus.claim_gpu_group(cfg, tmp_path)
    for handle in gpus._CLAIMS:
        handle.close()


def test_loading_the_model_leaves_the_config_hash(monkeypatch):
    # accelerate rewrites the max_memory dict it is given ("35GiB" -> bytes), and max_memory is hashed
    def from_pretrained(model_id, max_memory, **kwargs):
        for gpu, budget in max_memory.items():
            max_memory[gpu] = int(budget.removesuffix("GiB")) * 1024**3
        model = SimpleNamespace(eval=lambda: None, requires_grad_=lambda flag: None, hf_device_map={"": 0},
                                get_memory_footprint=lambda: 0, parameters=lambda: iter(()))
        return model, {}

    monkeypatch.delenv("ADALOOP_SERVER", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")  # one claimed Inara group
    monkeypatch.setattr(load.AutoProcessor, "from_pretrained", lambda model_id: None)
    monkeypatch.setattr(load.AutoModelForMultimodalLM, "from_pretrained", from_pretrained)
    monkeypatch.setattr(load, "LOADED", {})
    monkeypatch.setattr(load.LoadedVLM, "devices", [0])

    cfg = api.grid_config(api.load_config(ROOT / "configs" / "mvp.yaml"))  # as scripts/stage_b_capture.py
    gate = api.load_config(ROOT / _settings()["gate_config"])
    before = api.config_hash(cfg)
    api.load_model(cfg)
    assert api.config_hash(cfg) == before
    stage_b.single_image_config(cfg, gate, ROOT)  # run_stage_b's first check
