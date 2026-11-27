"""Multi-turn GQA with a stub model: selection, conversation inputs, run / resume / check, accounting, report."""
import json
from types import SimpleNamespace

import pytest
import torch
from PIL import Image
from transformers import BatchFeature

from adaloop import api
from adaloop.core.controller.synthetic import SYNTHETIC_PARAMS
from adaloop.core.cost.turns import turn_flops
from adaloop.core.model.conversation import conversation_messages, history_answer, with_kept_vision
from adaloop.data import multiturn as multiturn_data
from adaloop.data.multiturn import select_conversations
from adaloop.data.splits import build_manifest, save_manifest
from adaloop.orchestration import multiturn
from adaloop.schemas.items import Item
from adaloop.schemas.vlm import GenerationResult
from utils.paths import find_repo_root

ROOT = find_repo_root()
IMAGE = 1  # the stub tokenizer's image placeholder
SPECIAL = {"<|unused_200054|>": IMAGE, "<|end_message|>": 2, "<|content_model_end_sampling|>": 3,
           "<|content_text|>": 4, "<|message_model|>": 5, "<|message_user|>": 6, "<|message_system|>": 7,
           "<|content_thinking|>": 8}
PREFILL = "<|message_model|><|content_text|>ANSWER:"
N_FULL = 8


def _ids(text: str) -> list[int]:
    """Special tokens by name, one id per other character."""
    out = []
    while text:
        token = next((t for t in SPECIAL if text.startswith(t)), None)
        out.append(SPECIAL[token] if token else 100 + ord(text[0]))
        text = text[len(token or text[0]):]
    return out


class Processor:
    """Renders messages as the checkpoint's template does, character-level."""

    def __init__(self):
        class Tokenizer:
            unk_token_id = None

            def convert_tokens_to_ids(self, token):
                return SPECIAL.get(token)

            def __call__(self, text, add_special_tokens=False):
                return {"input_ids": _ids(text)}

        self.tokenizer = Tokenizer()

    def apply_chat_template(self, messages, **kwargs):
        ids = []
        for message in messages:
            role = {"system": "system", "user": "user", "assistant": "model"}[message["role"]]
            for part in message["content"]:
                ids += _ids(f"<|message_{role}|>")
                ids += [IMAGE] * N_FULL if part["type"] == "image" else _ids("<|content_text|>" + part["text"])
                ids += _ids("<|end_message|>")
            if role == "model":
                ids += _ids("<|content_model_end_sampling|>")
        ids = torch.tensor([ids])
        return BatchFeature({"input_ids": ids, "attention_mask": torch.ones_like(ids)})


def _vlm():
    model = SimpleNamespace(device="cpu", config=SimpleNamespace(image_token_id=IMAGE))
    return SimpleNamespace(model=model, processor=Processor())


def _compress(vlm, inputs, item, k, cfg, **kwargs):
    n_vis = int(N_FULL * k)
    vision = {"image": SimpleNamespace(pooler_output=(torch.zeros(n_vis, 4),))}
    info = {"method": "divprune", "k": k, "res_px": cfg["res_px"], "n_vis_full": N_FULL, "n_vis": n_vis, "vit_s": 0.0,
            "compression_s": 0.0, "compression_flops": 1000, "fallback": None, "grid_hw": (2, 4)}
    return with_kept_vision(inputs, {"mm_encoder_outputs": vision}, IMAGE), info


class Generator:
    """Answers " yes" and stops; counts the calls."""

    def __init__(self):
        self.calls, self.prompts = 0, []

    def __call__(self, vlm, inputs_list, cfg, batched=False):
        self.calls += 1
        ids = torch.tensor(_ids(" yes<|end_message|>"))
        self.prompts += [inputs["input_ids"][0] for inputs in inputs_list]
        return [GenerationResult(token_ids=ids, text=" yes", raw_text=" yes<|end_message|>",
                                 n_input_tokens=inputs["input_ids"].shape[1],
                                 n_visual_tokens=int((inputs["input_ids"] == IMAGE).sum()), hit_limit=False,
                                 ttft_s=None, generate_s=0.1, peak_mem_gb=None, n_think_tokens=0, n_answer_tokens=4)
                for inputs in inputs_list]


def _conversations(n: int, turns: int) -> list[list[Item]]:
    image = Image.new("RGB", (32, 16))
    return [[Item(item_id=f"q{i}_{t}", benchmark="gqa", split="dev", image_id=f"img{i}", image=image,
                  question=f"what is {i} {t}?", answers=("yes",)) for t in range(turns)] for i in range(n)]


def _cfg(tmp_path) -> dict:
    cfg = api.grid_config(api.load_config(ROOT / "configs" / "multiturn.yaml"))
    save_manifest(tmp_path / "manifest.json", {"dev": ["q"]}, {})
    return {**cfg, "grid_batch": {**cfg["grid_batch"], "size": 2}, "batch_grouping": None,
            "multiturn": {**cfg["multiturn"], "ks": [0.5, 1.0], "Rs": [1, 3],
                          "manifest": str(tmp_path / "manifest.json")}}


def test_hash_is_the_grids():
    mvp, mine = (api.load_config(ROOT / "configs" / name) for name in ("mvp.yaml", "multiturn.yaml"))
    assert api.config_hash(api.grid_config(mine)) == api.config_hash(api.grid_config(mvp))


def test_selection():
    image_of = {f"q{i}{j}": f"img{i}" for i in range(7) for j in range(3 + i)}  # 3..9 questions
    first = [q for q, image in image_of.items() if image in ("img0", "img1", "img2", "img3")]  # img2, img3 have >= 5
    second = [q for q in image_of if q not in first]
    pools = {"lora_train": first, "ctrl_train": second}
    chosen = select_conversations(pools, image_of, n_images=4, n_turns=5, seed=42)
    reordered = {name: list(reversed(ids)) for name, ids in pools.items()}
    assert chosen == select_conversations(reordered, image_of, 4, 5, 42)
    assert [pool for pool, _ in chosen] == ["lora_train"] * 2 + ["ctrl_train"] * 2  # the first pool is used up first
    assert all(len(set(ids)) == 5 and len({image_of[q] for q in ids}) == 1 for _, ids in chosen)
    assert len({image_of[ids[0]] for _, ids in chosen}) == 4
    assert [pool for pool, _ in select_conversations(pools, image_of, 2, 5, 42)] == ["lora_train"] * 2
    with pytest.raises(ValueError, match="'lora_train': 2, 'ctrl_train': 3"):
        select_conversations(pools, image_of, n_images=6, n_turns=5, seed=42)


def test_manifest(tmp_path, monkeypatch):
    ids = [f"q{i}_{j}" for i in range(40) for j in range(4)]
    data = {"id": ids, "imageId": [f"img{q[1:].split('_')[0]}" for q in ids]}
    monkeypatch.setattr(multiturn_data, "load_dataset", lambda *args, **kwargs: data)
    cfg = api.load_config(ROOT / "configs" / "multiturn.yaml")
    sizes = {"test": 4, "ctrl_train": 4, "dev": 4, "lora_train": None}
    splits = {"seed": 42, "sizes": sizes, "image_fracs": cfg["splits"]["image_fracs"]}
    bench = {**cfg["benchmarks"]["gqa"], "manifest": str(tmp_path / "gqa.json")}
    build_manifest(bench["manifest"], data["id"], data["imageId"], splits, {})
    settings = {**cfg["multiturn"], "n_images": 21, "n_turns": 3, "manifest": str(tmp_path / "multi.json")}
    cfg = {**cfg, "splits": splits, "benchmarks": {"gqa": bench}, "multiturn": settings}
    manifest = api.build_multiturn(cfg, ROOT)
    assert manifest["n_from"] == {"lora_train": 20, "ctrl_train": 1}  # 50% and 15% of 40 images
    reserved = json.loads((tmp_path / "gqa.json").read_text())["images"]
    assert not set(manifest["images"]) & {*reserved["test"], *reserved["dev"]}
    assert len(manifest["splits"]["multiturn"]) == 63 and api.build_multiturn(cfg, ROOT) == manifest
    with pytest.raises(ValueError, match="must not use"):
        api.build_multiturn({**cfg, "multiturn": {**settings, "pools": ["dev"]}}, ROOT)


def test_conversation_messages():
    image = Image.new("RGB", (4, 4))
    messages = conversation_messages("sys", [("q1", "ANSWER: a")], "q2", image)
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
    assert [p["type"] for m in messages for p in m["content"]] == ["text", "image", "text", "text", "text"]
    assert history_answer(" red<|end_message|>", PREFILL) == "ANSWER: red"
    assert history_answer(" red<|content_model_end_sampling|>", PREFILL) == "ANSWER: red"
    inputs = {"input_ids": torch.tensor([[9, 1, 1, 1, 1, 9]]), "attention_mask": torch.ones(1, 6, dtype=torch.long)}
    vision = {"image": SimpleNamespace(pooler_output=(torch.zeros(2, 4),))}
    kept = with_kept_vision(inputs, {"mm_encoder_outputs": vision}, IMAGE)
    assert kept["input_ids"].tolist() == [[9, 1, 1, 9]] and kept["attention_mask"].shape == (1, 4)


def test_turn_flops():
    row = {"n_input": 3000, "n_out_tokens": 5, "R": 3, "grid_hw": [4, 4], "compression_flops": 7}
    first = turn_flops(SYNTHETIC_PARAMS, row, 0, new_image=True)
    total = api.flops_total(SYNTHETIC_PARAMS, 3000, 5, 3, [(1, 4, 4)])["flops_total"] + 7
    assert first["flops_total_refeed"] == first["flops_total_cached"] == total
    later = turn_flops(SYNTHETIC_PARAMS, row, 2900, new_image=False)
    assert later["flops_vit"] == later["flops_compression"] == 0
    assert later["flops_prefill_cached"] + api.flops_prefill(SYNTHETIC_PARAMS, 2900, 3) == later["flops_prefill_refeed"]
    assert later["flops_total_cached"] < later["flops_total_refeed"]
    with pytest.raises(ValueError):
        turn_flops(SYNTHETIC_PARAMS, row, 3000, new_image=False)


def test_run_resume_check_report(tmp_path, monkeypatch):
    generator = Generator()
    monkeypatch.setattr(multiturn, "compress", _compress)
    monkeypatch.setattr(multiturn, "generate_answers", generator)
    monkeypatch.setattr(multiturn, "set_loops", lambda vlm, R: None)
    monkeypatch.setattr(multiturn, "cost_params", lambda model: SYNTHETIC_PARAMS)
    monkeypatch.setattr(multiturn, "multiturn_kv_check", lambda *args: {"kv_bytes_measured": 1})
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *args: "stub")
    cfg, conversations, out = _cfg(tmp_path), _conversations(3, 3), tmp_path / "run"

    def run():
        return api.run_multiturn(_vlm(), conversations, cfg, ROOT, out, {"command": "test"})

    n_cells = 4 * 2  # (k, R) x modes
    assert run() == 9 * n_cells
    assert generator.calls == 2 * 3 * n_cells  # 2 batches x 3 turns
    meta = json.loads((out / "meta.json").read_text())
    assert meta["complete"] and meta["history_mode"] == "refeed" and meta["kv_check"]
    assert api.check_run(out)

    rows = api.load_turns(out, cfg)
    assert len(rows) == 9 * n_cells
    one = rows[(rows["mode"] == "multi") & (rows.k == 0.5) & (rows.R == 3) & (rows.conversation_id == "img0")]
    one = one.sort_values("turn")
    assert one.n_vis.tolist() == [4, 4, 4] and one.history_exact.tolist()[1:] == [True, True]
    assert one.n_input.is_monotonic_increasing and one.n_cached.iloc[0] == 0
    assert one.n_cached.iloc[1] == one.n_input.iloc[0] + one.n_out_tokens.iloc[0] - 1
    assert one.flops_vit.iloc[0] > 0 and (one.flops_vit.iloc[1:] == 0).all()
    assert one.cum_flops_total_refeed.tolist() == one.flops_total_refeed.cumsum().tolist()
    single = rows[(rows["mode"] == "single") & (rows.turn > 1)]
    assert (single.n_cached == 0).all() and (single.flops_vit > 0).all()
    assert (single.flops_total_refeed == single.flops_total_cached).all()
    assert (rows.kv_mb_refeed == rows.kv_mb_cached).all()
    assert set(rows[rows.turn == 1].groupby(["k", "R", "conversation_id"]).n_input.nunique()) == {1}

    accuracy, cost = api.multiturn_report(out, cfg)
    assert (accuracy.acc_multi == 100).all() and (accuracy.n == 3).all()
    last = cost[(cost.k == 0.5) & (cost.R == 3) & (cost.turn == 3)].iloc[0]
    assert last["saving analytic cached (image prefilled once)"] > last["saving measured (re-feed)"] and last.history_exact_pct == 100
    assert (out / "multiturn_cost.csv").is_file()

    assert run() == 0  # everything is there
    path = next(out.glob("multi_k50_R3_*.jsonl"))
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[:-1]) + "\n" + lines[-1][:20])  # one turn lost, last line half written
    assert not api.check_run(out) and api.check_run(out, partial=True)
    before = generator.calls
    assert run() == 3  # the batch of the broken conversation: 1 conversation x 3 turns
    assert generator.calls == before + 3
    assert len(path.read_text().splitlines()) == 9 and api.check_run(out)


def test_kv_measure_matches_analytic():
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
    config = transformers.Inkling2LoopConfig(text_config=text, vision_config=vision, image_token_id=99)
    model = transformers.Inkling2LoopForConditionalGeneration(config).eval()
    model.generation_config.pad_token_id = 0
    vlm = SimpleNamespace(model=SimpleNamespace(
        config=model.config, generate=model.generate, model=model.model))
    ids = torch.randint(3, 90, (1, 20))
    for R in (1, 3):
        measured, conv = api.measure_kv_bytes(vlm, {"input_ids": ids, "attention_mask": torch.ones_like(ids)}, R)
        # this tiny model runs in fp32; the analytic count is bf16 (half the bytes)
        assert measured == 2 * api.kv_cache_bytes(api.cost_params(model), 20, R) and conv > 0
