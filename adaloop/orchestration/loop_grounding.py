"""Grounding capture: items with a gold box, R = 1..5, attention on the image patches at the prompt and answer tokens.

One file per item in <out_dir>/items; only attention, a few states and means are kept (no per-patch hidden states).
Pass p of an item is the run at R = p (its last pass), so pass p's answer and correctness belong to its maps.
"""
import json
import time
import traceback
from pathlib import Path

import torch
from torch.nn import functional as F

from adaloop.core.eval.extra_scorers import grade
from adaloop.core.inspect.answer_tokens import kept_steps, target_tokens, token_texts
from adaloop.core.inspect.boxes import box_coverage, image_share, patch_grid, region_means
from adaloop.core.inspect.hooks import record_decode_attention, shared_layers
from adaloop.core.model.budget import generate_answers, thinking_budget
from adaloop.core.model.loops import MAX_LOOPS, set_loops
from adaloop.core.tokens.prune import extract_visual_tokens
from adaloop.orchestration.agentic import call_inputs
from adaloop.orchestration.agentic_calls import grade_call
from adaloop.orchestration.cells import ChunkInputs
from adaloop.orchestration.evaluate import read_answer
from adaloop.orchestration.extra_grid import check_one_gpu
from adaloop.orchestration.multiimage import compress_per_image
from adaloop.schemas.grounding import GroundingCase
from adaloop.schemas.vlm import LoadedVLM
from utils.hashing import config_hash, git_hash
from utils.images import resize_long_side
from utils.servers import server_name


def _case_inputs(vlm: LoadedVLM, case: GroundingCase, k: float) -> tuple[dict, dict, tuple[int, int], int]:
    """(model inputs at keep fraction k, compression info, (width, height) the processor got, patch side in pixels)."""
    cfg = case.cfg
    if case.call is None:  # the grid's path
        chunk = ChunkInputs(vlm, [case.item], cfg)
        full = chunk.full[0]
        inputs, info = chunk.compressed(0, cfg["compressor"], k)
        image = case.item.image
    else:  # the agentic run's path
        full = call_inputs(vlm, case.call, cfg)
        inputs, infos = compress_per_image(vlm, full, extract_visual_tokens(vlm, full)[1], case.call.item, k, cfg)
        images = [image for _, _, turn_images in case.call.turns for image in turn_images]
        if len(images) != 1:
            raise ValueError(f"{case.task} {case.item.item_id}: one image expected, got {len(images)}")
        image, info = images[0], infos[0]
    return inputs, info, resize_long_side(image, cfg["res_px"]).size, full["pixel_values"].shape[1]


def _grade(case: GroundingCase, pred: str | None) -> float:
    """The task's own grader."""
    if case.call is not None:
        return float(grade_call(case.call, pred, case.cfg)["correct"])
    return float(grade(case.item.meta["grader"], pred, list(case.item.answers), case.item.meta.get("choices")))


def _capture_run(vlm: LoadedVLM, case: GroundingCase, inputs: dict, visual: torch.Tensor, coverage: torch.Tensor,
                 layers: list[int], R: int) -> dict:
    """The run at R passes: its answer and, for pass R, the maps at the kept decode steps."""
    set_loops(vlm, R)
    with record_decode_attention(vlm, layers, visual, R) as record:
        gen = generate_answers(vlm, [inputs], case.cfg)[0]
    ids = gen.token_ids.tolist()
    for i in layers:
        calls = record[i]["calls"]
        if calls != {"h": R * len(ids), "attn": R * len(ids)}:
            raise RuntimeError(f"layer {i}: {calls} calls for {len(ids)} tokens at R = {R}")
    texts = token_texts(vlm.processor.tokenizer.decode, ids)
    targets = target_tokens(texts, case.pointing)
    steps = kept_steps(targets, len(ids))
    attn = torch.stack([torch.stack([record[i]["attn"][s] for s in steps]) for i in layers])  # (L, S, heads, n_vis)
    h = torch.stack([torch.stack([record[i]["h"][s] for s in steps]) for i in layers])  # (L, S, D)
    z = [record[i]["z"] for i in layers]  # (n_vis, D) each
    means = [region_means(states, coverage) for states in z]
    pred = read_answer(gen, case.cfg)
    return {
        "pred": pred, "correct": _grade(case, pred), "raw_output": gen.raw_text, "token_ids": ids, "tokens": texts,
        "targets": targets, "steps": steps,
        # per kept step: the token fed in (None at the prompt) and the token it predicts, with their roles
        "reads": [None if s == 0 else texts[s - 1] for s in steps], "predicts": [texts[s] for s in steps],
        "reads_role": [targets.get(s - 1) for s in steps], "predicts_role": [targets.get(s) for s in steps],
        "attn": attn.half(), "attn_mean": attn.mean(dim=2).half(),  # (L, S, n_vis)
        "in_window": torch.stack([torch.stack([record[i]["in_window"][s] for s in steps]) for i in layers]),
        "h": h.half(),
        "z_gold": torch.stack([gold for gold, _ in means]).half(),  # (L, D)
        "z_rest": torch.stack([rest for _, rest in means]).half(),
        # per patch: ||z_i|| (to spot sinks) and cos(h at the last prompt token, z_i), (L, n_vis)
        "patch_norm": torch.stack([states.norm(dim=-1) for states in z]).half(),
        "patch_cos": torch.stack([F.cosine_similarity(states, h[n, 0][None], dim=-1)
                                  for n, states in enumerate(z)]).half(),
    }


def capture_grounding(vlm: LoadedVLM, case: GroundingCase, settings: dict) -> dict:
    """One item at every R = 1..5, with the box mapped onto the patch grid of the model input."""
    if thinking_budget(case.cfg) is not None or case.cfg.get("answer_prefill") is None:
        raise ValueError("the grounding capture needs answer_prefill (one generation phase)")
    layers = list(settings["layers"])
    inputs, info, size, unit = _case_inputs(vlm, case, settings["k"])
    visual = inputs["input_ids"][0] == vlm.model.config.image_token_id  # (T,)
    grid_hw = [int(v) for v in info["grid_hw"]]
    n_vis = int(visual.sum())
    if grid_hw != list(patch_grid(size, unit)) or n_vis != grid_hw[0] * grid_hw[1]:
        raise RuntimeError(f"{n_vis} image tokens, grid {grid_hw}, image {size} in patches of {unit}: no 1:1 patches")
    coverage = box_coverage(case.boxes, size, unit).flatten()  # (n_vis,), row by row like the tokens
    assert coverage.shape == (n_vis,)
    config = vlm.model.model.language_model.config
    return {
        "task": case.task, "item_id": case.item.item_id, "split": case.item.split, "question": case.item.question,
        "answers": list(case.item.answers), "k": settings["k"], "grid_hw": grid_hw, "unit_px": unit,
        "image_size": list(size), "boxes": [list(box) for box in case.boxes], "box_mask": coverage.half(),
        "image_share": image_share(size, unit).flatten().half(), "image_pos": visual.cpu().nonzero().flatten().int(),
        "n_prompt": len(visual), "layers": layers, "sliding": [i in config.local_layer_ids for i in layers],
        "window": config.sliding_window_size, "config_hash": config_hash(case.cfg),
        "passes": {R: _capture_run(vlm, case, inputs, visual, coverage, layers, R)
                   for R in range(1, MAX_LOOPS + 1)},
    }


def run_loop_grounding(vlm: LoadedVLM, cases: list[GroundingCase], settings: dict, out_dir: str | Path) -> list[str]:
    """Capture every case into `out_dir`/items; return the failed names.

    Saved items are skipped (a rerun resumes); a failing item is printed and skipped. A folder started on another GPU
    type is refused. meta.json records the GPU type and what was saved.
    """
    out_dir = Path(out_dir)
    (out_dir / "items").mkdir(parents=True, exist_ok=True)
    gpu = torch.cuda.get_device_name(0)
    check_one_gpu(out_dir, gpu)
    text = vlm.model.model.language_model.config
    meta = {"gpu_type": gpu, "git_hash": git_hash(), "server": server_name(),
            "model_id": vlm.model.config._name_or_path, "layers": list(settings["layers"]),
            "shared_layers": shared_layers(vlm), "k": settings["k"],
            "hidden_size": text.hidden_size, "heads": text.num_attention_heads, "window": text.sliding_window_size}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    failed, start = [], time.perf_counter()
    for n, case in enumerate(cases, 1):
        name = f"{case.task}_{case.item.item_id}"
        path = out_dir / "items" / f"{name}.pt"
        if path.exists():
            continue
        try:  # one item must not stop the run
            capture = capture_grounding(vlm, case, settings)
            torch.save(capture, path.with_suffix(".tmp"))
            path.with_suffix(".tmp").replace(path)  # a stopped job leaves no half-written item
        except Exception as error:
            failed.append(name)
            traceback.print_exc()
            print(f"[{n}/{len(cases)}] {name}: FAILED, skipped | {type(error).__name__}: {error}")
            continue
        right = "".join(str(int(p["correct"])) for p in capture["passes"].values())
        print(f"[{n}/{len(cases)}] {name} | grid {capture['grid_hw']} | right at R = 1..5: {right} | "
              f"{path.stat().st_size / 1e6:.1f} MB | {time.perf_counter() - start:.0f}s")
    return failed
