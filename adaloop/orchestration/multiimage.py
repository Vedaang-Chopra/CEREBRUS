"""Multi-image probe: every item at every k x R, batch 1, one turn, resumable, one JSONL.

The compressor runs once per image on that image's own tokens, so k keeps a fraction k of every image (one joint
selection could drop an image entirely). Each image goes through the single-image `compress`. No controller features.
"""
import json
from collections.abc import Mapping, Sequence
from copy import copy
from pathlib import Path

import pandas as pd
import torch
import transformers

from adaloop.core.cost.flops import cost_params, flops_total, kv_cache_bytes, kv_mb
from adaloop.core.eval import extra_scorers
from adaloop.core.model.budget import generate_answers
from adaloop.core.model.conversation import prepare_multi_image
from adaloop.core.model.loops import set_loops
from adaloop.core.tokens.prune import extract_visual_tokens
from adaloop.core.tokens.selectors import n_keep_for
from adaloop.orchestration.compress import compress
from adaloop.orchestration.evaluate import read_answer, read_results
from adaloop.orchestration.extra_grid import check_one_gpu
from adaloop.orchestration.inputs import item_prompt
from adaloop.schemas.items import Item
from adaloop.schemas.vision import VisionRun
from adaloop.schemas.vlm import LoadedVLM
from utils.hashing import config_hash, git_hash
from utils.images import resize_long_side
from utils.servers import server_name


def multiimage_inputs(vlm: LoadedVLM, item: Item, cfg: dict, images: Sequence | None = None) -> Mapping:
    """The processor's inputs of one item (all its images at `res_px`), or of the same text with other `images`."""
    images = item.meta["images"] if images is None else images
    return prepare_multi_image(vlm, item_prompt(item, cfg), [resize_long_side(i, cfg["res_px"]) for i in images],
                               cfg.get("answer_prefill"), cfg["prompts"]["system"], cfg["reasoning_effort"])


def image_slots(vlm: LoadedVLM, inputs: Mapping) -> list[torch.Tensor]:
    """Per image, the prompt positions of its placeholders (images fill the placeholders in order)."""
    positions = (inputs["input_ids"][0] == vlm.model.config.image_token_id).nonzero(as_tuple=True)[0]
    counts = [int(row.prod()) for row in inputs["image_grid_thw"]]
    if sum(counts) != len(positions):
        raise ValueError(f"{len(positions)} image placeholders, the grids say {counts}")
    return list(positions.split(counts))


@torch.no_grad()
def compress_per_image(vlm: LoadedVLM, inputs: Mapping, vision_outputs, item: Item, k: float,
                       cfg: dict) -> tuple[dict, list[dict]]:
    """(packed inputs, `compress` info per image): `compress` on each image alone, then one prompt with what was kept.

    `vision_outputs` is the tower's output for `inputs` (`extract_visual_tokens`), one feature tensor per image.
    """
    ids, mask = inputs["input_ids"], inputs["attention_mask"]
    slots = image_slots(vlm, inputs)
    is_image = ids[0] == vlm.model.config.image_token_id
    keep = ~is_image
    kept, infos = [], []
    for number, slot in enumerate(slots):
        tokens = vision_outputs.pooler_output[number]
        own = ~is_image
        own[slot] = True  # the prompt with this image's placeholders only
        view = {"input_ids": ids[:, own], "attention_mask": mask[:, own],
                "image_grid_thw": inputs["image_grid_thw"][number : number + 1]}
        outputs = copy(vision_outputs)
        outputs.pooler_output = (tokens,)
        packed, info = compress(vlm, view, item, k, cfg, vision=VisionRun(tokens, outputs, {}, 0.0))
        features = packed["mm_encoder_outputs"]["image"].pooler_output[0]
        keep[slot[: len(features)]] = True  # placeholders are one id and positions are packed: any of them will do
        kept.append(features)
        infos.append(info)
    outputs = copy(vision_outputs)
    outputs.pooler_output = tuple(kept)
    return {"input_ids": ids[:, keep], "attention_mask": mask[:, keep],
            "mm_encoder_outputs": {"image": outputs}}, infos


def check_per_image(vlm: LoadedVLM, inputs: Mapping, vision_outputs, item: Item, cfg: dict) -> dict:
    """Sanity check on one item, raising on a structural failure; return what was measured.

    At every k each image keeps `n_keep_for` of its own tokens. At k = 1 the prompt equals the processor's and every
    image's features equal the tower's. Each image alone gets the same grid as inside the joint prompt (so features are
    attributed to the right image); feature difference and kept-token agreement alone vs joint are reported, not required.
    """
    full = [len(features) for features in vision_outputs.pooler_output]
    for k in sorted({*cfg["k_grid"], 1.0}):
        packed, infos = compress_per_image(vlm, inputs, vision_outputs, item, k, cfg)
        got = [len(features) for features in packed["mm_encoder_outputs"]["image"].pooler_output]
        want = [n_keep_for(n, k) for n in full]
        n_slots = int((packed["input_ids"] == vlm.model.config.image_token_id).sum())
        assert got == want and n_slots == sum(want), f"k={k}: kept {got} ({n_slots} placeholders), expected {want}"
        if k == 1.0:
            assert torch.equal(packed["input_ids"], inputs["input_ids"]), "k=1 changed the prompt"
            assert torch.equal(packed["attention_mask"], inputs["attention_mask"]), "k=1 changed the attention mask"
            assert all(torch.equal(a, b) for a, b in
                       zip(packed["mm_encoder_outputs"]["image"].pooler_output, vision_outputs.pooler_output)), \
                "k=1 changed the image features"

    smallest = min(cfg["k_grid"])
    joint = compress_per_image(vlm, inputs, vision_outputs, item, smallest, cfg)[0]["mm_encoder_outputs"]["image"]
    diffs, same = [], []
    for number, image in enumerate(item.meta["images"]):
        alone = multiimage_inputs(vlm, item, cfg, images=[image])
        assert torch.equal(alone["image_grid_thw"][0], inputs["image_grid_thw"][number]), f"image {number}: grid differs"
        tokens, outputs = extract_visual_tokens(vlm, alone)
        diffs.append(float((tokens.float() - vision_outputs.pooler_output[number].float()).abs().max()))
        packed, _ = compress_per_image(vlm, alone, outputs, item, smallest, cfg)
        a, b = packed["mm_encoder_outputs"]["image"].pooler_output[0], joint.pooler_output[number]
        # share of the joint run's kept tokens that the image alone also keeps (nearest feature)
        near = torch.cdist(b.float(), a.float()).min(dim=1).values
        same.append(float((near <= 1e-3 * b.float().norm(dim=1)).float().mean()))
    result = {"item_id": item.item_id, "n_vis_full": full, "max_abs_feature_diff_alone": diffs,
              "kept_overlap_alone": same, "k_overlap": smallest}
    print(f"✓ per-image pruning on item {item.item_id}: images {full} | k=1 unchanged | alone vs joint: max feature "
          f"diff {max(diffs):.4f}, kept overlap at k={smallest} {min(same):.2f}")
    return result


def _row(item: Item, cfg: dict, k: float, R: int, gen, infos: list[dict], params, n_input: int) -> dict:
    """One result row of one answer."""
    pred = read_answer(gen, cfg)
    grids = [list(info["grid_hw"]) for info in infos]
    compression = sum(info["compression_flops"] for info in infos)
    flops = flops_total(params, n_input, len(gen.token_ids), R, [(1, *grid) for grid in grids])
    flops["flops_total"] += compression
    row = {
        "benchmark": item.benchmark, "item_id": item.item_id, "question_type": item.question_type, "k": k, "R": R,
        "selector": cfg["compressor"], "pred": pred, "answers": list(item.answers), "choices": item.meta["choices"],
        "correct": extra_scorers.grade(item.meta.get("grader", "mc"), pred, list(item.answers), item.meta["choices"]),
        "n_images": len(infos), "n_vis": [info["n_vis"] for info in infos],
        "n_vis_full": [info["n_vis_full"] for info in infos], "grid_hw": grids,
        "markers_matched": item_prompt(item, cfg).count("<image>") == len(infos),
        "token_ids": gen.token_ids.tolist(), "raw_output": gen.raw_text, "hit_limit": gen.hit_limit,
        "n_input": n_input, "n_out_tokens": len(gen.token_ids), "generate_s": gen.generate_s, "ttft_s": gen.ttft_s,
        "peak_mem_gb": gen.peak_mem_gb, "batch_size": 1, "compression_flops": compression,
        **flops, "kv_cache_bytes": kv_cache_bytes(params, n_input, R),
    }
    row["kv_mb"] = kv_mb(params, row)
    return row


def run_multiimage(vlm: LoadedVLM, items: Sequence[Item], cfg: dict, out_dir: str | Path,
                   ks: Sequence[float] | None = None, Rs: Sequence[int] | None = None, rerun_id: int = 0) -> int:
    """Every item x k_grid x R_grid into <out_dir>/rows_<hash>.jsonl; return the answers generated by this call.

    `cfg` is `grid_config` of configs/multiimage.yaml. Rows already there are skipped. meta.json holds the settings and
    the per-image check of the first item; other settings or another GPU type in the same folder are refused.
    `ks` / `Rs` (default: the whole grid) run only those cells under the same config hash. `rerun_id` > 0 marks the rows
    of a repeat (keep it in its own folder).
    """
    if cfg.get("answer_prefill") is None or cfg["compressor"] not in ("divprune", "random"):
        raise ValueError("the multi-image probe needs answer_prefill and compressor divprune or random")
    run_ks, run_Rs = cfg["k_grid"] if ks is None else list(ks), cfg["R_grid"] if Rs is None else list(Rs)
    if not set(run_ks) <= set(cfg["k_grid"]) or not set(run_Rs) <= set(cfg["R_grid"]):
        raise ValueError(f"cells k={run_ks}, R={run_Rs} are not in the grid")
    mark = {"rerun_id": rerun_id} if rerun_id else {}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    digest, gpu = config_hash(cfg), torch.cuda.get_device_name(0)
    check_one_gpu(out_dir, gpu)
    meta_path = out_dir / "meta.json"
    settings = cfg["multiimage"]
    if meta_path.exists():
        old = json.loads(meta_path.read_text())
        if (old["config_hash"], old["multiimage"]) != (digest, settings):
            raise ValueError(f"{out_dir} was written with other settings; move it away first")

    ### Step-1:- Per-image pruning check on the first item, then meta.json
    first = multiimage_inputs(vlm, items[0], cfg)
    check = check_per_image(vlm, first, extract_visual_tokens(vlm, first)[1], items[0], cfg)
    provenance = {"gpu_type": gpu, "git_hash": git_hash(), "config_hash": digest, "seed": cfg["splits"]["seed"],
                  "server": server_name(), "torch_version": str(torch.__version__),
                  "transformers_version": transformers.__version__}
    meta_path.write_text(json.dumps({**provenance, "kind": "multiimage", "multiimage": settings,
                                     "items": [item.item_id for item in items], "check": check}, indent=1))

    ### Step-2:- Per item: the tower once, per k one per-image compression, per R one answer
    path = out_dir / f"rows_{digest}.jsonl"
    old_rows = read_results(path) if path.exists() else []
    done = {(row["item_id"], row["k"], row["R"]) for row in old_rows}
    params = cost_params(vlm.model)
    generated = 0
    with path.open("w") as handle:  # rewrite the readable rows: a half-written last line is dropped
        handle.writelines(json.dumps(row) + "\n" for row in old_rows)
        handle.flush()
        for number, item in enumerate(items, 1):
            todo = {k: [R for R in run_Rs if (item.item_id, k, R) not in done] for k in run_ks}
            if not any(todo.values()):
                continue
            inputs = multiimage_inputs(vlm, item, cfg)
            vision_outputs = extract_visual_tokens(vlm, inputs)[1]
            for k, Rs in todo.items():
                if not Rs:
                    continue
                packed, infos = compress_per_image(vlm, inputs, vision_outputs, item, k, cfg)
                for R in Rs:
                    set_loops(vlm, R)
                    gen = generate_answers(vlm, [packed], cfg)[0]
                    row = _row(item, cfg, k, R, gen, infos, params, packed["input_ids"].shape[1])
                    handle.write(json.dumps({**row, **mark, **provenance}) + "\n")
                    handle.flush()
                    generated += 1
            print(f"[{number}/{len(items)}] item {item.item_id}: {len(item.meta['images'])} images")
    return generated


def multiimage_table(out_dir: str | Path, cfg: dict) -> pd.DataFrame:
    """Accuracy, mean kept visual tokens and mean FLOPs per (k, R); saved as multiimage_cells.csv."""
    out_dir = Path(out_dir)
    rows = pd.DataFrame(read_results(out_dir / f"rows_{config_hash(cfg)}.jsonl"))
    rows["n_vis_total"] = rows["n_vis"].map(sum)
    table = rows.groupby(["k", "R"], as_index=False).agg(
        n=("correct", "size"), acc=("correct", "mean"), n_vis=("n_vis_total", "mean"), flops=("flops_total", "mean"))
    table["acc"] *= 100.0
    table.to_csv(out_dir / "multiimage_cells.csv", index=False)
    return table
