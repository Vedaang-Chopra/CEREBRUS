"""Training-free D1 condition construction and resumable evaluation."""
import json
from pathlib import Path
import zlib

from PIL import Image
from adaloop import api
from qafe.core.foveate import crop_box
from qafe.core.select import random_window, relevance_window
from qafe.core.resume import missing_conditions, row_cell, row_key

CONDITIONS = ("full", "lowres", "divprune", "global_only", "local_only", "global_random",
              "global_relevant", "global_attn", "global_oracle", "global_attn_full")
ORACLE = {"global_oracle", "global_attn_full"}


def d1_items(cfg: dict, root: str | Path, set_name: str = "A") -> list:
    """Load frozen dev-set members through the project's shared set loader."""
    sets = api.load_config(Path(root) / "configs/sets.yaml")
    sizes = {"A": sets["n_a"], "B": sets["n_b"], "B128": sets["n_b128"]}
    if set_name not in sizes:
        raise ValueError(f"Unknown QAFE set {set_name!r}; expected one of {tuple(sizes)}")
    items, missing = api.set_items(sets, sizes[set_name], root)
    selected = {"gqa", "textvqa", "docvqa", "chartqa", "screenspot", "vstar"}
    relevant_missing = {name: ids for name, ids in missing.items() if name in selected and ids}
    if relevant_missing:
        raise ValueError(f"Missing configured dev-set items: {relevant_missing}")
    return [item for item in items if item.benchmark in selected]


def _read_done(path: Path) -> set[tuple]:
    """Read completed JSONL keys, ignoring only a truncated final record."""
    done = set()
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            done.add(tuple(row[key] for key in ("item_id", "condition", "budget", "share", "crop_scale", "R")))
    return done


def _seed(item_id: str, base: int) -> int:
    """Stable item seed independent of Python hash randomization."""
    return (base + zlib.crc32(item_id.encode())) % (2**31)


def _evidence_geometry(item, size: tuple[int, int]) -> tuple[list[tuple[float, float, float, float]], tuple[float, float], float | None]:
    """Normalize supported evidence boxes and return center and area ratio."""
    width, height = size
    boxes = item.meta.get("boxes") or []
    normalized = ([(x / width, y / height, (x + w) / width, (y + h) / height) for x, y, w, h in boxes]
                  if item.benchmark == "vstar" else [tuple(map(float, box)) for box in boxes if len(box) == 4])
    valid = [(max(0., x0), max(0., y0), min(1., x1), min(1., y1))
             for x0, y0, x1, y1 in normalized if x1 > x0 and y1 > y0]
    if not valid:
        return [], (width / 2, height / 2), None
    x0, y0 = min(b[0] for b in valid), min(b[1] for b in valid)
    x1, y1 = max(b[2] for b in valid), max(b[3] for b in valid)
    return valid, ((x0 + x1) * width / 2, (y0 + y1) * height / 2), (x1 - x0) * (y1 - y0)


def _compose(image: Image.Image, thumb: Image.Image, box: tuple[int, int, int, int], layout: str) -> tuple[list[Image.Image], tuple[float, ...]]:
    """Return the selected input images and source-normalized crop box."""
    w, h = image.size
    fractions = (box[0] / w, box[1] / h, box[2] / w, box[3] / h)
    crop = image.crop(box)
    if layout == "two_images":
        return [thumb, crop], fractions
    canvas = Image.new("RGB", (thumb.width + crop.width, max(thumb.height, crop.height)), "white")
    canvas.paste(thumb, (0, 0))
    canvas.paste(crop, (thumb.width, 0))
    return [canvas], fractions


def _qafe_prompt(cfg: dict, item, layout: str) -> str:
    """Choose the image description and add grounding coordinates only for ScreenSpot."""
    prompt = cfg["qafe_prompt"] if layout == "two_images" else cfg["qafe_prompt_side_by_side"]
    if item.benchmark == "screenspot":
        prompt = f"{prompt} {cfg['qafe_prompt_grounding_suffix']}"
    return prompt


def _condition_inputs(vlm, item, cfg: dict, budget: float, share: float, scale: float,
                      R: int, layout: str, conditions: tuple[str, ...] = CONDITIONS,
                      full_inputs=None) -> list[dict]:
    """Build all baseline and foveation inputs for one matched-budget cell."""
    image = item.image.convert("RGB")
    full_inputs = full_inputs if full_inputs is not None else api.item_inputs(vlm, item, cfg)
    full_n = int((full_inputs["input_ids"] == vlm.model.config.image_token_id).sum().item())
    target = max(1, round(budget * full_n))
    global_n = max(1, round(share * target))
    local_n = max(1, target - global_n)
    thumb_side = api.lowres_res_px(vlm, image, cfg["res_px"], global_n / full_n)
    evidence, center, evidence_area = _evidence_geometry(item, image.size)
    crop_aspect = image.width / image.height
    crop_tokens = max(1, round(local_n * scale))
    needed = set(conditions)
    boxes = {}
    selector_vit_cost = selector_score_flops = 0
    relevance_gen = thumb_attn_gen = full_attn_gen = None
    full_vision = api.encode_vision(vlm, full_inputs) if "divprune" in needed else None
    thumb_conditions = needed - {"full", "lowres", "divprune"}
    thumb = api.resize_long_side(image, thumb_side)
    thumb_item_inputs = None
    thumb_grid = None
    params = None
    if thumb_conditions:
        thumb_text = f"{cfg['qafe_prompt_global']}\nQuestion: {item.question}"
        thumb_item_inputs = api.prepare_multi_image(vlm, thumb_text, [thumb], cfg.get("answer_prefill"),
                                                     cfg["prompts"]["system"], cfg["reasoning_effort"])
        thumb_grid = thumb_item_inputs["image_grid_thw"][0]
        params = api.cost_params(vlm.model)
        # the crop gets what the thumbnail actually left of the budget
        crop_tokens = max(1, round((target - int(thumb_grid.prod())) * scale))
    attn_h = int(thumb_grid[1]) if thumb_grid is not None else 1
    attn_w = int(thumb_grid[2]) if thumb_grid is not None else 1
    # The search window is the crop's footprint on the map: the crop covers this share of the image.
    probe = crop_box(image.size, (image.width / 2, image.height / 2), crop_tokens, aspect=crop_aspect)
    frac_w, frac_h = (probe[2] - probe[0]) / image.width, (probe[3] - probe[1]) / image.height
    win_h = min(attn_h, max(1, round(frac_h * attn_h)))
    win_w = min(attn_w, max(1, round(frac_w * attn_w)))
    if "global_random" in needed:
        unit = int(vlm.model.config.vision_config.patch_size * vlm.model.config.vision_config.spatial_merge_size)
        token_grid = (max(1, thumb.height // unit), max(1, thumb.width // unit))
        rand_rc = random_window(*token_grid, 1, 1, _seed(item.item_id, cfg.get("seed", 42)))
        rand_center = ((rand_rc[1] + .5) * image.width / token_grid[1],
                       (rand_rc[0] + .5) * image.height / token_grid[0])
        boxes["global_random"] = crop_box(image.size, rand_center, crop_tokens, aspect=crop_aspect)
    if needed & {"global_relevant", "local_only"}:
        assert thumb_item_inputs is not None
        thumb_vision = api.encode_vision(vlm, thumb_item_inputs)
        nouns = api.question_nouns(item.question, cfg["compression"]["crisp_lite"]["spacy_model"])
        if nouns:
            word_vectors = api.word_embeddings(vlm.model.model.get_input_embeddings(), vlm.processor.tokenizer, nouns)
            relevance = api.noun_relevance(thumb_vision.tokens, word_vectors)
            selector_score_flops = _selector_flops(len(thumb_vision.tokens),
                                                    int(thumb_vision.tokens.shape[-1]), len(nouns))
        else:
            attn_cfg = {**cfg, "max_new_tokens": cfg.get("attention_max_new_tokens", 1)}
            relevance, relevance_gen = api.attention_map(vlm, thumb_item_inputs, attn_cfg,
                                                          cfg["qafe_attention_layer"], R)
        scores = relevance.detach().float().cpu().tolist()
        score_map = [scores[r * attn_w:(r + 1) * attn_w] for r in range(attn_h)]
        peak = relevance_window(score_map, win_h, win_w)
        center_rel = ((peak[1] + win_w / 2) / attn_w * image.width,
                      (peak[0] + win_h / 2) / attn_h * image.height)
        boxes["global_relevant"] = crop_box(image.size, center_rel, crop_tokens, aspect=crop_aspect)
        selector_vit_cost = api.flops_vit(params, thumb_item_inputs["image_grid_thw"].detach().cpu().tolist())
    if "global_attn" in needed:
        assert thumb_item_inputs is not None and params is not None
        if relevance_gen is not None:
            thumb_attn, thumb_attn_gen = relevance, relevance_gen
        else:
            attn_cfg = {**cfg, "max_new_tokens": cfg.get("attention_max_new_tokens", 1)}
            thumb_attn, thumb_attn_gen = api.attention_map(vlm, thumb_item_inputs, attn_cfg,
                                                           cfg["qafe_attention_layer"], R)
        scores = thumb_attn.detach().float().cpu().tolist()
        score_map = [scores[r * attn_w:(r + 1) * attn_w] for r in range(attn_h)]
        peak = relevance_window(score_map, win_h, win_w)
        center_attn = ((peak[1] + win_w / 2) / attn_w * image.width,
                       (peak[0] + win_h / 2) / attn_h * image.height)
        boxes["global_attn"] = crop_box(image.size, center_attn, crop_tokens, aspect=crop_aspect)
        selector_vit_cost = api.flops_vit(params, thumb_item_inputs["image_grid_thw"].detach().cpu().tolist())
    if "global_oracle" in needed and evidence:
        boxes["global_oracle"] = crop_box(image.size, center, crop_tokens, aspect=crop_aspect)
    if "global_attn_full" in needed:
        attn_cfg = {**cfg, "max_new_tokens": cfg.get("attention_max_new_tokens", 1)}
        full_attn, full_attn_gen = api.attention_map(vlm, full_inputs, attn_cfg, cfg["qafe_attention_layer"], R)
        full_h, full_w = int(full_inputs["image_grid_thw"][0, 1]), int(full_inputs["image_grid_thw"][0, 2])
        scores = full_attn.detach().float().cpu().tolist()
        score_map = [scores[r * full_w:(r + 1) * full_w] for r in range(full_h)]
        full_win_h = min(full_h, max(1, round(frac_h * full_h)))
        full_win_w = min(full_w, max(1, round(frac_w * full_w)))
        peak = relevance_window(score_map, full_win_h, full_win_w)
        center_full = ((peak[1] + full_win_w / 2) / full_w * image.width,
                       (peak[0] + full_win_h / 2) / full_h * image.height)
        boxes["global_attn_full"] = crop_box(image.size, center_full, crop_tokens, aspect=crop_aspect)
    row_inputs = []
    for condition in conditions:
        if condition == "global_oracle" and not evidence:
            continue
        images = [image]
        crop_fractions = (0.0, 0.0, 1.0, 1.0)
        if condition == "lowres":
            inputs, _ = api.compress(vlm, full_inputs, item, budget, {**cfg, "compressor": "lowres"})
        elif condition == "divprune":
            packed, _ = api.compress(vlm, full_inputs, item, budget,
                                     {**cfg, "compressor": "divprune"}, vision=full_vision)
            inputs = packed
        elif condition == "full":
            inputs = full_inputs
        elif condition == "global_only":
            images = [thumb]
            text = f"{cfg['qafe_prompt_global']}\nQuestion: {item.question}"
            if item.benchmark == "screenspot":
                text = f"{cfg['qafe_prompt_global']} {cfg['qafe_prompt_grounding_suffix']}\nQuestion: {item.question}"
            inputs = api.prepare_multi_image(vlm, text, images, cfg.get("answer_prefill"),
                                             cfg["prompts"]["system"], cfg["reasoning_effort"])
        elif condition == "local_only":
            images = [image.crop(boxes["global_relevant"])]
            text = f"{cfg['qafe_prompt_local']}\nQuestion: {item.question}"
            inputs = api.prepare_multi_image(vlm, text, images, cfg.get("answer_prefill"),
                                             cfg["prompts"]["system"], cfg["reasoning_effort"])
            selected = boxes["global_relevant"]
            crop_fractions = (selected[0] / image.width, selected[1] / image.height,
                              selected[2] / image.width, selected[3] / image.height)
        else:
            selected_box = boxes[condition]
            pair, crop_fractions = _compose(image, thumb, selected_box, layout)
            prompt = _qafe_prompt(cfg, item, layout)
            text = f"{prompt}\nQuestion: {item.question}"
            inputs = api.prepare_multi_image(vlm, text, pair, cfg.get("answer_prefill"),
                                             cfg["prompts"]["system"], cfg["reasoning_effort"])
        selector_vit = selector_vit_cost if condition in ("global_relevant", "local_only", "global_attn") else 0
        selector_cost = selector_score_flops if condition in ("global_relevant", "local_only") else 0
        if condition in ("global_relevant", "local_only") and relevance_gen is not None:
            assert params is not None
            selector_cost += api.flops_prefill(params, relevance_gen.n_input_tokens, R)
            selector_cost += api.flops_decode(params, len(relevance_gen.token_ids), relevance_gen.n_input_tokens, R)
        if condition == "global_attn":
            assert params is not None and thumb_attn_gen is not None
            selector_cost = api.flops_prefill(params, thumb_attn_gen.n_input_tokens, R)
            selector_cost += api.flops_decode(params, len(thumb_attn_gen.token_ids), thumb_attn_gen.n_input_tokens, R)
        if condition == "global_attn_full":
            assert params is not None and full_attn_gen is not None
            selector_cost = api.flops_prefill(params, full_attn_gen.n_input_tokens, R)
            selector_cost += api.flops_decode(params, len(full_attn_gen.token_ids), full_attn_gen.n_input_tokens, R)
            selector_vit = api.flops_vit(params, full_inputs["image_grid_thw"].detach().cpu().tolist())
        row_inputs.append({"condition": condition, "inputs": inputs, "crop_box": crop_fractions,
                           "images": images, "N_b": target, "oracle": condition in ORACLE,
                           "full_n": full_n, "target": target, "selector_vit": selector_vit,
                           "selector_cost": selector_cost, "evidence_area": evidence_area})
    return row_inputs


def sample_d1(vlm, item, cfg: dict, budget: float, share: float, crop_scale: float, R: int,
              layout: str = "two_images", conditions: tuple[str, ...] = CONDITIONS,
              full_inputs=None) -> list[dict]:
    """Run structural checks and answer-condition records for one item and configuration cell."""
    result = []
    for condition in _condition_inputs(vlm, item, cfg, budget, share, crop_scale, R, layout,
                                       conditions, full_inputs):
        inputs = condition["inputs"]
        n_vis = int((inputs["input_ids"] == vlm.model.config.image_token_id).sum().item())
        # packed (pruned) inputs carry encoder outputs instead of a grid; the vision tower ran on the full grid
        grid_thw = inputs["image_grid_thw"] if "image_grid_thw" in inputs else api.item_inputs(vlm, item, cfg)["image_grid_thw"]
        if len(grid_thw) > 1:
            slots = api.image_slots(vlm, inputs)
            slot_counts = [int(slot.numel()) for slot in slots]
            grid_counts = [int(grid.prod()) for grid in grid_thw]
            if slot_counts != grid_counts:
                raise RuntimeError(f"Multi-image slots {slot_counts} do not match processor grids {grid_counts}")
        tolerance = max(cfg.get("tol_tokens", 4), cfg.get("tol_frac", .05) * condition["target"])
        result.append({"item_id": item.item_id, "dataset": item.benchmark, "split": item.split,
                       "question": item.question, "answers": list(item.answers), "condition": condition["condition"],
                       "oracle": condition["oracle"],
                       "budget": row_cell(condition["condition"], budget, share, crop_scale)[0],
                       "share": row_cell(condition["condition"], budget, share, crop_scale)[1],
                       "crop_scale": row_cell(condition["condition"], budget, share, crop_scale)[2],
                       "budget_role": row_cell(condition["condition"], budget, share, crop_scale)[3],
                       "R": R, "n_vis": n_vis, "N_b": condition["target"],
                       "matched": abs(n_vis - condition["target"]) <= tolerance,
                       "crop_box": condition["crop_box"], "inputs": inputs,
                       "grids": grid_thw.detach().cpu().tolist(), "full_n": condition["full_n"],
                       "selector_vit": condition["selector_vit"], "selector_cost": condition["selector_cost"],
                       "evidence_area": condition["evidence_area"]})
    return result


def _selector_flops(n_vis: int, hidden: int, n_words: int) -> int:
    """Analytic cosine-scoring cost; excludes selection bookkeeping and vision passes."""
    return 4 * hidden * (n_vis + n_words) + 2 * n_vis * n_words * hidden


def run_d1(vlm, items, cfg: dict, root: str | Path, settings: dict) -> Path:
    """Evaluate all D1 conditions and append per-dataset JSONL rows, resuming completed cells."""
    output = Path(root) / cfg["output_dir"]
    output.mkdir(parents=True, exist_ok=True)
    params = None
    for item in items:
        path = output / f"{item.benchmark}.jsonl"
        done = _read_done(path)
        image = item.image.convert("RGB")
        asset_dir = output / "assets" / f"{item.benchmark}_{_seed(item.item_id, 0)}"
        asset_dir.mkdir(parents=True, exist_ok=True)
        image_path = asset_dir / "image.png"
        if not image_path.exists():
            image.save(image_path)
        full_inputs = None
        full_n = None
        for R in settings["R_LIST"]:
            for budget in settings["BUDGETS"]:
                for share in settings["SHARES"]:
                    for scale in settings["CROP_SCALES"]:
                        missing = missing_conditions(done, item.item_id, budget, share, scale, R, CONDITIONS)
                        if not missing:
                            continue
                        missing = tuple(missing)
                        if params is None:
                            params = api.cost_params(vlm.model)
                        if full_inputs is None:
                            full_inputs = api.item_inputs(vlm, item, cfg)
                            full_n = int(full_inputs["image_grid_thw"].prod().item())
                        assert full_n is not None
                        thumb_path = asset_dir / f"thumb_b{budget:g}_g{share:g}.png"
                        if not thumb_path.exists():
                            if any(name.startswith("global_") or name == "local_only" for name in missing):
                                thumb_tokens = max(1, round(round(budget * full_n) * share))
                                thumb_side = api.lowres_res_px(vlm, image, cfg["res_px"], thumb_tokens / full_n)
                                api.resize_long_side(image, thumb_side).save(thumb_path)
                        records = sample_d1(vlm, item, cfg, budget, share, scale, R, settings["LAYOUT"],
                                            missing, full_inputs)
                        for row in records:
                            key = row_key(item.item_id, row["condition"], budget, share, scale, R)
                            if key in done:
                                continue
                            api.set_loops(vlm, R)
                            gen = api.generate_answers(vlm, [row.pop("inputs")], cfg)[0]
                            pred = api.read_answer(gen, cfg)
                            grids = row["grids"]
                            selector = row.pop("selector_cost")
                            selector_vit = row.pop("selector_vit")
                            x0, y0, x1, y1 = row["crop_box"]
                            crop_path = asset_dir / f"crop_{row['condition']}_b{budget:g}_g{share:g}_s{scale:g}.png"
                            if not crop_path.exists():
                                image.crop((round(x0 * image.width), round(y0 * image.height),
                                            round(x1 * image.width), round(y1 * image.height))).save(crop_path)
                            assert params is not None
                            cost = api.flops_multi_image(params, gen.n_input_tokens, len(gen.token_ids), R,
                                                         grids, selector)
                            cost["flops_vit"] += selector_vit
                            cost["flops_total"] += selector_vit
                            grader = item.meta.get("grader")
                            correct = (api.grade(grader, pred, list(item.answers), item.meta.get("choices"))
                                       if grader else api.score(item.benchmark, pred, item.answers))
                            row.update({"pred": pred, "correct": correct,
                                        "n_input": gen.n_input_tokens, "n_out": len(gen.token_ids),
                                        "method": row["condition"], "k": budget,
                                        "batch_size": settings["BATCH_SIZE"], "seed": _seed(item.item_id, cfg.get("seed", 42)),
                                        "run_tag": cfg.get("run_tag", "qafe_d1"), "flops_compression": 0,
                                        "flops_selector": selector, **cost, "layout": settings["LAYOUT"],
                                        "image_path": str(image_path), "thumbnail_path": str(thumb_path),
                                        "crop_path": str(crop_path)})
                            with path.open("a") as handle:
                                handle.write(json.dumps(row) + "\n")
                                handle.flush()
                            done.add(key)
                            print(f"{item.benchmark}/{item.item_id} {row['condition']} b={budget}: "
                                  f"n_vis={row['n_vis']}/{row['N_b']} matched={row['matched']}")
    return output
