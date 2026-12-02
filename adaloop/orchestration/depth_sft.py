"""Variable-depth LoRA checks, training, and resumable dev evaluation."""
import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from adaloop.core.cost.flops import cost_params, flops_total, row_flops
from adaloop.core.eval.targets import best_target
from adaloop.core.model.budget import generate_answers
from adaloop.core.model.gold_nll import teacher_forced_logp
from adaloop.core.model.loops import set_loops
from adaloop.core.model.prompting import append_ids
from adaloop.core.train.depth_sft import depth_nll, depth_weights, gold_answer_ids, lr_multiplier, sample_backward, train_flops
from adaloop.core.train.distill import training_mode
from adaloop.core.train.lora import lora_parameters, save_lora, target_layer
from adaloop.core.train.teacher import answer_log_probs
from adaloop.orchestration.compress import compress
from adaloop.orchestration.evaluate import read_answer, result_row
from adaloop.orchestration.full_run import LOADERS
from adaloop.orchestration.inputs import item_inputs
from adaloop.orchestration.teacher_cache import TRAIN_SPLIT, teacher_items, teacher_run_config
from adaloop.orchestration.train_lora import load_train_state
from adaloop.schemas.items import Item
from adaloop.schemas.vlm import LoadedVLM
from utils.hashing import config_hash, git_hash
from utils.timing import cuda_sync, reset_peak_memory

if TYPE_CHECKING:
    from peft import PeftModel


def sft_items(cfg: dict, root: str | Path, n_per_benchmark: int, offset: int = 0) -> list[Item]:
    """First requested training items per benchmark, excluding items without scorable gold."""
    if n_per_benchmark < 1 or offset < 0:
        raise ValueError("n_per_benchmark must be positive and offset nonnegative")
    limit = offset + n_per_benchmark
    candidates = teacher_items(cfg, root, limit=limit, lazy=True)
    settings = cfg["depth_sft"]

    def valid(item):
        target = best_target(item, settings["scored_graders"])
        return target is not None and target[1] >= settings["min_target_score"]
    while any(sum(valid(item)
                  for item in candidates if item.benchmark == benchmark) < offset + n_per_benchmark
              for benchmark in cfg["teacher"]["benchmarks"]):
        expanded = teacher_items(cfg, root, limit=limit * 2, lazy=True)
        if len(expanded) == len(candidates):
            break
        candidates, limit = expanded, limit * 2
    result = []
    for benchmark in cfg["teacher"]["benchmarks"]:
        group = [item for item in candidates if item.benchmark == benchmark]
        eligible = [item for item in group if valid(item)]
        chosen = eligible[offset:offset + n_per_benchmark]
        if len(chosen) != n_per_benchmark:
            raise ValueError(f"{benchmark}: only {len(chosen)} scorable training items, requested {n_per_benchmark}")
        last_id = chosen[-1].item_id
        last = next(index + 1 for index, item in enumerate(group) if item.item_id == last_id)
        considered = group[:last]
        missing = sum(best_target(item, settings["scored_graders"]) is None for item in considered)
        low = sum(not valid(item) for item in considered) - missing
        print(f"{benchmark}: dropped {missing} no target, {low} below minimum score")
        result.extend(chosen)
    assert all(item.split == TRAIN_SPLIT for item in result), "training items must be lora_train"
    return result


def dev_items(cfg: dict, root: str | Path, n_per_benchmark: int) -> list[Item]:
    """First dev items of each configured benchmark, in manifest order."""
    return [item for benchmark in cfg["teacher"]["benchmarks"]
            for item in LOADERS[benchmark](cfg, "dev", limit=n_per_benchmark, root=root, lazy=True)]


def pilot_validation_items(cfg: dict, root: str | Path, train_items: Sequence[Item], count: int) -> list[Item]:
    """Pick later eligible items with image IDs disjoint from the pilot training images."""
    settings = cfg["depth_sft"]["pilot_v2"]
    train_images = {(item.benchmark, item.image_id) for item in train_items}
    size = count
    while True:
        later = sft_items(cfg, root, size, offset=settings["n_per_benchmark"])
        groups = {benchmark: [item for item in later if item.benchmark == benchmark and
                              (item.benchmark, item.image_id) not in train_images][:count]
                  for benchmark in cfg["teacher"]["benchmarks"]}
        if all(len(group) == count for group in groups.values()):
            return [item for group in groups.values() for item in group]
        size *= 2


def spread_items(items: Sequence[Item], count: int) -> list[Item]:
    """Round-robin items by source, preserving their order within each source."""
    groups = {}
    for item in items:
        groups.setdefault(item.meta.get("source", item.benchmark), []).append(item)
    selected = []
    while len(selected) < min(count, len(items)):
        for group in groups.values():
            if group and len(selected) < count:
                selected.append(group.pop(0))
    return selected


def grad_accum_check(vlm: LoadedVLM, items: Sequence[Item], cfg: dict, eff_batch: int) -> dict:
    """Compare two separate sample gradients with their accumulated mean."""
    if len(items) != 2:
        raise ValueError("gradient accumulation check needs exactly two items")
    settings = cfg["depth_sft"]
    spec = settings["variants"]["progressive"]
    weights = depth_weights(spec["weights"], settings["R_max"])
    params = lora_parameters(vlm)
    prepared = [(item_inputs(vlm, item, teacher_run_config(cfg)), gold_answer_ids(vlm, item, cfg)) for item in items]
    assert all(inputs["input_ids"].shape[0] == 1 for inputs, _ in prepared), "micro-batch must be 1"
    gradients = []
    with training_mode(vlm, cfg["train"]["gradient_checkpointing"]):
        for inputs, ids in prepared:
            vlm.model.zero_grad(set_to_none=True)
            sample_backward(vlm, inputs, ids, weights, spec["beta"], settings["R_max"], 1.0)
            gradients.append({name: torch.zeros_like(param) if param.grad is None else param.grad.detach().clone()
                              for name, param in params.items()})
        vlm.model.zero_grad(set_to_none=True)
        for inputs, ids in prepared:
            sample_backward(vlm, inputs, ids, weights, spec["beta"], settings["R_max"], 0.5)
        differences = []
        for name, param in params.items():
            expected = (gradients[0][name] + gradients[1][name]) / 2
            actual = torch.zeros_like(param) if param.grad is None else param.grad
            scale = max(float(expected.abs().max()), float(actual.abs().max()), 1e-12)
            differences.append(float((actual - expected).abs().max()) / scale)
    vlm.model.zero_grad(set_to_none=True)
    return {"micro_batch": 1, "eff_batch": eff_batch, "max_relative_difference": max(differences)}


def inspect_depth_items(vlm: LoadedVLM, items: Sequence[Item], cfg: dict) -> list[dict]:
    """Inspect prompts, teacher-forcing positions and R=1 gold NLL."""
    tokenizer = vlm.processor.tokenizer
    rows = []
    for item in items:
        inputs = item_inputs(vlm, item, teacher_run_config(cfg))
        ids = gold_answer_ids(vlm, item, cfg)
        target = best_target(item, cfg["depth_sft"]["scored_graders"])
        if ids is None or target is None:
            raise ValueError(f"unscorable item {item.item_id}")
        prompt_ids = inputs["input_ids"][0].tolist()
        prompt_length, n = len(prompt_ids), len(ids)
        extended = append_ids(inputs, ids[:-1].tolist())
        assert extended["input_ids"].shape[1] == prompt_length + n - 1
        mask = torch.zeros(extended["input_ids"].shape[1], dtype=torch.bool)
        mask[prompt_length - 1:] = True
        positions = mask.nonzero(as_tuple=True)[0].tolist()
        assert int(mask.sum()) == n
        image_id = vlm.model.config.image_token_id
        pieces, index = [], 0
        while index < len(prompt_ids):
            if prompt_ids[index] == image_id:
                end = index + 1
                while end < len(prompt_ids) and prompt_ids[end] == image_id:
                    end += 1
                pieces.append(f"<image x {end - index}>")
                index = end
            else:
                end = index + 1
                while end < len(prompt_ids) and prompt_ids[end] != image_id:
                    end += 1
                pieces.append(tokenizer.decode(prompt_ids[index:end], skip_special_tokens=False))
                index = end
        token_text = [tokenizer.decode([value], skip_special_tokens=False) for value in ids.tolist()]
        with torch.no_grad():
            set_loops(vlm, 1)
            logp = answer_log_probs(vlm, inputs, ids)
            assert logp.shape[0] == int(mask.sum())
            nll = float(-logp.gather(1, ids.to(logp.device)[:, None]).mean())
        rows.append({"benchmark": item.benchmark, "source": item.meta.get("source", item.benchmark),
                     "item_id": item.item_id, "prompt": "".join(pieces), "answers": list(item.answers),
                     "old_target": item.answers[0], "target": target[0], "target_score": target[1],
                     "answer_ids": ids.tolist(), "answer_tokens": token_text,
                     "labels": [{"position": pos, "id": value, "token": text}
                                for pos, value, text in zip(positions, ids.tolist(), token_text)],
                     "loss_positions": n, "sequence_length": prompt_length + n - 1, "nll_1": nll})
    return rows


def textcheck_depth(vlm: LoadedVLM, items: Sequence[Item], cfg: dict) -> list[dict]:
    """Generate and score each text or Android example at every depth."""
    run_cfg = {**teacher_run_config(cfg), "max_new_tokens": cfg["depth_sft"]["eval"]["max_new_tokens"]}
    rows = []
    for item in items:
        inputs = item_inputs(vlm, item, run_cfg)
        if item.image is None and (inputs["input_ids"] == vlm.model.config.image_token_id).any():
            raise ValueError(f"text item {item.item_id} contains image tokens")
        ids = gold_answer_ids(vlm, item, cfg)
        prompt = vlm.processor.tokenizer.decode(inputs["input_ids"][0].tolist(), skip_special_tokens=False)
        predictions, nlls = {}, {}
        for r in range(1, cfg["depth_sft"]["R_max"] + 1):
            with torch.no_grad():
                nlls[str(r)] = float(depth_nll(vlm, inputs, ids, r))
            set_loops(vlm, r)
            predictions[str(r)] = read_answer(generate_answers(vlm, [inputs], run_cfg)[0], run_cfg)
        rows.append({"benchmark": item.benchmark, "item_id": item.item_id, "prompt": prompt,
                     "predictions": predictions, "nll": nlls})
    return rows


def readout_check(vlm: LoadedVLM, items: Sequence[Item], cfg: dict) -> list[dict]:
    """Compare training-mode and eval-mode teacher-forced gold NLL at each depth."""
    rows = []
    for item in items:
        ids = gold_answer_ids(vlm, item, cfg)
        if ids is None:
            raise ValueError(f"unscorable item {item.benchmark}/{item.item_id}")
        inputs = item_inputs(vlm, item, teacher_run_config(cfg))
        for R in range(1, cfg["depth_sft"]["R_max"] + 1):
            with training_mode(vlm, cfg["train"]["gradient_checkpointing"]), torch.enable_grad():
                training = float(depth_nll(vlm, inputs, ids, R).detach())
            set_loops(vlm, R)
            evaluation = float(-teacher_forced_logp(vlm, inputs, ids.tolist()).mean())
            rows.append({"benchmark": item.benchmark, "item_id": item.item_id, "R": R,
                         "training_nll": training, "eval_nll": evaluation, "abs_diff": abs(training - evaluation)})
    return rows


def grad_flow_check(vlm: LoadedVLM, item: Item, cfg: dict) -> dict:
    """Record gradients through every pass and core LoRA layer; initially only zero-B's B receives gradient."""
    R = cfg["depth_sft"]["R_max"]
    ids = gold_answer_ids(vlm, item, cfg)
    if ids is None:
        raise ValueError(f"unscorable item {item.item_id}")
    inputs = item_inputs(vlm, item, teacher_run_config(cfg))
    language = vlm.model.model.language_model
    last = language.layers[language.config.loop_layer_index_end - 1]
    norms = [None] * R
    seen = []

    def forward_hook(module, args, output):
        if len(seen) < R and output.requires_grad:
            index = len(seen)
            seen.append(index)
            output.register_hook(lambda grad, i=index: norms.__setitem__(i, float(grad.float().norm())))

    params = lora_parameters(vlm)
    vlm.model.zero_grad(set_to_none=True)
    handle = last.register_forward_hook(forward_hook)
    try:
        with training_mode(vlm, cfg["train"]["gradient_checkpointing"]), torch.enable_grad():
            depth_nll(vlm, inputs, ids, R).backward()
        squares = {i: 0.0 for i in range(language.config.loop_layer_index_start, language.config.loop_layer_index_end)}
        for name, parameter in params.items():
            if parameter.grad is not None:
                squares[target_layer(name)] += float(parameter.grad.float().square().sum())
        return {"pass_grad_norms": norms, "layer_grad_norms": {str(i): value ** 0.5 for i, value in squares.items()}}
    finally:
        handle.remove()
        vlm.model.zero_grad(set_to_none=True)


def depth_nll_probe(vlm: LoadedVLM, items: Sequence[Item], cfg: dict) -> dict:
    """Mean gold NLL per depth over a fixed item set in eval mode."""
    totals = [0.0] * cfg["depth_sft"]["R_max"]
    if not items:
        raise ValueError("probe requires items")
    with torch.no_grad():
        for item in items:
            ids = gold_answer_ids(vlm, item, cfg)
            if ids is None:
                raise ValueError(f"unscorable item {item.item_id}")
            inputs = item_inputs(vlm, item, teacher_run_config(cfg))
            for r in range(1, len(totals) + 1):
                totals[r - 1] += float(depth_nll(vlm, inputs, ids, r)) / len(items)
    return {f"nll_{r}": value for r, value in enumerate(totals, 1)}


def validation_scores(rows: Sequence[dict], R_max: int) -> dict:
    """Macro accuracy per depth and per source, plus the across-depth selection score."""
    result = {}
    for r in range(1, R_max + 1):
        cell = [row for row in rows if row["R"] == r]
        groups = {}
        for row in cell:
            if row["correct"] is None:
                raise ValueError("validation contains an ungraded item")
            groups.setdefault(row.get("source", row["benchmark"]), []).append(float(row["correct"]))
        if not groups:
            raise ValueError(f"no validation rows at R={r}")
        per_source = {name: sum(values) / len(values) for name, values in groups.items()}
        result[f"acc_{r}"] = sum(per_source.values()) / len(per_source)
        result[f"acc_by_benchmark_{r}"] = per_source
    result["select_score"] = sum(result[f"acc_{r}"] for r in range(1, R_max + 1)) / R_max
    return result


def is_better_checkpoint(score: float, best: dict | None) -> bool:
    """Only a strict improvement replaces an earlier best checkpoint."""
    return best is None or score > best["select_score"]


def validate_depth_sft(vlm: LoadedVLM, peft_model: "PeftModel", items: Sequence[Item], cfg: dict,
                       variant: str, out: Path, step: int) -> dict:
    """Evaluate, save per-depth validation rows, and retain the best adapter."""
    start = time.perf_counter()
    rows = depth_eval_rows(vlm, items, cfg, f"{variant}_step_{step:04d}", 0,
                           out / "val_rows" / f"step_{step:04d}.jsonl")
    nll = depth_nll_probe(vlm, items, cfg)
    record = {"step": step, **nll, **validation_scores(rows, cfg["depth_sft"]["R_max"]),
              "wall_s": time.perf_counter() - start}
    save_lora(peft_model, out / "ckpt" / f"step_{step:04d}")
    best_path = out / "best.json"
    best = json.loads(best_path.read_text()) if best_path.exists() else None
    if is_better_checkpoint(record["select_score"], best):
        save_lora(peft_model, out / "best")
        best_path.write_text(json.dumps(record, indent=2))
    with (out / "val_history.jsonl").open("a") as handle:
        handle.write(json.dumps(record) + "\n")
    for r in range(1, cfg["depth_sft"]["R_max"] + 1):
        print(f"validation step {step} R={r} nll {record[f'nll_{r}']:.4f} acc {record[f'acc_{r}']:.4f}")
    return record


def average_sample_metrics(samples: Sequence[dict]) -> dict:
    """Average each metric over the samples that recorded it."""
    keys = set().union(*(sample.keys() for sample in samples))
    return {key: sum(sample[key] for sample in samples if key in sample) / sum(key in sample for sample in samples)
            for key in keys}


def scheduled_item(items: Sequence[Item], index: int, seed: int) -> Item:
    """Select an item using the depth-SFT per-epoch deterministic shuffle."""
    epoch, position = divmod(index, len(items))
    order = np.random.default_rng(seed + epoch).permutation(len(items))
    return items[int(order[position])]


def depth_scheduler(optimizer: torch.optim.Optimizer, stage: dict, steps: int):
    """Create the common warmup and decay schedule for optimizer groups."""
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: lr_multiplier(
        step, steps, stage["warmup_steps"], stage["schedule"], stage.get("min_lr_ratio", 0.0)))


def train_depth_sft(vlm: LoadedVLM, peft_model: "PeftModel", items: Sequence[Item], cfg: dict, variant: str,
                    out_dir: str | Path, steps: int, eff_batch: int, val_items: Sequence[Item] = (),
                    stage: dict | None = None) -> list[dict]:
    """Train and resume a variable-depth adapter with scheduled validation."""
    if not items or any(item.split not in (TRAIN_SPLIT, "sft_train") for item in items) or steps < 1 or eff_batch < 1:
        raise ValueError("training requires permitted training items and positive steps and eff_batch")
    if any(item.split == "test" for item in val_items):
        raise ValueError("validation refuses sealed test items")
    settings, train = cfg["depth_sft"], cfg["train"]
    stage = stage or {"lr": settings["lr"], "warmup_steps": 0, "schedule": "constant",
                      "print_every": 10, "eval_every": steps}
    spec = settings["variants"][variant]
    weights = depth_weights(spec["weights"], settings["R_max"])
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    params = lora_parameters(vlm)
    optimizer = torch.optim.AdamW(params.values(), lr=stage["lr"], weight_decay=train["weight_decay"])
    scheduler = depth_scheduler(optimizer, stage, steps)
    record = {"variant": variant, "seed": settings["seed"], "eff_batch": eff_batch, "steps": steps,
              "items_hash": config_hash({"items": [[i.benchmark, i.item_id] for i in items],
                                         "val": [[i.benchmark, i.item_id] for i in val_items]}),
              "config_hash": config_hash({"stage": stage, "depth_sft": settings, "lora": cfg["lora"], "train": train})}
    history = load_train_state(vlm, params, optimizer, record, out)
    costs = cost_params(vlm.model)
    cumulative_flops = sum(row["train_flops"] for row in history)
    state_path = out / "train_state.pt"
    if state_path.exists():
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        scheduler.load_state_dict(state["scheduler"])
        (out / "history.jsonl").write_text("".join(json.dumps(entry) + "\n" for entry in history))
    (out / "run.json").write_text(json.dumps({**record, "git_hash": git_hash(),
                                               "gpu_type": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}, indent=1))
    val_path = out / "val_history.jsonl"
    validated = {json.loads(line)["step"] for line in val_path.read_text().splitlines() if line.strip()} if val_path.exists() else set()
    current = len(history)
    if val_items and (current == 0 or current % stage["eval_every"] == 0 or current == steps) and current not in validated:
        validate_depth_sft(vlm, peft_model, val_items, cfg, variant, out, current)
    for step in range(current, steps):
        if torch.cuda.is_available():
            cuda_sync()
            reset_peak_memory()
        start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        samples, tokens, step_flops = [], 0, 0
        with training_mode(vlm, train["gradient_checkpointing"]):
            language = vlm.model.model.language_model
            checkpointing = bool(getattr(language, "is_gradient_checkpointing", False) or
                                 getattr(language, "is_activation_checkpointing", False))
            for index in range(step * eff_batch, (step + 1) * eff_batch):
                item = scheduled_item(items, index, settings["seed"])
                ids = gold_answer_ids(vlm, item, cfg)
                if ids is None:
                    raise ValueError(f"unscorable item {item.item_id}")
                inputs = item_inputs(vlm, item, teacher_run_config(cfg))
                assert inputs["input_ids"].shape[0] == 1, "micro-batch must be 1"
                n_tokens = inputs["input_ids"].shape[1] + len(ids)
                tokens += n_tokens
                sample = sample_backward(vlm, inputs, ids, weights, spec["beta"], settings["R_max"], 1 / eff_batch)
                depths = [r for r in range(1, settings["R_max"] + 1) if f"nll_{r}" in sample]
                step_flops += train_flops(costs, n_tokens, depths, settings["train_flops_factor"])
                samples.append(sample)
            cumulative_flops += step_flops
            row = average_sample_metrics(samples)
            row.update(step=step + 1, epoch=(step + 1) * eff_batch / len(items), lr=optimizer.param_groups[0]["lr"],
                       grad_checkpointing=checkpointing, samples=eff_batch, train_tokens=tokens,
                       train_flops=step_flops, train_flops_cum=cumulative_flops)
            row["grad_norm"] = float(torch.nn.utils.clip_grad_norm_(params.values(), train["max_grad_norm"]))
            optimizer.step()
            scheduler.step()
        if torch.cuda.is_available():
            cuda_sync()
        row["step_s"] = time.perf_counter() - start
        row["samples_per_s"] = eff_batch / row["step_s"]
        row["tokens_per_s"] = tokens / row["step_s"]
        row["peak_mem_gb"] = max((torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())), default=0) / 1024**3
        history.append(row)
        state = {"adapter": {name: p.detach().cpu() for name, p in params.items()}, "optimizer": optimizer.state_dict(),
                 "scheduler": scheduler.state_dict(), "history": history}
        torch.save(state, out / "train_state.tmp")
        (out / "train_state.tmp").replace(state_path)
        (out / "history.jsonl").write_text("".join(json.dumps(entry) + "\n" for entry in history))
        if (step + 1) % stage["print_every"] == 0:
            nlls = ", ".join(f"R{r}={row[f'nll_{r}']:.4f}" for r in range(1, settings["R_max"] + 1)
                             if f"nll_{r}" in row)
            print(f"[{step + 1}/{steps}] {variant} loss {row['loss']:.4f} | nll {nlls} | {row['step_s']:.1f}s")
        if val_items and ((step + 1) % stage["eval_every"] == 0 or step + 1 == steps):
            validate_depth_sft(vlm, peft_model, val_items, cfg, variant, out, step + 1)
    save_lora(peft_model, out / "adapter")
    optimizer.zero_grad(set_to_none=True)
    return history


def check_eval_splits(items: Sequence[Item]) -> None:
    """Refuse the sealed test split while allowing validation and dev items."""
    if any(item.split == "test" for item in items):
        raise ValueError("depth evaluation refuses sealed test items")


def depth_eval_rows(vlm: LoadedVLM, items: Sequence[Item], cfg: dict, model_variant: str, rerun_id: int,
                    out_path: str | Path) -> list[dict]:
    """Append missing greedy dev rows for one variant and rerun to the requested JSONL."""
    check_eval_splits(items)
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []
    run_cfg = {**teacher_run_config(cfg), "compressor": "none", "k": 1.0,
               "max_new_tokens": cfg["depth_sft"]["eval"]["max_new_tokens"]}
    run_hash = config_hash({"cfg": run_cfg, "model_variant": model_variant, "rerun_id": rerun_id})
    if any(row.get("run_hash") != run_hash for row in rows):
        raise ValueError(f"{path} contains rows from a different run")
    done = {(row["benchmark"], row["item_id"], row["R"]) for row in rows}
    params = cost_params(vlm.model)
    with path.open("a") as handle:
        for item in items:
            missing = [r for r in range(1, cfg["depth_sft"]["R_max"] + 1) if (item.benchmark, item.item_id, r) not in done]
            if not missing:
                continue
            inputs = item_inputs(vlm, item, run_cfg)
            if item.image is None:
                if (inputs["input_ids"] == vlm.model.config.image_token_id).any():
                    raise ValueError(f"text item {item.item_id} contains image tokens")
                info = {"method": "none", "k": 1.0, "res_px": run_cfg["res_px"], "n_vis_full": 0,
                        "n_vis": 0, "vit_s": None, "compression_s": 0.0, "compression_flops": 0,
                        "fallback": None, "grid_hw": (0, 0)}
            else:
                inputs, info = compress(vlm, inputs, item, 1.0, run_cfg)
            for r in missing:
                set_loops(vlm, r)
                gen = generate_answers(vlm, [inputs], run_cfg)[0]
                row = result_row(item, run_cfg, r, gen, batch_size=1, info=info)
                row.update(row_flops(params, row))
                if item.image is None:
                    row.update(flops_total(params, row["n_input"], row["n_out_tokens"], r, [],
                                           n_reprefill=row.get("n_reprefill_tokens", 0)))
                row.update({"dataset": item.benchmark, "method": "none", "model_variant": model_variant,
                            "source": item.meta.get("source", item.benchmark),
                            "rerun_id": rerun_id, "seed": cfg["depth_sft"]["seed"], "run_hash": run_hash,
                            "run_tag": f"{model_variant}_rerun{rerun_id}", "git_hash": git_hash(),
                            "gpu_type": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"})
                handle.write(json.dumps(row) + "\n")
                handle.flush()
                rows.append(row)
    return rows
