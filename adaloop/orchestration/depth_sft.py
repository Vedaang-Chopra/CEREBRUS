"""Variable-depth LoRA checks, training, and resumable dev evaluation."""
import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from adaloop.core.cost.flops import cost_params, row_flops
from adaloop.core.model.budget import generate_answers
from adaloop.core.model.gold_nll import gold_targets, teacher_forced_logp
from adaloop.core.model.loops import set_loops
from adaloop.core.train.depth_sft import depth_nll, depth_weights, gold_answer_ids, sample_backward
from adaloop.core.train.distill import training_mode
from adaloop.core.train.lora import lora_parameters, target_layer
from adaloop.orchestration.compress import compress
from adaloop.orchestration.evaluate import result_row
from adaloop.orchestration.full_run import LOADERS
from adaloop.orchestration.inputs import item_inputs
from adaloop.orchestration.teacher_cache import TRAIN_SPLIT, teacher_items, teacher_run_config
from adaloop.orchestration.train_lora import load_train_state, save_train_state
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
    while any(sum(bool(gold_targets(item.meta.get("grader", "exact"), item.answers,
                                   cfg["depth_sft"]["scored_graders"]))
                  for item in candidates if item.benchmark == benchmark) < offset + n_per_benchmark
              for benchmark in cfg["teacher"]["benchmarks"]):
        expanded = teacher_items(cfg, root, limit=limit * 2, lazy=True)
        if len(expanded) == len(candidates):
            break
        candidates, limit = expanded, limit * 2
    result = []
    for benchmark in cfg["teacher"]["benchmarks"]:
        group = [item for item in candidates if item.benchmark == benchmark][offset:]
        valid = [item for item in group if gold_targets(item.meta.get("grader", "exact"), item.answers,
                                                       cfg["depth_sft"]["scored_graders"])]
        chosen = valid[:n_per_benchmark]
        if len(chosen) != n_per_benchmark:
            raise ValueError(f"{benchmark}: only {len(chosen)} scorable training items, requested {n_per_benchmark}")
        last_id = chosen[-1].item_id
        last = next(index + 1 for index, item in enumerate(group) if item.item_id == last_id)
        print(f"{benchmark}: skipped {last - len(chosen)} unscorable items")
        result.extend(chosen)
    assert all(item.split == TRAIN_SPLIT for item in result), "training items must be lora_train"
    return result


def dev_items(cfg: dict, root: str | Path, n_per_benchmark: int) -> list[Item]:
    """First dev items of each configured benchmark, in manifest order."""
    return [item for benchmark in cfg["teacher"]["benchmarks"]
            for item in LOADERS[benchmark](cfg, "dev", limit=n_per_benchmark, root=root, lazy=True)]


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


def train_depth_sft(vlm: LoadedVLM, peft_model: "PeftModel", items: Sequence[Item], cfg: dict, variant: str,
                    out_dir: str | Path, steps: int, eff_batch: int) -> list[dict]:
    """Train and checkpoint one variable-depth adapter, resuming an identical run."""
    if not items or any(item.split != TRAIN_SPLIT for item in items) or steps < 1 or eff_batch < 1:
        raise ValueError("training requires lora_train items and positive steps and eff_batch")
    settings, train = cfg["depth_sft"], cfg["train"]
    spec = settings["variants"][variant]
    weights = depth_weights(spec["weights"], settings["R_max"])
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    params = lora_parameters(vlm)
    optimizer = torch.optim.AdamW(params.values(), lr=settings["lr"], weight_decay=train["weight_decay"])
    record = {"variant": variant, "seed": settings["seed"], "eff_batch": eff_batch,
              "items_hash": config_hash({"items": [[i.benchmark, i.item_id] for i in items]}),
              "config_hash": config_hash({"depth_sft": {k: settings[k] for k in ("R_max", "lr", "answer_lead", "scored_graders")},
                                          "variant": spec, "lora": cfg["lora"], "train": train})}
    history = load_train_state(vlm, params, optimizer, record, out)
    (out / "run.json").write_text(json.dumps({**record, "steps": steps, "git_hash": git_hash(),
                                               "gpu_type": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}, indent=1))
    with training_mode(vlm, train["gradient_checkpointing"]):
        for step in range(len(history), steps):
            if torch.cuda.is_available():
                cuda_sync()
                reset_peak_memory()
            start = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            samples = []
            for index in range(step * eff_batch, (step + 1) * eff_batch):
                epoch, position = divmod(index, len(items))
                order = np.random.default_rng(settings["seed"] + epoch).permutation(len(items))
                item = items[int(order[position])]
                ids = gold_answer_ids(vlm, item, cfg)
                if ids is None:
                    raise ValueError(f"unscorable item {item.item_id}")
                inputs = item_inputs(vlm, item, teacher_run_config(cfg))
                samples.append(sample_backward(vlm, inputs, ids, weights, spec["beta"], settings["R_max"], 1 / eff_batch))
            row = {key: sum(sample[key] for sample in samples) / eff_batch for key in samples[0]}
            row["step"] = step
            row["grad_norm"] = float(torch.nn.utils.clip_grad_norm_(params.values(), train["max_grad_norm"]))
            optimizer.step()
            if torch.cuda.is_available():
                cuda_sync()
            row["step_s"] = time.perf_counter() - start
            row["peak_mem_gb"] = max((torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())), default=0) / 1024**3
            history.append(row)
            if (step + 1) % 10 == 0:
                nlls = ", ".join(f"{row[f'nll_{r}']:.4f}" for r in range(1, settings["R_max"] + 1))
                print(f"[{step + 1}/{steps}] {variant} loss {row['loss']:.4f} | nll r1..r5 {nlls} | {row['step_s']:.1f}s | {row['peak_mem_gb']:.1f} GB")
            if (step + 1) % train["checkpoint_every"] == 0 or step + 1 == steps:
                save_train_state(peft_model, params, optimizer, history, out)
    optimizer.zero_grad(set_to_none=True)
    return history


def depth_eval_rows(vlm: LoadedVLM, items: Sequence[Item], cfg: dict, model_variant: str, rerun_id: int,
                    out_path: str | Path) -> list[dict]:
    """Append missing greedy dev rows for one variant and rerun to the requested JSONL."""
    if any(item.split != "dev" for item in items):
        raise ValueError("depth evaluation accepts dev items only; test is sealed")
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []
    run_cfg = {**teacher_run_config(cfg), "compressor": "none", "k": 1.0}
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
            inputs, info = compress(vlm, item_inputs(vlm, item, run_cfg), item, 1.0, run_cfg)
            for r in missing:
                set_loops(vlm, r)
                gen = generate_answers(vlm, [inputs], run_cfg)[0]
                row = result_row(item, run_cfg, r, gen, batch_size=1, info=info)
                row.update(row_flops(params, row))
                row.update({"dataset": item.benchmark, "method": "none", "model_variant": model_variant,
                            "rerun_id": rerun_id, "seed": cfg["depth_sft"]["seed"], "run_hash": run_hash,
                            "run_tag": f"{model_variant}_rerun{rerun_id}", "git_hash": git_hash(),
                            "gpu_type": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"})
                handle.write(json.dumps(row) + "\n")
                handle.flush()
                rows.append(row)
    return rows
