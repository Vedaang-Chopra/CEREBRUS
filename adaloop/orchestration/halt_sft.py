"""Training and evaluation steps for simulated early-exit SFT."""
import json
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import torch

from adaloop.core.controller.halting import HaltGate, calibrate_tau, exit_distribution, halting_losses, policy_tables
from adaloop.core.cost.flops import cost_params, flops_prefill
from adaloop.core.model.budget import generate_answers
from adaloop.core.model.hooks import record_pass_states
from adaloop.core.model.loops import set_loops
from adaloop.core.model.prompting import append_ids
from adaloop.core.train.depth_sft import depth_nll, gold_answer_ids, train_flops
from adaloop.core.train.distill import training_mode
from adaloop.core.train.lora import lora_parameters, save_lora
from adaloop.orchestration.depth_sft import (average_sample_metrics, check_eval_splits, depth_eval_rows,
                                              depth_nll_probe, depth_scheduler, scheduled_item, validation_scores)
from adaloop.orchestration.inputs import item_inputs
from adaloop.orchestration.teacher_cache import teacher_run_config
from adaloop.schemas.items import Item
from adaloop.schemas.vlm import LoadedVLM
from utils.timing import cuda_sync, reset_peak_memory


def make_halt_gate(vlm: LoadedVLM, cfg: dict) -> HaltGate:
    """Create the float32 gate using the configured exit prior."""
    settings = cfg["halt_sft"]
    if settings["prior"] != "uniform":
        raise ValueError("only the uniform exit prior is configured")
    hidden = vlm.model.model.language_model.config.hidden_size
    return HaltGate(hidden, settings["R_max"])


def prompt_pass_states(vlm: LoadedVLM, inputs: Mapping, R_max: int) -> torch.Tensor:
    """Capture detached pass states at the last prompt token, with no target tokens."""
    set_loops(vlm, R_max)
    position = inputs["input_ids"].shape[1] - 1
    with torch.no_grad(), record_pass_states(vlm, position=position) as states:
        vlm.model(**inputs, use_cache=False, logits_to_keep=1)
    if len(states) != R_max:
        raise RuntimeError(f"expected {R_max} pass states, got {len(states)}")
    return torch.stack(states)


def gate_probabilities(gate: HaltGate, states: torch.Tensor) -> torch.Tensor:
    """Compute conditional probabilities from detached prompt states."""
    states = states.detach().to(gate.weight.device)
    return torch.stack([gate(states[r - 1:r], r) for r in range(1, len(states))], dim=1)


def normalized_prefill_cost(params, n_tokens: int, hidden: int, R_max: int) -> torch.Tensor:
    """Normalized simulated prompt FLOPs including gate calls up to exit."""
    costs = [flops_prefill(params, n_tokens, r) + 2 * hidden * min(r, R_max - 1)
             for r in range(1, R_max + 1)]
    return torch.tensor([value / costs[-1] for value in costs], dtype=torch.float32)


def halt_sample_backward(vlm: LoadedVLM, gate: HaltGate, inputs: Mapping, ids: torch.Tensor,
                         params, cfg: dict, scale: float) -> dict:
    """Backpropagate detached-gate weighted SFT and detached-CE gate objectives."""
    settings = cfg["halt_sft"]
    R = settings["R_max"]
    states = prompt_pass_states(vlm, inputs, R)
    q = exit_distribution(gate_probabilities(gate, states))
    values = []
    for r in range(1, R + 1):
        ce = depth_nll(vlm, inputs, ids, r)
        if not torch.isfinite(ce):
            raise RuntimeError(f"non-finite NLL at depth {r}")
        values.append(float(ce.detach()))
        (scale * (q[0, r - 1].detach().to(ce.device) + settings["alpha"] / R) * ce).backward()
    costs = normalized_prefill_cost(params, inputs["input_ids"].shape[1], gate.weight.numel(), R)
    prior = torch.full((R,), 1 / R, device=q.device)
    losses = halting_losses(q, torch.tensor([values], device=q.device), costs, settings["lam"], settings["beta"], prior)
    (scale * losses["gate"]).backward()
    row = {f"nll_{r}": value for r, value in enumerate(values, 1)}
    row.update({f"q_{r}": float(value) for r, value in enumerate(q.detach()[0], 1)})
    row.update({name: float(losses[name].detach()) for name in ("exp_ce", "exp_cost", "kl")})
    row["loss"] = float(losses["gate"].detach()) + settings["alpha"] * sum(values) / R
    return row


def halt_eval_rows(vlm: LoadedVLM, gate: HaltGate, items: Sequence[Item], cfg: dict,
                   tag: str, path: str | Path) -> list[dict]:
    """Save depth rows with per-item gate probabilities and simulated FLOPs."""
    check_eval_splits(items)
    path = Path(path)
    raw_path = path.with_name(path.stem + "_depth.jsonl")
    rows = depth_eval_rows(vlm, items, cfg, tag, 0, raw_path)
    R = cfg["halt_sft"]["R_max"]
    params = cost_params(vlm.model)
    result = []
    for item in items:
        inputs = item_inputs(vlm, item, teacher_run_config(cfg))
        p = gate_probabilities(gate, prompt_pass_states(vlm, inputs, R)).detach()[0].tolist()
        costs = normalized_prefill_cost(params, inputs["input_ids"].shape[1], gate.weight.numel(), R).tolist()
        matched = [row for row in rows if row["benchmark"] == item.benchmark and row["item_id"] == item.item_id]
        if len(matched) != R:
            raise ValueError(f"missing depth rows for {item.benchmark}/{item.item_id}")
        actual = {row["R"]: row["flops_prefill"] + row["flops_decode"] +
                  2 * gate.weight.numel() * min(row["R"], R - 1)
                  for row in matched}
        for row in matched:
            depth = row["R"]
            result.append({**row, "gate_probs": p, "normalized_prefill_cost": costs[depth - 1],
                           "simulated_exit_flops": actual[depth], "normalized_simulated_cost": actual[depth] / actual[R],
                           "simulated_exit": True, "wall_clock_latency_measured": False,
                           "ttft_s": None, "generate_s": None})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in result))
    return result


def halt_policy_inputs(rows: Sequence[dict], R_max: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Arrange complete per-depth rows into aligned policy arrays."""
    groups = {}
    for row in rows:
        groups.setdefault((row["benchmark"], row["item_id"]), {})[row["R"]] = row
    probs, correct, cost = [], [], []
    for group in groups.values():
        if set(group) != set(range(1, R_max + 1)):
            raise ValueError("each item must have every depth")
        probs.append(group[1]["gate_probs"])
        correct.append([group[r]["correct"] for r in range(1, R_max + 1)])
        cost.append([group[r]["normalized_simulated_cost"] for r in range(1, R_max + 1)])
    if not groups or any(value is None for group in correct for value in group):
        raise ValueError("policy comparison needs graded items")
    return np.asarray(probs), np.asarray(correct, dtype=float), np.asarray(cost)


def validate_halt_sft(vlm: LoadedVLM, peft_model, gate: HaltGate, items: Sequence[Item], cfg: dict,
                      out: Path, step: int) -> dict:
    """Evaluate all depths, calibrate on validation, and save a checkpoint."""
    start = time.perf_counter()
    settings = cfg["halt_sft"]
    rows = halt_eval_rows(vlm, gate, items, cfg, f"halt_step_{step:04d}", out / "val_rows" / f"step_{step:04d}.jsonl")
    p, correct, cost = halt_policy_inputs(rows, settings["R_max"])
    tau = calibrate_tau(p, correct, cost, settings["lam"], settings["taus"])
    table = policy_tables(p, correct, cost, sorted(set(settings["taus"] + [0.5, tau])))
    selected = table[(table.policy == "threshold") & (table.tau == tau)].iloc[0]
    half = table[(table.policy == "threshold") & (table.tau == 0.5)].iloc[0]
    random = table[table.policy == "probabilistic"].iloc[0]
    oracle = table[table.policy == "oracle"].iloc[0]
    record = {"step": step, **depth_nll_probe(vlm, items, cfg), "tau": tau,
              "threshold_acc": float(selected.accuracy), "threshold_cost": float(selected.cost),
              "threshold_05_acc": float(half.accuracy), "threshold_05_cost": float(half.cost),
              "probabilistic_acc": float(random.accuracy), "probabilistic_cost": float(random.cost),
              "oracle_acc": float(oracle.accuracy), "oracle_cost": float(oracle.cost),
              "select_score": float(selected.accuracy - settings["lam"] * selected.cost),
              "wall_s": time.perf_counter() - start}
    depth_scores = validation_scores(rows, settings["R_max"])
    record.update({key: value for key, value in depth_scores.items() if key != "select_score"})
    checkpoint = out / "ckpt" / f"step_{step:04d}"
    save_halt_checkpoint(peft_model, gate, record, checkpoint)
    best_path = out / "best.json"
    best = json.loads(best_path.read_text()) if best_path.exists() else None
    if best is None or record["select_score"] > best["select_score"]:
        save_halt_checkpoint(peft_model, gate, record, out / "best")
        best_path.write_text(json.dumps(record, indent=2))
    with (out / "val_history.jsonl").open("a") as handle:
        handle.write(json.dumps(record) + "\n")
    table.to_csv(out / "val_rows" / f"step_{step:04d}_policies.csv", index=False)
    return record


def save_halt_checkpoint(peft_model, gate: HaltGate, record: dict, path: Path) -> None:
    """Save adapter, gate parameters and the validation-selected threshold."""
    path.mkdir(parents=True, exist_ok=True)
    save_lora(peft_model, path)
    torch.save(gate.state_dict(), path / "gate.pt")
    (path / "validation.json").write_text(json.dumps(record, indent=2))


def train_halt_sft(vlm: LoadedVLM, peft_model, gate: HaltGate, items: Sequence[Item],
                   val_items: Sequence[Item], cfg: dict, stage: dict, out: str | Path, steps: int) -> list[dict]:
    """Train LoRA and gate with per-depth gradient accumulation and validation."""
    if not items or not val_items or steps < 1 or any(item.split != "sft_train" for item in items):
        raise ValueError("training needs mixture training and validation items and positive steps")
    check_eval_splits(val_items)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "history.jsonl").exists() or (out / "val_history.jsonl").exists():
        raise ValueError(f"{out} already contains a run; halting SFT cannot resume it")
    settings, train = cfg["halt_sft"], cfg["train"]
    params = lora_parameters(vlm)
    optimizer = torch.optim.AdamW([{"params": list(params.values()), "lr": stage["lr"]},
                                   {"params": list(gate.parameters()), "lr": settings["gate_lr"]}],
                                  weight_decay=train["weight_decay"])
    scheduler = depth_scheduler(optimizer, stage, steps)
    costs = cost_params(vlm.model)
    history = []
    validate_halt_sft(vlm, peft_model, gate, val_items, cfg, out, 0)
    for step in range(steps):
        if torch.cuda.is_available():
            cuda_sync()
            reset_peak_memory()
        start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        samples, tokens, work = [], 0, 0
        with training_mode(vlm, train["gradient_checkpointing"]):
            for index in range(step * stage["eff_batch"], (step + 1) * stage["eff_batch"]):
                item = scheduled_item(items, index, cfg["depth_sft"]["seed"])
                ids = gold_answer_ids(vlm, item, cfg)
                if ids is None:
                    raise ValueError(f"unscorable item {item.item_id}")
                inputs = item_inputs(vlm, item, teacher_run_config(cfg))
                assert inputs["input_ids"].shape[0] == 1, "micro-batch must be 1"
                n_tokens = inputs["input_ids"].shape[1] + len(ids)
                tokens += n_tokens
                work += train_flops(costs, n_tokens, range(1, settings["R_max"] + 1), cfg["depth_sft"]["train_flops_factor"])
                work += flops_prefill(costs, inputs["input_ids"].shape[1], settings["R_max"])
                work += int(2 * gate.weight.numel() * (settings["R_max"] - 1) * cfg["depth_sft"]["train_flops_factor"])
                samples.append(halt_sample_backward(vlm, gate, inputs, ids, costs, cfg, 1 / stage["eff_batch"]))
            row = average_sample_metrics(samples)
            row.update(step=step + 1, epoch=(step + 1) * stage["eff_batch"] / len(items),
                       lr=optimizer.param_groups[0]["lr"], gate_lr=optimizer.param_groups[1]["lr"],
                       samples=stage["eff_batch"], train_tokens=tokens, train_flops=work)
            row["gate_grad_norm"] = float(torch.nn.utils.clip_grad_norm_(gate.parameters(), train["max_grad_norm"]))
            row["grad_norm"] = float(torch.nn.utils.clip_grad_norm_(params.values(), train["max_grad_norm"]))
            optimizer.step()
            scheduler.step()
        if torch.cuda.is_available():
            cuda_sync()
        row["step_s"] = time.perf_counter() - start
        row["tokens_per_s"] = tokens / row["step_s"]
        row["peak_mem_gb"] = max((torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())), default=0) / 1024**3
        history.append(row)
        with (out / "history.jsonl").open("a") as handle:
            handle.write(json.dumps(row) + "\n")
        if (step + 1) % stage["print_every"] == 0:
            print(f"[{step + 1}/{steps}] loss {row['loss']:.4f} | {row['step_s']:.1f}s")
        if (step + 1) % stage["eval_every"] == 0 or step + 1 == steps:
            validate_halt_sft(vlm, peft_model, gate, val_items, cfg, out, step + 1)
    return history


def gate_leakage_check(vlm: LoadedVLM, items: Sequence[Item], cfg: dict) -> list[dict]:
    """Check last-prompt state gradients cannot depend on future token embeddings."""
    R_max = cfg["halt_sft"]["R_max"]
    language = vlm.model.model.language_model
    last = language.layers[language.config.loop_layer_index_end - 1]
    result = []
    trainable = [parameter for parameter in vlm.model.parameters() if parameter.requires_grad]
    try:
        for parameter in trainable:
            parameter.requires_grad_(False)
        for item in items:
            inputs = item_inputs(vlm, item, teacher_run_config(cfg))
            ids = gold_answer_ids(vlm, item, cfg)
            if ids is None or not len(ids):
                raise ValueError(f"unscorable item {item.item_id}")
            tokens = ids.tolist()
            suffix = (tokens * (3 // len(tokens) + 1))[:3]
            longer = append_ids(inputs, suffix)
            T = inputs["input_ids"].shape[1]
            for R in sorted({1, R_max}):
                set_loops(vlm, R)
                with torch.no_grad(), record_pass_states(vlm, position=T - 1) as prompt:
                    vlm.model(**inputs, use_cache=False, logits_to_keep=1)
                if len(prompt) != R:
                    raise RuntimeError(f"expected {R} prompt pass states, got {len(prompt)}")
                embeddings, states = [], []

                def capture_embeddings(module, args, output):
                    value = output.detach().requires_grad_(True)
                    embeddings.append(value)
                    return value

                def capture_state(module, args, output):
                    states.append(output)

                handles = [language.embed_tokens.register_forward_hook(capture_embeddings),
                           last.register_forward_hook(capture_state)]
                try:
                    with torch.enable_grad():
                        vlm.model(**longer, use_cache=False, logits_to_keep=1)
                        if len(embeddings) != 1 or len(states) != R:
                            raise RuntimeError(f"expected one embedding and {R} states; got {len(embeddings)}, {len(states)}")
                        state = states[-1][0, T - 1].float()
                        generator = torch.Generator(device="cpu").manual_seed(0)
                        vector = torch.randn(state.shape, generator=generator).to(state.device)
                        grad = torch.autograd.grad((state * vector).sum(), embeddings[0])[0]
                    prompt_norm = float(grad[:, :T].float().norm())
                    future_norm = float(grad[:, T:].float().norm())
                    reference = prompt[-1].to(state.device)
                    relative_diff = float((state.detach() - reference).norm() / reference.norm().clamp_min(1e-12))
                finally:
                    for handle in handles:
                        handle.remove()
                result.append({"benchmark": item.benchmark, "item_id": item.item_id, "R": R,
                               "prompt_grad_norm": prompt_norm, "future_grad_norm": future_norm,
                               "relative_state_diff": relative_diff})
                assert future_norm == 0.0 and prompt_norm > 0.0, f"gate causality check failed: {result[-1]}"
    finally:
        for parameter in trainable:
            parameter.requires_grad_(True)
    return result


def halt_grad_check(vlm: LoadedVLM, gate: HaltGate, item: Item, cfg: dict) -> dict:
    """Check that one sample sends nonzero gradients to gate and LoRA."""
    params = lora_parameters(vlm)
    inputs = item_inputs(vlm, item, teacher_run_config(cfg))
    ids = gold_answer_ids(vlm, item, cfg)
    if ids is None:
        raise ValueError(f"unscorable item {item.item_id}")
    vlm.model.zero_grad(set_to_none=True)
    gate.zero_grad(set_to_none=True)
    with training_mode(vlm, cfg["train"]["gradient_checkpointing"]):
        row = halt_sample_backward(vlm, gate, inputs, ids, cost_params(vlm.model), cfg, 1.0)
    gate_norm = sum(float(p.grad.float().square().sum()) for p in gate.parameters() if p.grad is not None) ** 0.5
    lora_norm = sum(float(p.grad.float().square().sum()) for p in params.values() if p.grad is not None) ** 0.5
    vlm.model.zero_grad(set_to_none=True)
    gate.zero_grad(set_to_none=True)
    assert gate_norm > 0 and lora_norm > 0, "gate and LoRA must both receive gradients"
    return {**row, "gate_grad_norm": gate_norm, "lora_grad_norm": lora_norm}


def kv_depth_check(vlm: LoadedVLM, gate: HaltGate, items: Sequence[Item], cfg: dict,
                   tau: float, rows: Sequence[dict]) -> list[dict]:
    """Check simulated exit generation tokens and core-pass counts on every cached forward."""
    run_cfg = {**teacher_run_config(cfg), "compressor": "none", "k": 1.0,
               "max_new_tokens": cfg["depth_sft"]["eval"]["max_new_tokens"]}
    language = vlm.model.model.language_model
    layer = language.layers[language.config.loop_layer_index_end - 1]
    results = []
    for item in items:
        inputs = item_inputs(vlm, item, run_cfg)
        p = gate_probabilities(gate, prompt_pass_states(vlm, inputs, cfg["halt_sft"]["R_max"]))[0].detach().tolist()
        r = next((i for i, value in enumerate(p, 1) if value > tau), cfg["halt_sft"]["R_max"])
        set_loops(vlm, r)
        reference = generate_answers(vlm, [inputs], run_cfg)[0]
        recorded = next(row for row in rows if row["benchmark"] == item.benchmark and
                        row["item_id"] == item.item_id and row["R"] == r)
        assert reference.raw_text == recorded["raw_output"], "reference generation differs from depth row"
        counts = []

        def before(module, args):
            counts.append(0)

        def count(module, args, output):
            counts[-1] += 1

        handles = [language.register_forward_pre_hook(before), layer.register_forward_hook(count)]
        try:
            generated = generate_answers(vlm, [inputs], run_cfg)[0]
        finally:
            for handle in handles:
                handle.remove()
        assert torch.equal(generated.token_ids, reference.token_ids), "generated tokens differ at selected depth"
        assert counts and all(value == r for value in counts), f"incorrect core calls: {counts}, R={r}"
        results.append({"benchmark": item.benchmark, "item_id": item.item_id, "R": r,
                        "forward_pass_counts": counts, "tokens_equal": True})
    return results
