"""Run variable-depth LoRA checks, training, and dev evaluation on one GPU group."""
import argparse
import csv
import hashlib
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.gpus import select_gpu_group
from utils.io import load_config


def write_json(path: Path, data: object) -> None:
    """Write a JSON check record."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2))


def run_check(api, vlm, cfg: dict, root: Path) -> None:
    """Run readout, pass-gradient, and one throwaway optimizer-step checks."""
    import torch

    items = api.sft_items(cfg, ROOT, 1)
    peft_model = api.attach_lora(vlm, cfg)
    folder = root / "checks"
    folder.mkdir(parents=True, exist_ok=True)
    readout = api.readout_check(vlm, items, cfg)
    with (folder / "readout.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(readout[0]))
        writer.writeheader()
        writer.writerows(readout)
    grad = api.grad_flow_check(vlm, items[0], cfg)
    write_json(folder / "grad_flow.json", grad)
    params = api.lora_parameters(vlm)
    optimizer = torch.optim.AdamW(params.values(), lr=cfg["depth_sft"]["lr"], weight_decay=cfg["train"]["weight_decay"])
    inputs = api.item_inputs(vlm, items[0], api.teacher_run_config(cfg))
    ids = api.gold_answer_ids(vlm, items[0], cfg)
    settings = cfg["depth_sft"]
    variant = settings["variants"]["progressive"]
    torch.cuda.synchronize()
    for i in range(torch.cuda.device_count()):
        torch.cuda.reset_peak_memory_stats(i)
    start = time.perf_counter()
    with api.training_mode(vlm, cfg["train"]["gradient_checkpointing"]):
        loss = api.sample_backward(vlm, inputs, ids, api.depth_weights(variant["weights"], settings["R_max"]),
                                   variant["beta"], settings["R_max"], 1.0)
        torch.nn.utils.clip_grad_norm_(params.values(), cfg["train"]["max_grad_norm"])
        optimizer.step()
    torch.cuda.synchronize()
    step = {**loss, "step_s": time.perf_counter() - start,
            "peak_mem_gb": max(torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())) / 1024**3,
            "git_hash": api.git_hash(), "gpu_type": torch.cuda.get_device_name(0)}
    write_json(folder / "step.json", step)
    api.remove_lora(peft_model)
    print(json.dumps(step, indent=2))
    if any(not math.isfinite(row["abs_diff"]) or row["abs_diff"] > 0.02 for row in readout) or any(
            v is None or not math.isfinite(v) or v <= 0 for v in grad["pass_grad_norms"]):
        raise SystemExit("FAIL readout or pass gradient check")
    print("PASS readout and pass gradients")


def run_training(api, vlm, cfg: dict, root: Path, variant: str, stage: str) -> None:
    """Run the configured overfit or pilot training, with fixed overfit probes."""
    settings = cfg["depth_sft"][stage]
    if stage == "overfit":
        cfg = {**cfg, "depth_sft": {**cfg["depth_sft"], "lr": settings["lr"]}}
    items = api.sft_items(cfg, ROOT, settings["n_per_benchmark"])
    peft_model = api.attach_lora(vlm, cfg)
    folder = root / f"{stage}_{variant}"
    if stage == "overfit":
        initial_path = folder / "initial_nll.json"
        if not initial_path.exists():
            if (folder / "train_state.pt").exists():
                raise RuntimeError("cannot resume overfit without its initial_nll.json")
            write_json(initial_path, api.depth_nll_probe(vlm, items, cfg))
        initial = json.loads(initial_path.read_text())
    history = api.train_depth_sft(vlm, peft_model, items, cfg, variant, folder, settings["steps"], settings["eff_batch"])
    if stage == "overfit":
        final = api.depth_nll_probe(vlm, items, cfg)
        passed = all(final[key] < settings["pass_ratio"] * initial[key] for key in initial)
        write_json(folder / "overfit_check.json", {"initial": initial, "final": final, "passed": passed})
        print("PASS overfit" if passed else "FAIL overfit")
        if not passed:
            raise SystemExit(1)
    print(f"{len(history)} steps | {folder}")


def main() -> None:
    """Select physical GPUs before model imports and execute the selected command."""
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["check", "overfit", "train", "eval"])
    parser.add_argument("--gpus", default="0,1")
    parser.add_argument("--variant", choices=["uniform", "progressive"])
    parser.add_argument("--stage", choices=["pilot"], default="pilot")
    parser.add_argument("--model", choices=["base", "uniform", "progressive"])
    parser.add_argument("--rerun", type=int, default=0)
    args = parser.parse_args()
    if args.command in ("overfit", "train") and not args.variant:
        parser.error("--variant is required for overfit and train")
    if args.command == "eval" and not args.model:
        parser.error("--model is required for eval")
    cfg = load_config(ROOT / "configs/depth_sft.yaml")
    ids = [int(value) for value in args.gpus.split(",")]
    select_gpu_group({**cfg, "gpu_groups": [ids]}, group=0)
    from adaloop import api

    root = ROOT / cfg["depth_sft"]["out_dir"]
    vlm = api.load_model(cfg)
    if args.command == "check":
        run_check(api, vlm, cfg, root)
    elif args.command in ("overfit", "train"):
        run_training(api, vlm, cfg, root, args.variant, "overfit" if args.command == "overfit" else args.stage)
    else:
        if args.rerun not in cfg["depth_sft"]["eval"]["reruns"]:
            parser.error("rerun is not configured")
        if args.model != "base":
            adapter = root / f"pilot_{args.model}" / "adapter"
            weights = adapter / "adapter_model.safetensors"
            digest = hashlib.sha256(weights.read_bytes()).hexdigest()
            cfg = {**cfg, "depth_sft_adapter_hash": digest}
            api.load_lora(vlm, adapter)
        items = api.dev_items(cfg, ROOT, cfg["depth_sft"]["eval"]["n_per_benchmark"])
        path = root / "eval" / f"{args.model}_rerun{args.rerun}.jsonl"
        rows = api.depth_eval_rows(vlm, items, cfg, args.model, args.rerun, path)
        print(f"{len(rows)} rows | {path}")


if __name__ == "__main__":
    main()
