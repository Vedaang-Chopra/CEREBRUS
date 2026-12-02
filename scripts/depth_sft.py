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
    accumulation = api.grad_accum_check(vlm, items, cfg, cfg["depth_sft"]["pilot_v2"]["eff_batch"])
    write_json(folder / "grad_accum.json", accumulation)
    assert accumulation["max_relative_difference"] < 2e-2, f"gradient accumulation mismatch: {accumulation}"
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
    """Run one configured v2 stage and its validation checkpoints."""
    settings = cfg["depth_sft"][stage]
    if stage == "mix2k":
        items = api.load_mix(cfg, ROOT, "sft_train")
        val_items = api.spread_items(api.load_mix(cfg, ROOT, "sft_val"), settings["val_max_items"])
        longest = max(len(api.gold_answer_ids(vlm, item, cfg)) for item in items)
        assert cfg["depth_sft"]["eval"]["max_new_tokens"] >= longest + 8, f"max_new_tokens too small for {longest}-token target"
    else:
        items = api.sft_items(cfg, ROOT, settings["n_per_benchmark"])
        val_items = api.pilot_validation_items(cfg, ROOT, items, settings["val_n_per_benchmark"])
    peft_model = api.attach_lora(vlm, cfg)
    folder = root / f"{stage}_{variant}"
    steps = api.training_steps(settings, len(items))
    history = api.train_depth_sft(vlm, peft_model, items, cfg, variant, folder, steps, settings["eff_batch"],
                                  val_items, settings)
    print(f"{len(history)} steps | {folder}")


def run_inspect(api, vlm, cfg: dict, root: Path, stage: str, count: int) -> None:
    """Save training examples, prompt tokens and loss positions for review."""
    settings = cfg["depth_sft"][stage]
    items = (api.load_mix(cfg, ROOT, "sft_train") if stage == "mix2k" else
             api.sft_items(cfg, ROOT, settings["n_per_benchmark"]))
    rows = api.inspect_depth_items(vlm, api.spread_items(items, count), cfg)
    folder = root / stage / "inspect"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "examples.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    (folder / "examples.md").write_text("\n\n".join(
        f"### {row['benchmark']} / {row['item_id']}\n\n```json\n{json.dumps(row, indent=2, ensure_ascii=False)}\n```"
        for row in rows) + "\n")
    print(f"{len(rows)} inspection examples | {folder}")


def run_textcheck(api, vlm, cfg: dict, root: Path) -> None:
    """Check a text-only and AndroidControl mixture item at all depths."""
    pool = api.load_mix(cfg, ROOT, "sft_train")
    items = [next(item for item in pool if item.benchmark == name) for name in ("gsm8k", "androidcontrol")]
    rows = api.textcheck_depth(vlm, items, cfg)
    write_json(root / "checks" / "textcheck.json", rows)
    print(json.dumps(rows, indent=2, ensure_ascii=False))


def eval_items(api, cfg: dict, kind: str) -> list:
    """Load the requested dev set, omitting graders without a deterministic score."""
    settings = cfg["depth_sft"]["eval"]
    if kind == "main":
        items = api.dev_items(cfg, ROOT, settings["n_per_benchmark"])
        assert all(item.split == "dev" for item in items), "main evaluation must use project dev only"
        return items
    extra_cfg = load_config(ROOT / "configs/extra_datasets.yaml")
    extra = extra_cfg["extra_benchmarks"]

    def extra_dev(source):
        sizes = extra["sets"][source].get("sizes", extra["sizes"])
        assert "test" not in sizes, f"{source}: project test partition is sealed"
        return [item for item in api.load_extra_train(extra_cfg, source, root=ROOT) if item.split == "dev"]

    if kind == "heldout":
        sources = settings["heldout"]
        items = []
        for source, count in sources.items():
            items.extend(extra_dev(source)[:count])
    else:
        items = api.load_mix(cfg, ROOT, "sft_dev")
        assert all(item.split == "sft_dev" for item in items), "mixture evaluation must use sft_dev only"
        sources = cfg["sft_mix"]["sources"]
        for source, spec in sources.items():
            if spec["kind"] == "main":
                main = api.dev_items(cfg, ROOT, settings["n_per_benchmark"])
                assert all(item.split == "dev" for item in main), "main evaluation must use project dev only"
                items.extend(item for item in main if item.benchmark == source)
            elif spec["kind"] == "extra":
                items.extend(extra_dev(source))
    assert all(item.split in ("dev", "sft_dev") for item in items), "project test partition is sealed"
    graded = [item for item in items if item.meta.get("grader") not in ("judge", "point")]
    print(f"{kind}: skipped {len(items) - len(graded)} judge/point items")
    return graded


def main() -> None:
    """Select physical GPUs before model imports and execute the selected command."""
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["check", "train", "eval", "inspect", "textcheck"])
    parser.add_argument("--gpus", default="0,1")
    parser.add_argument("--variant", choices=["standard", "uniform", "progressive"])
    parser.add_argument("--stage", choices=["pilot_v2", "mix2k"], default="pilot_v2")
    parser.add_argument("--model", choices=["base", "standard", "uniform", "progressive"])
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--items", choices=["main", "heldout", "mix_dev"], default="main")
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--rerun", type=int, default=0)
    args = parser.parse_args()
    if args.command == "train" and not args.variant:
        parser.error("--variant is required for train")
    if args.command == "inspect" and args.stage not in ("pilot_v2", "mix2k"):
        parser.error("inspect requires --stage pilot_v2 or mix2k")
    if args.command == "inspect" and args.n < 1:
        parser.error("--n must be positive")
    cfg = load_config(ROOT / "configs/depth_sft_mix.yaml")
    ids = [int(value) for value in args.gpus.split(",")]
    select_gpu_group({**cfg, "gpu_groups": [ids]}, group=0)
    from adaloop import api

    root = ROOT / cfg["depth_sft"]["out_dir"]
    vlm = api.load_model(cfg)
    if args.command == "check":
        run_check(api, vlm, cfg, root)
    elif args.command == "inspect":
        run_inspect(api, vlm, cfg, root, args.stage, args.n)
    elif args.command == "textcheck":
        run_textcheck(api, vlm, cfg, root)
    elif args.command == "train":
        run_training(api, vlm, cfg, root, args.variant, args.stage)
    else:
        if args.rerun not in cfg["depth_sft"]["eval"]["reruns"]:
            parser.error("rerun is not configured")
        adapter = args.adapter
        if adapter is None and args.model and args.model != "base":
            adapter = (root / f"{args.stage}_standard" / "best" if args.model == "standard" else
                       root / f"pilot_{args.model}" / "adapter")
        if adapter is not None:
            weights = adapter / "adapter_model.safetensors"
            digest = hashlib.sha256(weights.read_bytes()).hexdigest()
            cfg = {**cfg, "depth_sft_adapter_hash": digest}
            api.load_lora(vlm, adapter)
        model_tag = "base" if adapter is None else "_".join(adapter.parts[-3:]).replace("/", "_")
        items = eval_items(api, cfg, args.items)
        path = root / cfg["depth_sft"]["eval"]["out_dir"] / f"{model_tag}_{args.items}_rerun{args.rerun}.jsonl"
        rows = api.depth_eval_rows(vlm, items, cfg, model_tag, args.rerun, path)
        print(f"{len(rows)} rows | {path}")


if __name__ == "__main__":
    main()
