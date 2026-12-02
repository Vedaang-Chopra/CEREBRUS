"""Run halting-gate checks, SFT, and simulated early-exit evaluation."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.gpus import select_gpu_group
from utils.io import load_config


def main() -> None:
    """Select GPUs before model imports and dispatch the requested stage."""
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["check", "train", "eval"])
    parser.add_argument("--stage", choices=["sanity", "mix2k"], default="sanity")
    parser.add_argument("--gpus", default="0,1")
    parser.add_argument("--lam", type=float)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--items", choices=["main", "heldout", "mix_dev"], default="main")
    args = parser.parse_args()
    if args.command == "eval" and args.adapter is None:
        parser.error("eval requires --adapter")
    cfg = load_config(ROOT / "configs/halt_sft.yaml")
    if args.lam is not None:
        cfg["halt_sft"]["lam"] = args.lam
    select_gpu_group({**cfg, "gpu_groups": [[int(value) for value in args.gpus.split(",")]]}, group=0)

    import torch
    from adaloop import api
    from adaloop.core.train.depth_sft import training_steps
    from adaloop.orchestration.halt_sft import (gate_leakage_check, halt_eval_rows, halt_grad_check,
                                                kv_depth_check, make_halt_gate, train_halt_sft)
    from scripts.depth_sft import eval_items

    root = ROOT / "execution_results" / "halt_sft"
    vlm = api.load_model(cfg)
    gate = make_halt_gate(vlm, cfg)
    if args.command == "eval":
        api.load_lora(vlm, args.adapter)
        gate.load_state_dict(torch.load(args.adapter / "gate.pt", map_location="cpu", weights_only=True))
        validation = json.loads((args.adapter / "validation.json").read_text())
        items = eval_items(api, cfg, args.items)
        tag = "_".join(args.adapter.parts[-3:])
        path = root / "eval" / f"{tag}_{args.items}.jsonl"
        rows = halt_eval_rows(vlm, gate, items, cfg, tag, path)
        for row in rows:
            row["validation_tau"] = validation["tau"]
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        print(f"{len(rows)} simulated early-exit rows | {path}")
        return
    items = api.load_mix(cfg, ROOT, "sft_train")
    settings = cfg["halt_sft"][args.stage]
    if args.stage == "sanity" or args.command == "check":
        counts, selected = {}, []
        for item in items:
            source = item.meta.get("source", item.benchmark)
            if counts.get(source, 0) < cfg["halt_sft"]["sanity"]["n_per_source"]:
                selected.append(item)
                counts[source] = counts.get(source, 0) + 1
        items = selected
    val_items = api.load_mix(cfg, ROOT, "sft_val")
    if args.stage == "sanity":
        val_items = items + val_items
    else:
        val_items = api.spread_items(val_items, settings["val_max_items"])
    peft_model = api.attach_lora(vlm, cfg)
    if args.command == "check":
        folder = root / "checks"
        folder.mkdir(parents=True, exist_ok=True)
        leakage = gate_leakage_check(vlm, items[:2], cfg)
        (folder / "gate_leakage.json").write_text(json.dumps(leakage, indent=2))
        gradients = halt_grad_check(vlm, gate, items[0], cfg)
        (folder / "grad_flow.json").write_text(json.dumps(gradients, indent=2))
        rows = halt_eval_rows(vlm, gate, items[:2], cfg, "halt_check", folder / "depth.jsonl")
        kv = kv_depth_check(vlm, gate, items[:2], cfg, 0.5, rows)
        (folder / "kv_depth.json").write_text(json.dumps(kv, indent=2))
        print("PASS leakage, gradient flow, and KV depth")
        return
    folder = root / f"{args.stage}_lam{cfg['halt_sft']['lam']}"
    steps = training_steps(settings, len(items))
    train_halt_sft(vlm, peft_model, gate, items, val_items, cfg, settings, folder, steps)
    validation = json.loads((folder / "ckpt" / f"step_{steps:04d}" / "validation.json").read_text())
    path = folder / "val_rows" / f"step_{steps:04d}.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    kv = kv_depth_check(vlm, gate, val_items[:16], cfg, validation["tau"], rows)
    checks = folder / "checks"
    checks.mkdir(parents=True, exist_ok=True)
    (checks / "kv_depth.json").write_text(json.dumps(kv, indent=2))
    print(f"{steps} steps | {folder}")


if __name__ == "__main__":
    main()
