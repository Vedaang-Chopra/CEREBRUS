"""Validation track, small runs (configs/validation1.yaml). Run from the repo root.

  python scripts/validation1.py noise [--sets screenspot,gqa]   # H1, GPU
  python scripts/validation1.py noise-report                    # CPU: loop gain against flips between the two runs
  python scripts/validation1.py keypatch-items                  # CPU: write the item list from the saved rows
  python scripts/validation1.py keypatch [--limit N]            # H4, GPU (--limit: first N per set, sample folder)
  python scripts/validation1.py keypatch-report                 # CPU

Each GPU command resumes and writes only under <out_dir>/validation1/. Grounding (H3) is scripts/loop_capture.py.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.gpus import select_gpu_group  # noqa: E402
from utils.io import load_config  # noqa: E402

GPU_COMMANDS = ("noise", "keypatch")


def main() -> None:
    """Parse the arguments, pick the GPU for GPU commands, run one command; exit 1 if something failed."""
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=[*GPU_COMMANDS, "noise-report", "keypatch-items", "keypatch-report"])
    parser.add_argument("--sets", help="noise: only these sets")
    parser.add_argument("--limit", type=int, help="keypatch: at most N items per set")
    args = parser.parse_args()
    cfg = load_config(ROOT / "configs" / "mvp.yaml")
    if args.command in GPU_COMMANDS:
        select_gpu_group(cfg)

    from adaloop import api  # only now: this import initializes CUDA

    # extra_datasets.yaml: mvp.yaml plus the extra sets, same config hash
    extra = load_config(ROOT / "configs" / "extra_datasets.yaml")
    cfg = api.grid_config({**cfg, "extra_benchmarks": extra["extra_benchmarks"], "batch_grouping": None})
    cfg["gpu_memory_fraction"] = None  # one process per GPU (also an H100); placement only, not hashed
    settings = load_config(ROOT / "configs" / "validation1.yaml")
    base = ROOT / cfg["out_dir"] / settings["out"]
    noise_dir, keypatch_dir = base / "h1_noise", base / "h4_keypatch"
    items_file = ROOT / settings["keypatch"]["items_file"]
    print(f"config {api.config_hash(cfg)} | {base}")

    if args.command == "noise":
        sets = args.sets.split(",") if args.sets else None
        failed = api.run_noise_check(api.load_model(cfg), cfg, settings, ROOT, noise_dir, sets)
        print(api.noise_report(cfg, settings, ROOT, noise_dir).round(1).to_string(index=False))
        sys.exit(f"failed or skipped sets: {failed}" if failed else 0)
    elif args.command == "noise-report":
        table = api.noise_report(cfg, settings, ROOT, noise_dir)
        print(table.round(1).to_string(index=False))
        print("muirbench runs at batch 1: its repeat tests run-to-run determinism only, not batch-composition noise")
        if len(table):
            table.to_csv(noise_dir / "noise_report.csv", index=False)
    elif args.command == "keypatch-items":
        listed = api.keypatch_item_list(cfg, settings, ROOT)
        items_file.write_text(json.dumps(listed, indent=1) + "\n")
        print({name: len(ids) for name, ids in listed.items()}, "->", items_file)
    elif args.command == "keypatch":
        listed = json.loads(items_file.read_text())
        if args.limit is not None:
            listed = {name: ids[: args.limit] for name, ids in listed.items()}
            keypatch_dir = base / "h4_keypatch_sample"
        items = api.keypatch_items(cfg, settings, ROOT, listed)
        failed = api.run_keypatch(api.load_model(cfg), items, cfg, settings, keypatch_dir)
        print(api.keypatch_report(keypatch_dir, cfg).round(1).to_string(index=False))
        missing = sum(map(len, listed.values())) - len(items)
        sys.exit(f"failed items: {failed} | not loaded: {missing}" if failed or missing else 0)
    else:
        table = api.keypatch_report(keypatch_dir, cfg)
        print(table.round(1).to_string(index=False))
        table.to_csv(keypatch_dir / "keypatch_report.csv", index=False)


if __name__ == "__main__":
    main()
