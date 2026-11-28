"""Run the model and save the per-pass tensors of the loop inspection. No plots.

  python scripts/loop_capture.py --tasks configs/loop_inspect_tasks.json --per-task 1 --n-summary 32

Writes into <out_dir>/loop_inspect (the nb13 folder): per-task items next to the existing ones (an existing item file
is never rewritten; a failing task is skipped) and the summary items summary.pt does not hold yet. Rerun to resume.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.gpus import select_gpu_group  # noqa: E402
from utils.io import load_config  # noqa: E402


def main() -> None:
    """Parse the arguments, pick the GPU, capture the task items, then the summary items."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", default="configs/loop_inspect_tasks.json", help="task item list")
    parser.add_argument("--per-task", type=int, default=1, help="first N items of each task in the list")
    parser.add_argument("--n-summary", type=int, default=32, help="first N summary items of the committed list")
    args = parser.parse_args()
    cfg = load_config(ROOT / "configs" / "mvp.yaml")
    select_gpu_group(cfg)

    from adaloop import api  # only now: this import initializes CUDA

    cfg = api.grid_config(cfg)  # the grid's answer cap, so also its config hash
    settings = load_config(ROOT / "configs" / "loop_inspect.yaml")
    records, count = [], {}
    for record in json.loads((ROOT / args.tasks).read_text())["tasks"]:
        count[record["task"]] = count.get(record["task"], 0) + 1
        if count[record["task"]] <= args.per_task:
            records.append(record)
    if any(n < args.per_task for n in count.values()):
        print(f"note: {args.tasks} holds fewer than {args.per_task} items for some tasks")
    summary = api.loop_items(settings, cfg, ROOT)["summary"][: args.n_summary]
    out_dir = ROOT / cfg["out_dir"] / settings["out"]
    print(f"config {api.config_hash(cfg)} | {len(records)} task items + {len(summary)} summary items | {out_dir}")

    vlm = api.load_model(cfg)
    failed = api.run_loop_tasks(vlm, records, cfg, settings, ROOT, out_dir)
    api.run_loop_summary(vlm, summary, cfg, settings, ROOT, out_dir)
    print(f"saved {out_dir} | {len(records) - len(failed)} of {len(records)} task items | failed: {failed or 'none'}")


if __name__ == "__main__":
    main()
