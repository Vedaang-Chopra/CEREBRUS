"""Run the model and save the per-pass tensors of the loop inspection. No plots.

  python scripts/loop_capture.py --tasks configs/loop_inspect_tasks.json --per-task 3 --n-summary 32
  python scripts/loop_capture.py --grounding [--limit 1]   # items with a gold box (configs/loop_grounding.yaml)

Writes into <out_dir>/loop_inspect (the nb13 folder): per-task items next to the existing ones (an existing item file
is never rewritten; a failing task is skipped) and the summary items summary.pt does not hold yet. Rerun to resume.

--grounding runs only the grounding set, into <out_dir>/loop_grounding (attention at the prompt and answer tokens).
--out writes to another folder under out_dir; --labels keeps only those task records (e.g. never_right always_right).
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.gpus import select_gpu_group  # noqa: E402
from utils.io import load_config  # noqa: E402


def capture_boxes(api, cfg: dict, limit: int | None, out: str | None = None) -> None:
    """The grounding set: load its items, then capture each at R = 1..5."""
    settings = load_config(ROOT / "configs" / "loop_grounding.yaml")
    out_dir = ROOT / cfg["out_dir"] / (out or settings["out"] + ("" if limit is None else "_sample"))
    cases = api.load_grounding_cases(settings, cfg, ROOT, limit)
    print(f"{len(cases)} items, {5 * len(cases)} answers | {out_dir}")
    vlm = api.load_model(cfg)
    failed = api.run_loop_grounding(vlm, cases, settings, out_dir)
    print(f"saved {out_dir} | {len(cases) - len(failed)} of {len(cases)} items | failed: {failed or 'none'}")


def main() -> None:
    """Parse the arguments, pick the GPU, capture the task items, then the summary items."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", default="configs/loop_inspect_tasks.json", help="task item list")
    parser.add_argument("--per-task", type=int, default=3, help="first N items of each task in the list")
    parser.add_argument("--n-summary", type=int, default=32, help="first N summary items of the committed list")
    parser.add_argument("--grounding", action="store_true", help="capture the items with a gold box instead")
    parser.add_argument("--limit", type=int, help="--grounding: at most N items per task (sample run)")
    parser.add_argument("--labels", nargs="+", help="--tasks: only the records with these labels")
    parser.add_argument("--out", help="folder under out_dir instead of the default one")
    parser.add_argument("--whole-gpu", action="store_true", help="one process on this GPU: drop gpu_memory_fraction")
    args = parser.parse_args()
    if args.limit is not None and (args.limit < 1 or not args.grounding):
        parser.error("--limit takes a positive number and goes with --grounding")
    cfg = load_config(ROOT / "configs" / "mvp.yaml")
    select_gpu_group(cfg)

    from adaloop import api  # only now: this import initializes CUDA

    cfg = api.grid_config(cfg)  # the grid's answer cap, so also its config hash
    if args.whole_gpu:
        cfg["gpu_memory_fraction"] = None  # placement only, not hashed
    if args.grounding:
        capture_boxes(api, cfg, args.limit, args.out)
        return
    settings = load_config(ROOT / "configs" / "loop_inspect.yaml")
    records, count = [], {}
    for record in json.loads((ROOT / args.tasks).read_text())["tasks"]:
        count[record["task"]] = count.get(record["task"], 0) + 1
        if count[record["task"]] <= args.per_task and (args.labels is None or record["label"] in args.labels):
            records.append(record)
    if any(n < args.per_task for n in count.values()):
        print(f"note: {args.tasks} holds fewer than {args.per_task} items for some tasks")
    summary = api.loop_items(settings, cfg, ROOT)["summary"][: args.n_summary]
    out_dir = ROOT / cfg["out_dir"] / (args.out or settings["out"])
    print(f"config {api.config_hash(cfg)} | {len(records)} task items + {len(summary)} summary items | {out_dir}")

    vlm = api.load_model(cfg)
    failed = api.run_loop_tasks(vlm, records, cfg, settings, ROOT, out_dir)
    api.run_loop_summary(vlm, summary, cfg, settings, ROOT, out_dir)
    print(f"saved {out_dir} | {len(records) - len(failed)} of {len(records)} task items | failed: {failed or 'none'}")


if __name__ == "__main__":
    main()
