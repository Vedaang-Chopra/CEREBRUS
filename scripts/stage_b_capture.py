"""Stage B capture: labels, features, internals and gold NLL of R = 1..5 (configs/stage_b.yaml).

  python scripts/stage_b_capture.py --limit 2                      # sample: 2 ctrl_train + 2 dev items per task
  python scripts/stage_b_capture.py --tasks screenspot,pope        # one process per gpu_group (2 A40s each)
  python scripts/stage_b_capture.py --tasks mmstar,clevr           # a second shell: claims the other group

Writes only <out>/<task> (execution_results/stage_b, or stage_b_sample with --limit); resumable. The process locks its
gpu_group (GPUs 0-3 on Inara) and each task folder. Item choice may also write the shared image-hash cache under
out_dir (mvp.yaml). Details: docs/03_training_adaptor/stage_b.md.

Read before using the data:
- Everything is batch 1. Batch size changes outputs: the batch-8 rows (grid, t1) differ from batch 1 on about 6% of
  ScreenSpot grades. Do not mix labels of the two regimes; labels and features here come from this run only.
- Pass p is a separate run at R = p, not pass p of the R = 5 run. The last-core-layer state of pass p was measured
  bit-identical between the two (docs/decisions.md, S3b); attention, other layers and answers were not.
- The gold NLL is a second forward at R = p (no KV cache, prompt + gold tokens), so it can differ from the
  generation's own logits in the last bits. `gold_first_logp` comes from the generation's logits.
- `features` (top_logp, entropy, kl_prev, top1_prob) are what pass_features saves in the grid and t1: from lm_head
  output BEFORE the model's logit softcap. `gold_first_logp` and `gold_logp` apply the softcap, so they are on a
  different scale from `features["top_logp"]`.
- ScreenSpot has no gold string (the gold is a box): gold_first_logp and gold_nll are None.
- Numeric answers start with a bare space token (" 2" is two tokens), so their first-token features and
  gold_first_logp say little; use gold_logp.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.gpus import claim_gpu_group  # noqa: E402
from utils.io import load_config  # noqa: E402


def main() -> None:
    """Claim a gpu_group, choose the items, load the model, capture; exit 1 if anything failed."""
    parser = argparse.ArgumentParser(description="Stage B capture")
    parser.add_argument("--tasks", help="only these tasks, comma-separated")
    parser.add_argument("--limit", type=int, help="sample: the first N items of each split, into <out>_sample")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit takes a positive number")
    cfg = load_config(ROOT / "configs" / "mvp.yaml")
    settings = load_config(ROOT / "configs" / "stage_b.yaml")
    tasks = args.tasks.split(",") if args.tasks else settings["tasks"]
    unknown = [task for task in tasks if task not in settings["tasks"]]
    if unknown:
        parser.error(f"unknown tasks {unknown}; known: {settings['tasks']}")
    # select_gpu_group plus a lock: two runs started together cannot both see a pair as free
    claim_gpu_group(cfg, ROOT / settings["gpu_lock_dir"])
    print(f"gpu_memory_fraction {cfg.get('gpu_memory_fraction')} | min_free_gib {cfg['min_free_gib']}")

    from adaloop import api  # only now: this import initializes CUDA

    cfg = api.grid_config(cfg)
    print(f"config {api.config_hash(cfg)} | git {api.git_hash()} | server {api.server_name()} | {tasks}")
    items, failed = {}, []
    for task in tasks:  # items first: a data error shows before the model loads
        try:  # one task must not stop the others
            items[task] = api.stage_b_items(cfg, settings, ROOT, task, args.limit)
        except Exception as error:
            failed.append(task)
            print(f"{task}: no items | {type(error).__name__}: {error}")
    if items:
        vlm = api.load_model(cfg)
        failed += api.run_stage_b(vlm, items, cfg, settings, ROOT, args.limit)
    sys.exit(f"failed or skipped: {failed}" if failed else 0)


if __name__ == "__main__":
    main()
