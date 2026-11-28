"""S1 model run for notebooks/01_basic_load/02_data_and_scoring: splits, item preview, GQA and TextVQA evaluation.

Run on the GPU host from the repo root: python notebooks/01_basic_load/execution/02_data_eval.py
Writes under <out_dir>/nb03/: the result JSONL and .summary.json files, preview/, checks.json. Resumable.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from utils.gpus import select_gpu_group  # noqa: E402  before adaloop.api: importing it initializes CUDA

CONFIG = "configs/mvp.yaml"
N_ITEMS = 20  # dev items per benchmark (same value as in the notebook: it names the result files)
R = 3  # loop passes (same value as in the notebook)


def main() -> None:
    """Splits, preview, sample checks, then the runs."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu-group", type=int, default=None, help="default: first free group of gpu_groups")
    parser.add_argument("--skip-textvqa", action="store_true", help="no TextVQA model run")
    args = parser.parse_args()
    select_gpu_group(CONFIG, args.gpu_group)
    from adaloop import api

    _, cfg = api.setup_notebook(CONFIG)
    out_dir = ROOT / cfg["out_dir"] / "nb03"

    ### Step-1:- Splits: the manifest hash must not change on rebuild
    manifest = api.build_gqa_splits(cfg, ROOT)
    stored = api.load_manifest(ROOT / cfg["benchmarks"]["gqa"]["manifest"])["hash"]
    assert stored == manifest["hash"], f"manifest hash changed on rebuild: {stored} vs {manifest['hash']}"
    api.build_textvqa_splits(cfg, ROOT)

    ### Step-2:- Items, and the preview the notebook shows
    items = api.load_gqa(cfg, "dev", limit=N_ITEMS, root=ROOT)
    tv_items = api.load_textvqa(cfg, "dev", limit=N_ITEMS, root=ROOT)
    api.save_preview(items, out_dir / "preview", "gqa")
    api.save_preview(tv_items, out_dir / "preview", "textvqa")
    print(f"✓ splits stable, preview saved in {out_dir / 'preview'}")

    ### Step-3:- Evaluation runner, then resume must add nothing
    print("[STAGE] load model")
    vlm = api.load_model(cfg)
    name = f"gqa_dev_n{N_ITEMS}_res{cfg['res_px']}_R{R}_{api.config_hash(cfg)}.jsonl"
    print("[STAGE] evaluation")
    summary = api.run_evaluation(vlm, items, cfg, R, out_dir / name, resume=True)
    rows = api.read_results(out_dir / name)
    assert len(rows) == N_ITEMS and len({r["item_id"] for r in rows}) == N_ITEMS, f"{len(rows)} rows for {N_ITEMS} items"
    print("[STAGE] resume")
    again = api.run_evaluation(vlm, items, cfg, R, out_dir / name, resume=True)
    assert len(api.read_results(out_dir / name)) == N_ITEMS, "resume added rows"
    assert again["accuracy"] == summary["accuracy"], "resume changed the accuracy"
    print("✓ resume: no new rows, same accuracy")
    checks = {"manifest_hash_stable": True, "resume_added_no_rows": True, "resume_same_accuracy": True,
              "git_hash": api.git_hash()}

    ### Step-4:- TextVQA through the same runner
    if not args.skip_textvqa:
        tv_name = f"textvqa_dev_n{N_ITEMS}_res{cfg['res_px']}_R{R}_{api.config_hash(cfg)}.jsonl"
        print(f"[STAGE] TextVQA evaluation, {len(tv_items)} dev items, R={R}")
        api.run_evaluation(vlm, tv_items, cfg, R, out_dir / tv_name, resume=True)
    (out_dir / "checks.json").write_text(json.dumps(checks, indent=1))
    print(f"saved {out_dir}")


if __name__ == "__main__":
    main()
