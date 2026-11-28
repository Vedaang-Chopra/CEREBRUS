"""Sample run and batch check before the full baseline (notebooks/01_basic_load/05_full_baseline).

Run on the GPU host from the repo root:
  python notebooks/01_basic_load/execution/05_baseline_sample.py [--estimate]
Run it before `python scripts/mvp.py full --shard i/n`: that command does not repeat these checks.
Writes under <out_dir of full_baseline.yaml>/sample/: result files, sample_check.csv, estimate.csv. Resumable.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from utils.gpus import select_for_notebook  # noqa: E402  before adaloop.api: importing it initializes CUDA

CONFIG = "configs/full_baseline.yaml"
N_CHECK = 8  # sample items also run at batch 1: half GQA, half TextVQA
R_CHECK = 3  # loop passes for the batch check
N_ESTIMATE = 16  # dev items timed per R


def main() -> None:
    """Sample at every R, batch 1 against batched, optionally the time estimate."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--estimate", action="store_true", help="time a few dev items and estimate the full run")
    args = parser.parse_args()
    _, n_copies = select_for_notebook(CONFIG)
    import pandas as pd

    from adaloop import api

    _, cfg = api.setup_notebook(CONFIG)
    sample_dir = ROOT / cfg["out_dir"] / "sample"
    n, batch = cfg["sample_items"], cfg["batch_size"]
    print("[STAGE] load model")
    vlms = api.load_models(cfg, n_copies)

    ### Step-1:- Sample run at every R
    sample = {"gqa": api.load_gqa(cfg, "dev", limit=n, root=ROOT),
              "textvqa": api.load_textvqa(cfg, "dev", limit=n, root=ROOT)}
    assert all(len(items) == n for items in sample.values()), {b: len(i) for b, i in sample.items()}
    print(f"[STAGE] sample run, R {cfg['R_grid']}, batch {batch}")
    run_cfg = api.full_run_config(cfg, batch)
    sample_rows = {}
    for bench, items in sample.items():
        for R in cfg["R_grid"]:
            out = sample_dir / f"sample_{bench}_dev_n{n}_R{R}_b{batch}_{api.config_hash(run_cfg)}.jsonl"
            api.run_evaluation(None, items, run_cfg, R, out, resume=True, batch_size=batch, vlms=vlms)
            sample_rows[bench, R] = {row["item_id"]: row for row in api.read_results(out)}
    assert all(len(rows) == n for rows in sample_rows.values())
    print(f"✓ sample run: {n} items per benchmark at every R")

    ### Step-2:- Batch 1 against batched
    print(f"[STAGE] batch 1 on {N_CHECK} sample items, R={R_CHECK}")
    check_items = [item for items in sample.values() for item in items[: N_CHECK // 2]]
    single_cfg = api.full_run_config(cfg, 1)
    out = sample_dir / f"sample_check_dev_n{N_CHECK}_R{R_CHECK}_b1_{api.config_hash(single_cfg)}.jsonl"
    api.run_evaluation(None, check_items, single_cfg, R_CHECK, out, resume=True, batch_size=1, vlms=vlms)
    single_rows = {row["item_id"]: row for row in api.read_results(out)}
    check_table = pd.DataFrame([
        {"benchmark": item.benchmark, "item_id": item.item_id, "first_answer": item.answers[0],
         "pred_b1": single_rows[item.item_id]["pred"],
         f"pred_b{batch}": sample_rows[item.benchmark, R_CHECK][item.item_id]["pred"]}
        for item in check_items
    ])
    check_table["equal"] = [a == b for a, b in zip(check_table["pred_b1"], check_table[f"pred_b{batch}"])]
    check_table.to_csv(sample_dir / "sample_check.csv", index=False)
    mismatch = check_table[~check_table["equal"]]
    print(check_table.to_string(index=False))
    assert mismatch.empty, f"batch {batch} changed {len(mismatch)} prediction(s); see the table above before the full run"
    print(f"✓ batch check: batch 1 and batch {batch} give the same predictions on {N_CHECK} items")

    ### Step-3:- Estimate of the full run
    if args.estimate:
        shard = (0, len(cfg["full_gpu_groups"]))
        print(f"[STAGE] estimate, shard {shard[0]}/{shard[1]}")
        estimate = api.estimate_full_run(vlms[0], cfg, ROOT, shard=shard, n_items=N_ESTIMATE)
        pd.DataFrame(estimate["per_R"]).to_csv(sample_dir / "estimate.csv", index=False)
    print(f"full run, one terminal per shard: python scripts/mvp.py full --shard i/{len(cfg['full_gpu_groups'])}")


if __name__ == "__main__":
    main()
