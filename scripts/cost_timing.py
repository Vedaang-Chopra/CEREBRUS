"""S6 measurements for the archived baseline workflow: typical item, grid cost, prefill timing, throughput.

Run on the GPU host from the repo root:
  python scripts/cost_timing.py [--grid-time 4] [--out DIR]
Writes under <out_dir of full_baseline.yaml>/: typical_item.json, cells_cost.csv, prefill_ratio.csv,
throughput_*.csv and, with --grid-time, grid_timing/.
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils.gpus import select_for_notebook  # noqa: E402  before adaloop.api: importing it initializes CUDA

CONFIG = "configs/full_baseline.yaml"
N_COST = 16  # dev items for timing, half GQA, half TextVQA (same value as in the notebook)
R_RATIO = (1, 5)  # prefill time ratio is R_RATIO[1] / R_RATIO[0]
N_REPEATS = 3  # timed prefill calls per item and R, after one warmup
R_THROUGHPUT = 3  # loop passes for the throughput comparison (same value as in the notebook)


def main() -> None:
    """Typical item and cost cells, prefill ratio, throughput, optionally grid timing."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--grid-time", type=int, default=0, help="items timed over all grid cells (4, then 50); 0: skip")
    parser.add_argument("--out", help="folder under the configured out_dir; default: the configured out_dir")
    args = parser.parse_args()
    _, n_copies = select_for_notebook(CONFIG)
    import pandas as pd
    import torch

    from adaloop import api

    _, cfg = api.setup_notebook(CONFIG)
    out_dir = ROOT / cfg["out_dir"] / args.out if args.out else ROOT / cfg["out_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    print("[STAGE] load model")
    vlm = api.load_models(cfg, n_copies)[0]
    gpus = sorted(set(vlm.model.hf_device_map.values()))
    gpu_note = f"{len(gpus)}x {' / '.join(sorted({torch.cuda.get_device_name(i) for i in gpus}))}, {cfg['device_map']} placement"
    print("GPUs in use (torch ids):", gpus, "|", gpu_note)

    ### Step-1:- Dev items and inputs (GQA and TextVQA alternate)
    gqa_items = api.load_gqa(cfg, "dev", limit=N_COST // 2, root=ROOT)
    textvqa_items = api.load_textvqa(cfg, "dev", limit=N_COST // 2, root=ROOT)
    items = [item for pair in zip(gqa_items, textvqa_items) for item in pair]
    inputs_list = [api.item_inputs(vlm, item, cfg) for item in items]
    prompt_lens = [inputs["input_ids"].shape[1] for inputs in inputs_list]
    assert len(inputs_list) == N_COST, len(inputs_list)

    ### Step-2:- The typical item (median prompt length) and its output length
    params = api.cost_params(vlm.model)
    typical = sorted(range(N_COST), key=lambda i: prompt_lens[i])[N_COST // 2]
    api.set_loops(vlm, api.REF_R)
    gen = api.generate_answers(vlm, [inputs_list[typical]], cfg)[0]
    item_record = {"item_id": items[typical].item_id, "n_tokens": prompt_lens[typical], "n_out": len(gen.token_ids),
                   "forced": gen.forced, "n_reprefill": gen.n_reprefill_tokens,
                   "grid_thw": inputs_list[typical]["image_grid_thw"].tolist(), "prompt_lens": prompt_lens,
                   "gpu_note": gpu_note, "git_hash": api.git_hash()}
    (out_dir / "typical_item.json").write_text(json.dumps(item_record, indent=1))

    ### Step-3:- Cost of every grid cell for that item
    grid_cfg = api.load_config(ROOT / "configs/mvp.yaml")
    if grid_cfg["compressor"] == "none":
        grid_cfg["compressor"] = "text_mean"  # fallback only: mvp.yaml is frozen to divprune (S5)
    cells_cost = pd.DataFrame(api.cost_grid(vlm, items[typical], grid_cfg, item_record["n_out"]))
    cells_cost.to_csv(out_dir / "cells_cost.csv", index=False)

    ### Step-4:- Measured against analytic prefill time ratio
    low_R, high_R = R_RATIO
    print(f"[STAGE] prefill timing at R={low_R} and R={high_R} on {N_COST} items | measured on {gpu_note}")
    ratio_rows = []
    for i, (item, inputs, n) in enumerate(zip(items, inputs_list, prompt_lens)):
        low_s = api.time_prefill(vlm, inputs, low_R, N_REPEATS)
        high_s = api.time_prefill(vlm, inputs, high_R, N_REPEATS)
        analytic = api.flops_prefill(params, n, high_R) / api.flops_prefill(params, n, low_R)
        ratio_rows.append({"item_id": item.item_id, "n_tokens": n, "low_s": low_s, "high_s": high_s,
                           "measured": high_s / low_s, "analytic": analytic})
        print(f"[{i + 1}/{N_COST}] T={n} | R={low_R}: {low_s:.3f}s | R={high_R}: {high_s:.3f}s | ratio {high_s / low_s:.2f}")
    api.set_loops(vlm, api.REF_R)
    pd.DataFrame(ratio_rows).to_csv(out_dir / "prefill_ratio.csv", index=False)

    ### Step-5:- Throughput, batch 1 against batched
    print(f"[STAGE] throughput at R={R_THROUGHPUT} | measured on {gpu_note}")
    throughput = pd.DataFrame([api.time_throughput(vlm, inputs_list, R_THROUGHPUT, batch_size, cfg)
                               for batch_size in (1, cfg["batch_size"])])
    throughput["gpus"] = gpu_note
    throughput["config_hash"] = api.config_hash(cfg)
    throughput["git_hash"] = api.git_hash()
    api.set_loops(vlm, api.REF_R)
    path = out_dir / f"throughput_R{R_THROUGHPUT}_n{N_COST}_{api.config_hash(cfg)}.csv"
    throughput.to_csv(path, index=False)
    assert path.is_file() and (throughput["s_per_item"] > 0).all()
    print(f"✓ throughput saved to {path}")

    ### Step-6:- Time per item over all grid cells (sample first: --grid-time 4)
    if args.grid_time:
        n = args.grid_time
        print(f"[STAGE] grid timing, {n} items | measured on {gpu_note}")
        time_items = api.load_gqa(cfg, "dev", limit=n // 2, root=ROOT) + \
            api.load_textvqa(cfg, "dev", limit=n // 2, root=ROOT)
        timed_rows, s_per_item = api.time_grid(vlm, time_items, grid_cfg)
        assert len(timed_rows) == n * len(grid_cfg["k_grid"]) * len(grid_cfg["R_grid"])
        latency_set = api.load_gqa(cfg, "dev", limit=grid_cfg["latency_items"], root=ROOT) + \
            api.load_textvqa(cfg, "dev", limit=grid_cfg["latency_items"], root=ROOT)
        print(f"[STAGE] timing columns: {grid_cfg['latency_items']} items per benchmark, batch 1, one copy")
        latency_rows, _ = api.time_grid(vlm, latency_set, grid_cfg, batch_size=1)
        api.set_loops(vlm, api.REF_R)
        timing = pd.DataFrame(api.latency_table(latency_rows, ("selector", "k", "R")))
        assert len(timing) == len(grid_cfg["k_grid"]) * len(grid_cfg["R_grid"]) and (timing.latency_n == len(latency_set)).all()
        folder = out_dir / "grid_timing"
        folder.mkdir(parents=True, exist_ok=True)
        timing.to_csv(folder / "grid_timing.csv", index=False)
        n_grid_items = sum(grid_cfg["splits"]["sizes"][s] for s in ["ctrl_train", "dev"]) * len(grid_cfg["benchmarks"])
        hours = api.estimate_grid_hours(s_per_item, n_grid_items, grid_cfg["n_rerun"], n_copies)
        budget = {"s_per_item": s_per_item, "n_timed": n, "compressor": grid_cfg["compressor"], "n_grid_items": n_grid_items,
                  "n_rerun": grid_cfg["n_rerun"], "n_copies": n_copies, "hours": hours, "gpu_note": gpu_note}
        (folder / "grid_timing.json").write_text(json.dumps(budget, indent=1))
        print(f"✓ grid timing: {s_per_item:.1f} s per item for all cells -> {folder}")
    print(f"median prefill ratio {statistics.median(r['measured'] for r in ratio_rows):.2f} | saved {out_dir}")


if __name__ == "__main__":
    main()
