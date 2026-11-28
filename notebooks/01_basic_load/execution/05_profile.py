"""S5b part 4 profiling for notebooks/01_basic_load/05_full_baseline: stage times, token scan, torch.profiler trace.

Run on the GPU host from the repo root: python notebooks/01_basic_load/execution/05_profile.py
Profiles one item and checks it first, then all items (about 1.5-2 h on one model copy; the item part is resumable).
Writes under <out_dir of full_baseline.yaml>/profile/.
"""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from utils.gpus import select_for_notebook  # noqa: E402  before adaloop.api: importing it initializes CUDA

CONFIG = "configs/full_baseline.yaml"


def main() -> None:
    """One item with checks, all items and cells, token scan, trace."""
    _, n_copies = select_for_notebook(CONFIG)
    import pandas as pd

    from adaloop import api

    _, cfg = api.setup_notebook(CONFIG)
    profile = cfg["profile"]
    out_dir = ROOT / cfg["out_dir"] / "profile"
    out_dir.mkdir(parents=True, exist_ok=True)
    print("[STAGE] load model and dev items")
    vlm = api.load_models(cfg, n_copies)[0]
    items = {"gqa": api.load_gqa(cfg, "dev", limit=profile["n_items"], root=ROOT),
             "textvqa": api.load_textvqa(cfg, "dev", limit=profile["n_items"], root=ROOT)}

    ### Step-1:- One item first
    print("[STAGE] profile one item")
    one = items["gqa"][0]
    n_hooks = api.count_hooks(vlm)
    api.profile_item(vlm, one, cfg, "none", 1.0, profile["R"])  # warmup
    one_rows = [api.profile_item(vlm, one, cfg, method, k, profile["R"])
                for method, k in [("none", 1.0), (profile["trace"]["method"], 0.25)]]
    for row in one_rows:
        passes = [key for key in row if key.startswith("core")]
        assert row["same_output"], f"{row['method']}: the hooked run answered differently"
        assert len(passes) == profile["R"] and all(row[key] > 0 for key in passes), passes
        assert row["stage_sum_ms"] <= row["wall_profiled_ms"], (row["stage_sum_ms"], row["wall_profiled_ms"])
    assert api.count_hooks(vlm) == n_hooks, "profiling left hooks on the model"
    (out_dir / "profile_one_item.json").write_text(json.dumps(one_rows, indent=1))
    print(f"✓ profile of one item: {profile['R']} core passes, stages within the wall time, same output, hooks removed")

    ### Step-2:- All items and cells
    print(f"[STAGE] profile {profile['n_items']} items per benchmark x {len(api.profile_cells(cfg))} cells")
    rows = api.profile_items(vlm, items, cfg, out_dir)
    api.set_loops(vlm, api.REF_R)
    changed = [(r["item_id"], r["method"], r["k"]) for r in rows if not r["same_output"]]
    assert not changed, f"hooked and plain runs answered differently: {changed[:5]}"
    print(f"✓ profile: {len(rows)} rows, hooks never changed an answer")

    ### Step-3:- Token-count scan
    scan = profile["scan"]
    scan_items = [item for pair in zip(items["gqa"][:scan["n_items"]], items["textvqa"][:scan["n_items"]]) for item in pair]
    print(f"[STAGE] token scan on {len(scan_items)} items")
    scan_rows = api.run_token_scan(vlm, scan_items, cfg, out_dir)
    api.set_loops(vlm, api.REF_R)
    assert all(r["n_new"] == scan["n_decode"] for r in scan_rows), "some answers stopped early"
    print("✓ token scan: the same number of tokens decoded in each setting")

    ### Step-4:- torch.profiler trace of one item
    trace = profile["trace"]
    print(f"[STAGE] torch.profiler trace, {trace['method']} at k = {trace['ks']}")
    summary, kernels = api.trace_item(vlm, one, cfg, trace["method"], trace["ks"], profile["R"], out_dir)
    api.set_loops(vlm, api.REF_R)
    assert len(summary) == len(trace["ks"]) and all(os.path.isfile(s["trace"]) for s in summary)
    assert all(kernel["kind"] == "gpu_kernel" for kernel in kernels), "no GPU kernel in the trace"
    pd.DataFrame(summary).to_csv(out_dir / "trace_summary.csv", index=False)
    pd.DataFrame(kernels).to_csv(out_dir / "trace_kernels.csv", index=False)
    print(f"✓ trace files and kernel tables written to {out_dir}")


if __name__ == "__main__":
    main()
