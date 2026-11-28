"""S3b batch run for notebooks/01_basic_load/04_positions_and_loops: pass state of a long run against R = p runs.

Run on the GPU host from the repo root: python notebooks/01_basic_load/execution/04_pass_state.py
Runs one item and checks it first, then all items. Writes <out_dir>/nb05/pass_state_n<n>_<hash>_<git>.jsonl.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from utils.gpus import select_gpu_group  # noqa: E402  before adaloop.api: importing it initializes CUDA

CONFIG = "configs/mvp.yaml"
R_MAX = 5


def main() -> None:
    """Sample check, then the full pass-state run."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--one-item", action="store_true", help="stop after one item (still saved)")
    args = parser.parse_args()
    select_gpu_group(CONFIG)  # the check runs on one model copy
    import pandas as pd

    from adaloop import api

    _, cfg = api.setup_notebook(CONFIG)
    nb_cfg = {**cfg, "answer_prefill": cfg["no_think_prefill"]}  # no thinking, as in the notebook
    items = api.load_gqa(cfg, "dev", limit=cfg["sample_items"], root=ROOT)
    print("[STAGE] load model")
    vlm = api.load_model(cfg)

    ### Step-1:- Sample: one item
    print("[STAGE] pass state sample")
    sample = pd.DataFrame(api.check_pass_state(vlm, items[:1], nb_cfg))
    assert list(sample.p) == list(range(1, R_MAX + 1))
    assert sample.cosine.notna().all()
    print("✓ sample has one row per p")

    ### Step-2:- All items
    print("[STAGE] pass state")
    batch = items[:1] if args.one_item else items
    rows = pd.DataFrame(api.check_pass_state(vlm, batch, nb_cfg))
    assert len(rows) == R_MAX * len(batch)
    out_dir = ROOT / cfg["out_dir"] / "nb05"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"pass_state_n{len(batch)}_{api.config_hash(nb_cfg)}_{api.git_hash()}.jsonl"
    rows.to_json(out, orient="records", lines=True)
    print(f"✓ {len(rows)} rows saved to {out}")


if __name__ == "__main__":
    main()
