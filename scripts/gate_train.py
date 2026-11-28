"""t1: training data for the stop / loop gate (configs/gate_train.yaml). Run from the repo root on the GPU host.

  python scripts/gate_train.py [--sets screenspot,pope]

Writes only <out_dir>/gate_train_t1/<set> (grid.parquet + features, k = 1, R = 1..5); resumable.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils.gpus import select_gpu_group  # noqa: E402
from utils.io import load_config  # noqa: E402


def main() -> None:
    """Parse the arguments, pick the GPU, run the sources; exit 1 if one failed."""
    parser = argparse.ArgumentParser(description="gate training data (t1)")
    parser.add_argument("--sets", help="only these sources, comma-separated")
    args = parser.parse_args()
    cfg = load_config(ROOT / "configs" / "mvp.yaml")
    select_gpu_group(cfg)

    from adaloop import api  # only now: this import initializes CUDA

    cfg = api.grid_config(cfg)
    settings = load_config(ROOT / "configs" / "gate_train.yaml")
    sets = args.sets.split(",") if args.sets else api.gate_train_sets(settings)
    unknown = [name for name in sets if name not in api.gate_train_sets(settings)]
    if unknown:
        raise SystemExit(f"unknown sources {unknown}; known: {api.gate_train_sets(settings)}")
    out_dir = ROOT / cfg["out_dir"] / settings["out"]
    print(f"config {api.config_hash(cfg)} | {sets} | {out_dir}")
    failed = api.run_gate_train(api.load_model(cfg), cfg, settings, ROOT, out_dir, sets)
    sys.exit(f"failed or skipped sources: {failed}" if failed else 0)


if __name__ == "__main__":
    main()
