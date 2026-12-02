"""Stop / loop gate on the saved grids (configs/stop_gate.yaml). CPU only; no weights, no downloads, no test rows.

  HF_HUB_OFFLINE=1 python scripts/stop_gate.py               # steps 1, 2, 3
  HF_HUB_OFFLINE=1 python scripts/stop_gate.py --steps 1     # the gate at k = 1 only

Tables go to <out_dir of mvp.yaml>/stop_gate/.
"""
import argparse
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # never takes a GPU, also next to a running job
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from adaloop import api  # noqa: E402


def main() -> None:
    """Parse arguments and run the requested steps."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--steps", type=int, nargs="+", choices=[1, 2, 3, 4], default=[1, 2, 3])
    args = parser.parse_args()
    cfg = api.load_config(ROOT / "configs" / "mvp.yaml")
    ctrl = api.load_config(ROOT / "configs" / "controller.yaml")
    gate = api.load_config(ROOT / "configs" / "stop_gate.yaml")
    api.run_stop_gate(cfg, ctrl, gate, ROOT, args.steps)


if __name__ == "__main__":
    main()
