"""Build the configured depth-SFT mixture, or a separate five-item smoke mixture."""
import argparse
import sys
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from adaloop.data.sft_mix import build_mix
from utils.io import load_config


def smoke_config(cfg: dict) -> dict:
    """Use five items per nonempty source split in a separate output directory."""
    cfg = deepcopy(cfg)
    settings = cfg["sft_mix"]
    settings["out_dir"] = settings["smoke_out_dir"]
    for spec in settings["sources"].values():
        for split in ("train", "val", "dev"):
            if spec[split]:
                spec[split] = settings["smoke_items"]
    return cfg


def main() -> None:
    """Parse the requested build and print its recorded metadata."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    cfg = load_config(ROOT / "configs/depth_sft_mix.yaml")
    if args.smoke:
        cfg = smoke_config(cfg)
    print(build_mix(cfg, ROOT))


if __name__ == "__main__":
    main()
