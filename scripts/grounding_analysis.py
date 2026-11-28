"""H3 on the saved grounding captures: CSV tables only, CPU, no model. Settings: configs/grounding_analysis.yaml.

Run from the repo root: python scripts/grounding_analysis.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from adaloop import api  # noqa: E402


def main() -> None:
    api.run_grounding_analysis(api.load_config(ROOT / "configs" / "grounding_analysis.yaml"), ROOT)


if __name__ == "__main__":
    main()
