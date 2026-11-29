"""S9 eval probe: dev items with the adapter off (base) and with the saved smoke adapter. A probe, not a result.

Run on the GPU host from the repo root, after 03_lora_smoke.py (or `scripts/mvp.py train --smoke` for A and B):
  python notebooks/04_post_training_encoder/execution/03_lora_eval_probe.py
Writes <out_dir>/nb10/eval_probe.jsonl.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from utils.gpus import select_gpu_group  # noqa: E402  before adaloop.api: importing it initializes CUDA


def main() -> None:
    """Greedy answers of both variants at the smoke keep fractions and loop counts."""
    select_gpu_group("configs/mvp.yaml")
    import pandas as pd

    from adaloop import api

    _, cfg = api.setup_notebook("configs/train_lora.yaml")
    out_dir = ROOT / cfg["out_dir"] / "nb10"
    out_dir.mkdir(parents=True, exist_ok=True)
    n_dev = cfg["smoke"]["eval_items_per_benchmark"]
    dev = api.load_gqa(cfg, "dev", limit=n_dev, root=ROOT) + api.load_textvqa(cfg, "dev", limit=n_dev, root=ROOT)
    print("[STAGE] load model")
    vlm = api.load_models(cfg, 1)[0]
    print("[STAGE] eval probe")
    rows = []
    for key in ("A", "B"):
        vc = api.variant_config(cfg, key)
        adapter = api.require_saved(api.lora_run_dir(vc, ROOT, "smoke") / "adapter",
                                    "notebooks/04_post_training_encoder/execution/03_lora_smoke.py")
        pm = api.load_lora(vlm, adapter)
        rows += api.lora_eval_probe(vlm, pm, dev, vc)
        api.remove_lora(pm)
    path = out_dir / "eval_probe.jsonl"
    pd.DataFrame(rows).to_json(path, orient="records", lines=True)
    print(pd.DataFrame(rows).groupby(["model_variant", "k", "R"]).correct.mean().unstack("R").round(3).to_string())
    print(f"saved {path}")


if __name__ == "__main__":
    main()
