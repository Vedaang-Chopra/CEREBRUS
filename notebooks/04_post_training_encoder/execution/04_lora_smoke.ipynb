"""S9 smoke training with the loss before and after (what `scripts/mvp.py train --smoke` does not check).

Run on the GPU host from the repo root: python notebooks/04_post_training_encoder/execution/03_lora_smoke.py
Needs the S8 teacher cache. Writes the smoke run folders and <out_dir>/nb10/smoke_loss.csv.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from utils.gpus import select_gpu_group  # noqa: E402  before adaloop.api: importing it initializes CUDA


def main() -> None:
    """For each variant: probe loss, a short run, probe loss again."""
    select_gpu_group("configs/mvp.yaml")
    import pandas as pd

    from adaloop import api

    _, cfg = api.setup_notebook("configs/train_lora.yaml")
    out_dir = ROOT / cfg["out_dir"] / "nb10"
    out_dir.mkdir(parents=True, exist_ok=True)
    items = api.teacher_items(cfg, ROOT, limit=cfg["smoke"]["n_per_benchmark"])
    targets = api.load_targets(items, cfg, ROOT)
    probe_items = items[:cfg["smoke"]["probe_items"]]
    print("[STAGE] load model")
    vlm = api.load_models(cfg, 1)[0]
    table = []
    for key in ("A", "B"):
        print(f"[STAGE] smoke training, variant {key}")
        vc = api.variant_config(cfg, key)
        run_dir = api.lora_run_dir(vc, ROOT, "smoke")
        fresh = not (run_dir / "train_state.pt").exists()
        pm = api.attach_lora(vlm, vc)
        before = pd.DataFrame(api.probe_loss(vlm, probe_items, targets, vc))
        history = api.train_lora(vlm, pm, items, targets, vc, run_dir, steps=cfg["smoke"]["steps"],
                                 eff_batch=cfg["smoke"]["eff_batch"])
        after = pd.DataFrame(api.probe_loss(vlm, probe_items, targets, vc))
        table.append({"variant": key, "loss_before": before.loss.mean(), "loss_after": after.loss.mean(),
                      "fresh_run": fresh, **api.lora_run_estimate(history, vc, cfg["smoke"]["eff_batch"])})
        pd.DataFrame(table).to_csv(out_dir / "smoke_loss.csv", index=False)
        if fresh:
            assert after.loss.mean() < before.loss.mean(), (key, before.loss.mean(), after.loss.mean())
        print(f"{key}: probe loss {before.loss.mean():.4f} -> {after.loss.mean():.4f} | fresh run: {fresh}")
        api.remove_lora(pm)
    print(f"saved {out_dir / 'smoke_loss.csv'}")


if __name__ == "__main__":
    main()
