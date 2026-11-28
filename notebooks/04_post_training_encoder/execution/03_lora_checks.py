"""S9 checks for notebooks/04_post_training_encoder/03_post_training: one step, adapter, gradients, loops, loss.

Run on the GPU host from the repo root: python notebooks/04_post_training_encoder/execution/03_lora_checks.py
Needs the S8 teacher cache (python scripts/mvp.py teacher). Writes <out_dir>/nb10/.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from utils.gpus import select_gpu_group  # noqa: E402  before adaloop.api: importing it initializes CUDA

N_TARGETS = 48  # q/k/v/o of the 12 core layers (checked against the config regex on attach)


def main() -> None:
    """The model checks of S9, each saved for the notebook."""
    select_gpu_group("configs/mvp.yaml")  # first free pair of gpu_groups (0-3 only)
    import pandas as pd

    from adaloop import api

    _, cfg = api.setup_notebook("configs/train_lora.yaml")
    assert cfg["compressor"] != "none", "compressor must not be none (S5 froze divprune in configs/mvp.yaml)"
    out_dir = ROOT / cfg["out_dir"] / "nb10"
    out_dir.mkdir(parents=True, exist_ok=True)
    items = api.teacher_items(cfg, ROOT, limit=cfg["smoke"]["n_per_benchmark"])
    targets = api.load_targets(items, cfg, ROOT)
    vcfg = api.variant_config(cfg, "A")
    print("[STAGE] load model")
    vlm = api.load_models(cfg, 1)[0]
    checks = {"git_hash": api.git_hash(), "n_items": len(items), "n_teacher_records": len(targets)}

    ### Step-1:- One optimizer step on a throwaway adapter
    print("[STAGE] one optimizer step")
    r = api.one_step_check(vlm, items[:4], targets, vcfg, R=3, k=0.25)
    print(r)
    assert r["n_trainable_not_lora"] == 0, r
    assert r["n_trainable_tensors"] == 2 * N_TARGETS, r
    assert r["n_base_changed"] == 0, r
    assert r["n_lora_modules_changed"] == N_TARGETS, r
    checks["one_step"] = r
    print("✓ one step: only LoRA weights train, the base model is unchanged")

    ### Step-2:- Attach the adapter
    pm = api.attach_lora(vlm, vcfg)
    names = api.lora_target_names(vlm, vcfg)
    assert len(names) == api.expected_target_count(vlm) == N_TARGETS, (len(names), api.expected_target_count(vlm))
    assert all("lora_" in name for name in api.lora_parameters(vlm)), list(api.lora_parameters(vlm))
    checks["target_names"] = list(names)
    print(f"✓ adapter attached: {len(names)} target modules")

    ### Step-3:- Gradients at R = 1, 3, 5
    print("[STAGE] gradients")
    grad_rows = {R: pd.DataFrame(api.lora_grad_norms(vlm, items[0], targets, vcfg, R, 0.25)) for R in (1, 3, 5)}
    pd.concat(grad_rows.values()).to_csv(out_dir / "grad_norms.csv", index=False)
    for R, rows in grad_rows.items():
        assert len(rows) == N_TARGETS and rows.layer.nunique() == N_TARGETS // 4, (R, len(rows))
        assert rows.grad_norm.min() > 0, (R, rows.sort_values("grad_norm").head(3))
    print(f"✓ gradients reach all {N_TARGETS} LoRA modules at R = 1, 3, 5")

    ### Step-4:- Loop count of the student
    print("[STAGE] layer calls")
    calls = {}
    for R in (1, 3, 5):
        calls[R] = api.student_layer_calls(vlm, items[0], targets, vcfg, R, 0.25)
        assert calls[R] == api.expected_layer_calls(vlm) and sum(calls[R]) == 12 + 12 * R, (R, calls[R])
    checks["layer_calls"] = calls
    print("✓ layer calls match the loop count: sum = 12 + 12R for R = 1, 3, 5")

    ### Step-5:- Which teacher record each sample is paired with
    print("[STAGE] schedule vs teacher records")
    schedules = []
    for key in ("A", "B"):
        vc = api.variant_config(cfg, key)
        schedules.append(pd.DataFrame(api.schedule_table(items, targets, vc, 200)).assign(variant=key))
    pd.concat(schedules).to_csv(out_dir / "schedule.csv", index=False)

    ### Step-6:- Loss at k = 1
    print("[STAGE] loss at k = 1")
    probe = pd.DataFrame(api.probe_loss(vlm, items[:cfg["smoke"]["probe_items"]], targets, vcfg, ks=[1.0]))
    probe.to_csv(out_dir / "probe_loss.csv", index=False)
    assert probe.loss.max() < 1e-2, probe.sort_values("loss", ascending=False).head(3)
    print(f"✓ loss at k = 1: max {probe.loss.max():.2e} over {len(probe)} samples (BF16 noise)")
    api.remove_lora(pm)
    (out_dir / "checks.json").write_text(json.dumps(checks, indent=1))
    print(f"saved {out_dir}")


if __name__ == "__main__":
    main()
