"""S8 checks for notebooks/04_post_training_encoder/02_teacher_cache: one item, sample cache, cache = live, resume.

Run on the GPU host from the repo root: python notebooks/04_post_training_encoder/execution/02_teacher_sample.py
Run it before `python scripts/mvp.py teacher --shard i/n`: that command does not repeat these checks.
Writes under <out_dir>/nb09/: its own cache, one_item.json, live_check.csv, run_summary.json.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from utils.gpus import select_for_notebook  # noqa: E402  before adaloop.api: importing it initializes CUDA

CONFIG = "configs/train_lora.yaml"


def main() -> None:
    """One item, then the sample cache, the live comparison and resume."""
    _, n_copies = select_for_notebook(CONFIG)
    import pandas as pd
    import torch

    from adaloop import api

    _, cfg = api.setup_notebook(CONFIG)
    R_list, top_n, tol = cfg["teacher"]["R_list"], cfg["teacher"]["top_n"], cfg["teacher"]["check_prob_tol"]
    check_root = ROOT / cfg["out_dir"] / "nb09"  # the checks write their own cache, apart from the full run's
    check_cfg = {**cfg, "teacher": {**cfg["teacher"], "out_dir": str(check_root)}}
    check_root.mkdir(parents=True, exist_ok=True)
    print("[STAGE] load model")
    vlms = api.load_models(cfg, n_copies)
    vlm = vlms[0]
    tok = vlm.processor.tokenizer

    ### Step-1:- One item at every R
    one = api.teacher_items(cfg, ROOT, limit=1)[:1]
    print("[STAGE] one item")
    api.build_teacher_cache(vlms[:1], one, check_cfg, ROOT)
    one_rows, one_tensors = api.teacher_records(check_cfg, ROOT, one)
    shown = []
    for row, record in zip(one_rows, one_tensors):
        lines = []
        for step, token_id in enumerate(record["answer_ids"].tolist()):
            probs = record["top_logp"][step, :5].exp().tolist()
            top = ", ".join(f"{tok.decode([i], skip_special_tokens=False)!r} {p:.3f}"
                            for i, p in zip(record["top_ids"][step, :5].tolist(), probs))
            lines.append(f"  token {step}: {tok.decode([token_id], skip_special_tokens=False)!r} | top5: {top} "
                         f"| tail {record['tail_logp'][step].exp():.2e}")
        shown.append({**{k: row[k] for k in ("R", "raw_output", "pred", "answers", "correct")}, "tokens": lines})
        print(f"\nR={row['R']} | raw {row['raw_output']!r} | pred {row['pred']!r} | gold {row['answers'][:3]}")
        print("\n".join(lines))
    (check_root / "one_item.json").write_text(
        json.dumps({"question": one[0].question, "answers": list(one[0].answers), "records": shown}, indent=1))
    assert [row["R"] for row in one_rows] == R_list, [row["R"] for row in one_rows]
    for row, record in zip(one_rows, one_tensors):
        n = row["n_answer_tokens"]
        assert row["parse_ok"] and not row["hit_limit"], f"R={row['R']}: {row['raw_output']!r}"
        assert record["top_ids"].shape == record["top_logp"].shape == (n, top_n) and record["tail_logp"].shape == (n,)
        assert torch.equal(record["top_ids"][:, 0], record["answer_ids"]), f"R={row['R']}: the greedy token is not the top token"
    print(f"✓ one item: {len(R_list)} records, parsed, shapes (n, {top_n}), greedy token = top token")

    ### Step-2:- Sample cache, then cache = live
    sample = api.teacher_items(cfg, ROOT, limit=cfg["sample_items"])
    print("[STAGE] sample cache")
    run = api.build_teacher_cache(vlms, sample, check_cfg, ROOT)
    rows, _ = api.teacher_records(check_cfg, ROOT, sample)
    print("[STAGE] cache = live")
    live = pd.DataFrame(api.check_teacher_live(vlm, sample, check_cfg, ROOT))
    live.to_csv(check_root / "live_check.csv", index=False)
    assert len(rows) == len(live) == len(sample) * len(R_list), (len(rows), len(live))
    worst = live.sort_values("max_prob_diff", ascending=False).head(3)
    assert live.max_prob_diff.max() <= tol, f"cache differs from live by more than {tol}:\n{worst}"
    print(f"✓ cache = live: largest top-token probability gap {live.max_prob_diff.max():.4f} (tolerance {tol})")

    ### Step-3:- Resume adds nothing
    again = api.build_teacher_cache(vlms, sample, check_cfg, ROOT)
    rows_after, _ = api.teacher_records(check_cfg, ROOT, sample)
    assert again["new_records"] == 0 and len(rows_after) == len(rows), (again, len(rows_after))
    print(f"✓ resume: no new records, still {len(rows_after)}")
    summary_path = check_root / "run_summary.json"
    # keep the timing of the run that computed the records: a resumed run has none
    if run["new_records"] or not summary_path.exists():
        summary_path.write_text(json.dumps({
            "folder": str(run["folder"].relative_to(ROOT)), "new_records": run["new_records"], "seconds": run["seconds"],
            "n_items": len(sample), "n_copies": n_copies, "n_gpu_groups": len(cfg["gpu_groups"]),
            "resume_new_records": again["new_records"]}, indent=1))
    print(f"full run: python scripts/mvp.py teacher --shard i/{len(cfg['gpu_groups'])}")


if __name__ == "__main__":
    main()
