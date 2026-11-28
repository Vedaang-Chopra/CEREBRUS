"""Tables over saved loop-inspection captures (no model)."""
import pandas as pd
import torch
from torch.nn import functional as F


def pass_cosines(h_last: torch.Tensor) -> torch.Tensor:
    """(R, R) cosine similarity between the last-token states `h_last` (R, D) of the passes."""
    unit = F.normalize(h_last.float(), dim=-1)
    return unit @ unit.T


def vector_table(capture: dict, layer: int | None = None) -> pd.DataFrame:
    """Per pass: norm of the last-token state, norm of its change, change over ||h_{p-1}||."""
    h = capture["layers"][layer or capture["last_layer"]]["h_last"].float()  # (R, D)
    delta = torch.full((len(h),), float("nan"))
    delta[1:] = (h[1:] - h[:-1]).norm(dim=-1)
    relative = delta.clone()
    relative[1:] /= h[:-1].norm(dim=-1).clamp(min=1e-12)
    return pd.DataFrame({"pass": range(1, len(h) + 1), "norm": h.norm(dim=-1).tolist(),
                         "delta_norm": delta.tolist(), "delta_rel": relative.tolist()})


def readout_table(capture: dict) -> pd.DataFrame:
    """Per pass: the top tokens with their probabilities, entropy, KL to the previous and to the last pass."""
    out = capture["readout"]
    rows = []
    for p, (tokens, probs) in enumerate(zip(out["top_tokens"], out["top_p"].tolist())):
        rows.append({"pass": p + 1, "top tokens (prob)": " | ".join(f"{t!r} {q:.3f}" for t, q in zip(tokens, probs)),
                     "entropy": out["entropy"][p].item(), "kl_prev": out["kl_prev"][p].item(),
                     "kl_last": out["kl_last"][p].item()})
    return pd.DataFrame(rows)


def answers_table(captures: list[dict]) -> pd.DataFrame:
    """One row per (item, R): the answer now, the saved grid answer at k = 1 (None without one) and whether equal."""
    rows = []
    for c in captures:
        for R, pred in enumerate(c["preds"], start=1):
            has_grid = str(R) in c["grid_pred"]
            grid = c["grid_pred"].get(str(R))
            rows.append({"benchmark": c["benchmark"], "item_id": c["item_id"], "pattern": c["pattern"], "R": R,
                         "pred": pred, "grid_pred": grid, "same": pred == grid if has_grid else None})
    return pd.DataFrame(rows)


def summary_table(captures: list[dict]) -> pd.DataFrame:
    """One row per (item, pass): attention mass and entropy on the image, readout numbers, mean patch change."""
    rows = []
    for c in captures:
        last, out = c["layers"][c["last_layer"]], c["readout"]
        change = last["change_rel"].float().mean(dim=-1).tolist()  # passes 2..R
        for p in range(len(c["preds"])):
            rows.append({"benchmark": c["benchmark"], "item_id": c["item_id"], "pattern": c["pattern"],
                         "pass": p + 1, "n_vis": c["n_vis"], "vis_mass": last["vis_mass"][p].item(),
                         "attn_entropy": last["attn_entropy"][p].item(),
                         "entropy": out["entropy"][p].item(), "kl_prev": out["kl_prev"][p].item(),
                         "kl_last": out["kl_last"][p].item(),
                         "patch_change_rel": float("nan") if p == 0 else change[p - 1], "pred": c["preds"][p]})
    return pd.DataFrame(rows)


def item_answers(capture: dict) -> pd.DataFrame:
    """Per R of one item: the answer now, the saved grid answer, whether equal, and whether the grid row was right."""
    table = answers_table([capture])[["R", "pred", "grid_pred", "same"]]
    table["grid_right"] = [digit == "1" for digit in capture["pattern"]]
    return table


def loop_task_table(saved: dict) -> pd.DataFrame:
    """`summary_table` of the per-task items and of the summary set; `group` is the task, or "summary set (n)"."""
    groups = {}
    for name, capture in saved["tasks"].items():
        groups.setdefault(saved["meta"]["tasks"][name]["task"], []).append(capture)
    if saved["summary"]:
        groups[f"summary set ({len(saved['summary'])})"] = saved["summary"]
    return pd.concat([summary_table(captures).assign(group=group) for group, captures in groups.items()],
                     ignore_index=True)
