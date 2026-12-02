"""Gold-answer loss at multiple loop depths, with one live graph at a time."""
import math
from collections.abc import Mapping, Sequence

import torch

from adaloop.core.eval.targets import best_target
from adaloop.core.model.gold_nll import target_ids
from adaloop.core.model.loops import set_loops
from adaloop.core.train.teacher import answer_log_probs
from adaloop.schemas.items import Item
from adaloop.schemas.vlm import LoadedVLM


def training_steps(stage: dict, n_items: int) -> int:
    """Return the configured step budget, rounding an epoch budget up."""
    return math.ceil(stage["epochs"] * n_items / stage["eff_batch"]) if "epochs" in stage else stage["steps"]


def lr_multiplier(step: int, total_steps: int, warmup_steps: int, schedule: str, min_lr_ratio: float) -> float:
    """Linear warmup followed by a constant or cosine learning-rate schedule."""
    if total_steps < 1 or not 0 <= warmup_steps <= total_steps or not 0 <= min_lr_ratio <= 1:
        raise ValueError("invalid learning-rate schedule bounds")
    if schedule not in ("constant", "cosine"):
        raise ValueError(f"unknown schedule {schedule!r}")
    if warmup_steps and step < warmup_steps:
        return step / warmup_steps
    if schedule == "constant":
        return 1.0
    progress = min(1.0, max(0.0, (step - warmup_steps) / max(1, total_steps - warmup_steps)))
    return min_lr_ratio + (1 - min_lr_ratio) * (1 + math.cos(math.pi * progress)) / 2


def depth_weights(variant: str, R_max: int) -> list[float]:
    """Return normalized uniform or linear weights for loop depths 1 through R_max."""
    if R_max < 1:
        raise ValueError(f"R_max must be positive, got {R_max}")
    if variant == "uniform":
        return [1.0 / R_max] * R_max
    if variant == "linear":
        total = R_max * (R_max + 1) / 2
        return [r / total for r in range(1, R_max + 1)]
    raise ValueError(f"unknown depth weight variant {variant!r}")


def gold_answer_ids(vlm: LoadedVLM, item: Item, cfg: dict) -> torch.Tensor | None:
    """Tokenize the best-scoring gold string and the end-of-message token."""
    settings = cfg["depth_sft"]
    target = best_target(item, settings["scored_graders"])
    if target is None:
        return None
    return torch.tensor(target_ids(vlm, target[0], settings["answer_lead"]), dtype=torch.long)


def depth_nll(vlm: LoadedVLM, inputs: Mapping, answer_ids: torch.Tensor, R: int) -> torch.Tensor:
    """Mean teacher-forced gold-token NLL after R passes, retaining gradients."""
    set_loops(vlm, R)
    logp = answer_log_probs(vlm, inputs, answer_ids)
    ids = answer_ids.to(logp.device)
    return -logp.gather(1, ids[:, None]).mean()


def sample_backward(vlm: LoadedVLM, inputs: Mapping, answer_ids: torch.Tensor, weights: Sequence[float],
                    beta: float, R_max: int, scale: float) -> dict:
    """Accumulate one sample's depth losses with a detached previous NLL."""
    if R_max < 1 or len(weights) != R_max or (R_max == 1 and beta != 0):
        raise ValueError("weights must match positive R_max; regression requires at least two depths")
    result = {"regress": 0.0, "loss": 0.0}
    prev = None
    for r, weight in enumerate(weights, start=1):
        nll = depth_nll(vlm, inputs, answer_ids, r)
        regression = torch.relu(nll - prev) if prev is not None else nll.new_zeros(())
        term = weight * nll + (beta / (R_max - 1) * regression if R_max > 1 else regression)
        if not torch.isfinite(term):
            raise RuntimeError(f"non-finite loss at R={r}: {term.item()}")
        result[f"nll_{r}"] = float(nll.detach())
        result["regress"] += float(regression.detach())
        result["loss"] += float(term.detach())
        prev = float(nll.detach())
        (scale * term).backward()
    return result
