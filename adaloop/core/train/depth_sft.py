"""Gold-answer loss at multiple loop depths, with one live graph at a time."""
from collections.abc import Mapping, Sequence

import torch

from adaloop.core.model.gold_nll import gold_targets, target_ids
from adaloop.core.model.loops import set_loops
from adaloop.core.train.teacher import answer_log_probs
from adaloop.schemas.items import Item
from adaloop.schemas.vlm import LoadedVLM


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
    """Tokenize the first scorable gold string and the end-of-message token."""
    settings = cfg["depth_sft"]
    grader = item.meta.get("grader", "exact")
    targets = gold_targets(grader, item.answers, settings["scored_graders"])
    if not targets:
        return None
    return torch.tensor(target_ids(vlm, targets[0], settings["answer_lead"]), dtype=torch.long)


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
