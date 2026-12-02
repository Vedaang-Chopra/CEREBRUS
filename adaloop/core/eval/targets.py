"""Choose gold strings using the same scorer as evaluation."""
from collections import Counter
from collections.abc import Sequence

from adaloop.core.eval import extra_scorers
from adaloop.core.eval.actions import grade_action, parse_action
from adaloop.core.eval.scorers import score
from adaloop.core.eval.vqa_normalize import process_vqa_answer
from adaloop.core.model.gold_nll import gold_targets
from adaloop.schemas.items import Item


def item_score(item: Item, pred: str | None) -> float | None:
    """Score a prediction with the item's primary evaluation grader."""
    grader = item.meta.get("grader")
    if grader is None:
        return score(item.benchmark, pred, item.answers)
    if grader == "action":
        return grade_action(parse_action(pred), item.meta["action"], item.meta["box"])
    return extra_scorers.grade(grader, pred, list(item.answers), item.meta.get("choices"))


def best_target(item: Item, scored_graders: Sequence[str]) -> tuple[str, float] | None:
    """Choose the highest-scoring writable answer, breaking ties by reference frequency."""
    candidates = gold_targets(item.meta.get("grader") or "exact", item.answers, scored_graders)
    counts = Counter(process_vqa_answer(answer) for answer in item.answers)
    best = None
    best_key = None
    for candidate in candidates:
        value = item_score(item, candidate)
        if value is None:
            continue
        key = (value, counts[process_vqa_answer(candidate)])
        if best_key is None or key > best_key:
            best, best_key = (candidate, value), key
    return best
