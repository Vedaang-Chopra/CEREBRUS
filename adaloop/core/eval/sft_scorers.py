"""Additional verifiers for depth-SFT answers."""
import json
import re
from collections.abc import Sequence
from decimal import Decimal, InvalidOperation


NUMBER = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|[-+]?\.\d+")


def score_numeric_final(prediction: str | None, answers: Sequence[str]) -> float:
    """Compare the last numeric value in the prediction with a numeric gold answer."""
    if not prediction or not answers:
        return 0.0
    found = NUMBER.findall(prediction)
    if not found or not NUMBER.fullmatch(answers[0].strip()):
        return 0.0
    try:
        return float(Decimal(found[-1].replace(",", "")) == Decimal(answers[0].strip().replace(",", "")))
    except InvalidOperation:
        return 0.0


def score_function_call(prediction: str | None, answers: Sequence[str]) -> float:
    """Compare a JSON call's name and arguments exactly, ignoring JSON formatting."""
    if not prediction or not answers:
        return 0.0
    try:
        pred = json.loads(prediction)
        gold = json.loads(answers[0])
    except (ValueError, TypeError):
        return 0.0
    if not isinstance(pred, dict) or not isinstance(gold, dict):
        return 0.0
    if not all(key in pred and key in gold for key in ("name", "arguments")):
        return 0.0
    return float(pred["name"] == gold["name"] and
                 json.dumps(pred["arguments"], sort_keys=True) == json.dumps(gold["arguments"], sort_keys=True))
