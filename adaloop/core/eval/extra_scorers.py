"""Scorers of the headroom-probe datasets: multiple choice, ChartQA relaxed accuracy, CLEVR, RealWorldQA.

`answers[0]` is the gold answer; for multiple choice it is the option letter and `answers[1]`, if present, that option's
text. A missing prediction scores 0.0.
`grade` is the verifier by grader name; open-ended rows ("judge") are graded later (`core/eval/judge.py`).
"""
import math
import re
import string
from collections.abc import Sequence

from adaloop.core.eval.sft_scorers import score_function_call, score_numeric_final
from adaloop.core.eval.vqa_normalize import process_vqa_answer

# a lone letter, or a letter followed by ")", ".", ":" or ","; "A dog" is not the letter A
LETTER = re.compile(r"^\(?\s*([A-Za-z])\s*(?:[).:,]|$)")
CHARTQA_TOLERANCE = 0.05  # part of the metric's definition, not a setting
NO_PUNCTUATION = str.maketrans("", "", string.punctuation)
# "the answer is (B).", "Option: C": a capital letter that ends the clause, so "the answer is A dog" is not A
NAMED_LETTER = re.compile(r"\b(?i:answer|option|choice)(?i:\s+is)?\s*:?\s*\(?([A-Z])\)?\s*(?=[.,;:]|$)")
THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")
YES_NO = re.compile(r"\W*(yes|no)\b", re.IGNORECASE)
NUMBER = re.compile(r"\d+(?:\.\d+)?|\.\d+")
ANLS_THRESHOLD = 0.5  # part of the metric's definition, not a setting
# `clean_num`: an amount as models write it, after currency signs and thousands separators are removed
AMOUNT = re.compile(r"(?:(?:about|approximately|approx\.|~|≈)\s*)?([-+]?(?:\d+(?:\.\d*)?|\.\d+))\s*(%|percent\b)?"
                    r"(?P<unit>(?:\s*[A-Za-z°²³/]+){0,2})", re.IGNORECASE)
ACCOUNTING = re.compile(r"\((\d+(?:\.\d+)?%?)\)")  # "(123)" is -123 in financial tables
CURRENCY = str.maketrans({"$": None, "€": None, "£": None, "¥": None, "₹": None, "−": "-"})
ROUNDING_LIMIT = 0.01  # `clean_num`: a rounded prediction must still be within 1% of the gold number
# `relaxed_clean`: "1 198.22" is one number only in full groups of three; "25 1782" is not
SPACED_THOUSANDS = re.compile(r"[-+]?\d{1,3}(?: \d{3})+(?!\d| \d)(?:\.\d+)?")
QUANTITY = re.compile(r"([-+]?(?:\d+(?:\.\d+)?|\.\d+))\s*%?((?:\s*[A-Za-z][A-Za-z./]*){0,4})")  # number, unit words
SCALE_WORDS = {"thousand": 3, "k": 3, "million": 6, "mn": 6, "billion": 9, "bn": 9, "trillion": 12}


def score_mc(prediction: str | None, answers: Sequence[str]) -> float:
    """1.0 if the predicted option letter is the gold one, or, without a letter, the gold option's text was written."""
    if not prediction:
        return 0.0
    pred = prediction.strip()
    found = LETTER.match(pred)
    if found:
        return float(found.group(1).upper() == answers[0])
    if len(answers) < 2:
        return 0.0
    return float(pred.rstrip(".").lower() == answers[1].strip().rstrip(".").lower())


def _number(text: str) -> float | None:
    """The value of "12.5" or "40%" (as 0.4); None if it is not a number."""
    try:
        return float(text[:-1]) / 100.0 if text.endswith("%") else float(text)
    except ValueError:
        return None


def score_chartqa(prediction: str | None, answers: Sequence[str]) -> float:
    """Relaxed accuracy (Methani et al. 2020; the `relaxed_correctness` rule of Pix2Struct and lmms-eval): numbers within
    5% of a non-zero gold number, anything else equal ignoring case. A final period of the prediction is dropped."""
    if not prediction:
        return 0.0
    pred, gold = prediction.strip().rstrip("."), answers[0].strip()
    pred_value, gold_value = _number(pred), _number(gold)
    if pred_value is not None and gold_value:
        return float(abs(pred_value - gold_value) / abs(gold_value) <= CHARTQA_TOLERANCE)
    return float(pred.lower() == gold.lower())


def score_clevr(prediction: str | None, answers: Sequence[str]) -> float:
    """Exact match after VQA answer processing (lower case, punctuation, "three" -> "3")."""
    if not prediction or not prediction.strip():
        return 0.0
    return float(process_vqa_answer(prediction) == process_vqa_answer(answers[0]))


def score_realworldqa(prediction: str | None, answers: Sequence[str]) -> float:
    """Option letter if the gold answer is a capital A-E, else equal ignoring case and ASCII punctuation."""
    gold = answers[0].strip()
    if len(gold) == 1 and gold in "ABCDE":
        return score_mc(prediction, (gold,))
    if not prediction:
        return 0.0
    return float(prediction.strip().lower().translate(NO_PUNCTUATION) == gold.lower().translate(NO_PUNCTUATION))


def _exact(prediction: str, answers: Sequence[str]) -> float:
    """1.0 if the prediction equals any gold answer after VQA answer processing."""
    pred = process_vqa_answer(prediction)
    return float(any(pred == process_vqa_answer(answer) for answer in answers))


def _value(text: str) -> float | None:
    """The number a short answer states ("1,200", "3.50.", "three", "40%" as 0.4); None if it is not one."""
    text = THOUSANDS.sub("", text.strip().rstrip("."))
    value = _number(text)
    return value if value is not None else _number(process_vqa_answer(text))


def _exact_num(prediction: str, answers: Sequence[str]) -> float:
    """Numeric equality; a gold answer that is not a number is compared as in `_exact`."""
    pred = _value(prediction)
    for answer in answers:
        gold = _value(answer)
        if gold is None:
            if _exact(prediction, (answer,)):
                return 1.0
        elif pred is not None and math.isclose(pred, gold, rel_tol=1e-9, abs_tol=1e-9):
            return 1.0
    return 0.0


def _amount(text: str) -> tuple[float, int, bool, bool] | None:
    """(value, decimals written, has a percent sign, has a unit) of "$1,200", "13 gardens", "-5.3%", "(123)"."""
    text = THOUSANDS.sub("", text.strip().rstrip(".").translate(CURRENCY).strip())
    text = ACCOUNTING.sub(r"-\1", text) if ACCOUNTING.fullmatch(text) else text
    found = AMOUNT.fullmatch(text) or AMOUNT.fullmatch(process_vqa_answer(text))
    if not found:
        return None
    number = found.group(1)
    return float(number), len(number.partition(".")[2]), found.group(2) is not None, bool(found.group("unit"))


def _clean_num(prediction: str, answers: Sequence[str]) -> float:
    """Numeric match after cleaning (currency, thousands separators, units, %); a gold answer that is not a bare number
    is compared as in `_exact`.

    A side with a percent sign counts both as written and divided by 100 ("4.5%" matches 4.5 and 0.045). A prediction
    with fewer decimals matches if it is the gold number rounded and within 1% of it.
    """
    gold, pred = _amount(answers[0]), _amount(prediction)
    if gold is None or gold[3]:  # "yes", a name, or a text that starts with a number
        return _exact(prediction, answers)
    if pred is None:
        return 0.0
    (p, decimals, pred_percent, _), (g, _, gold_percent, _) = pred, gold
    golds = [g, g / 100.0] if gold_percent else [g]
    preds = [(p, decimals), (p / 100.0, decimals + 2)] if pred_percent else [(p, decimals)]
    for gold_value in golds:
        for value, places in preds:
            if math.isclose(value, gold_value, rel_tol=1e-9, abs_tol=1e-9):
                return 1.0
            rounded = places > 0 and math.isclose(round(gold_value, places), value, rel_tol=1e-9, abs_tol=1e-9)
            if rounded and abs(value - gold_value) <= ROUNDING_LIMIT * abs(gold_value):
                return 1.0
    return 0.0


def _quantity(text: str) -> tuple[float, set[int], bool] | None:
    """(number as written, its scale words, has other unit words) of "$1 198.22 million"; None if it is not one number."""
    text = THOUSANDS.sub("", text.translate(CURRENCY).strip())
    spaced = SPACED_THOUSANDS.match(text)
    if spaced:
        text = spaced.group().replace(" ", "") + text[spaced.end():]
    found = QUANTITY.fullmatch(text)
    if not found:
        return None
    words = [word.strip(".").lower() for word in found.group(2).split()]
    scales = {SCALE_WORDS[word] for word in words if word in SCALE_WORDS}
    return float(found.group(1)), scales, any(word not in SCALE_WORDS for word in words)


def _unwrapped(text: str) -> str:
    """"[United Kingdom, Cape Verde]." -> "united kingdom, cape verde"."""
    text = text.strip().rstrip(".")
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1]
    return " ".join(text.replace("'", "").lower().split())


def _relaxed_clean(prediction: str, answers: Sequence[str]) -> float:
    """`relaxed`, and for what it rejects the same 5% rule after removing format: unit words, currency signs, %,
    thousands separators (commas or spaces) and the brackets of a list gold.

    Numbers are compared as written and never rescaled: "456.4 billion" matches the gold "456.4" (the chart's unit),
    but two different scale words never match. A gold answer with other words ("5 star") is compared as text.
    """
    for answer in answers:
        if score_chartqa(prediction, (answer,)):
            return 1.0
        gold, pred = _quantity(answer.strip().rstrip(".")), _quantity(prediction.strip().rstrip("."))
        if gold is None or gold[2]:
            if _unwrapped(prediction) == _unwrapped(answer):
                return 1.0
        elif pred is not None and not (gold[1] and pred[1] and gold[1] != pred[1]):
            if abs(pred[0] - gold[0]) <= CHARTQA_TOLERANCE * abs(gold[0]):  # gold 0: only 0
                return 1.0
    return 0.0


def _edit_distance(a: str, b: str) -> int:
    """Levenshtein distance."""
    previous = list(range(len(b) + 1))
    for i, char_a in enumerate(a, 1):
        current = [i]
        for j, char_b in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (char_a != char_b)))
        previous = current
    return previous[-1]


def anls(prediction: str, answers: Sequence[str]) -> float:
    """ANLS of one question (Biten et al. 2019, DocVQA): best over gold answers of 1 - NL if NL < 0.5, else 0, where NL
    is the edit distance over the longer length; case and surrounding / repeated spaces are ignored."""
    pred = " ".join(prediction.lower().split())
    best = 0.0
    for answer in answers:
        gold = " ".join(answer.lower().split())
        nl = _edit_distance(pred, gold) / max(len(pred), len(gold), 1)
        if nl < ANLS_THRESHOLD:
            best = max(best, 1.0 - nl)
    return best


def _option_text(text: str) -> str:
    return " ".join(text.lower().split()).strip(" .\"'")


def _letter_of(text: str, options: Sequence[str]) -> int | None:
    """Index of the option whose text `text` is."""
    wanted = _option_text(text)
    return next((n for n, option in enumerate(options) if _option_text(option) == wanted), None)


def _mc(prediction: str, answers: Sequence[str], choices: Sequence[str] | None) -> float:
    """The predicted option against the gold one. The gold answer is a letter or an option's text; the prediction is
    read as a letter first ("(B)", "B. cat", "the answer is B"), else as an option's text."""
    options = list(choices or [])
    letters = string.ascii_uppercase[: len(options)] if options else string.ascii_uppercase
    gold = answers[0].strip()
    if len(gold) == 1 and gold.upper() in letters:
        gold_letter = gold.upper()
    else:
        index = _letter_of(gold, options)
        if index is None:
            return _exact(prediction, answers)
        gold_letter = letters[index]
    pred = prediction.strip()
    found = LETTER.match(pred) or NAMED_LETTER.search(pred)
    if found and found.group(1).upper() in letters:
        return float(found.group(1).upper() == gold_letter)
    index = _letter_of(pred, options)
    if index is not None:
        return float(letters[index] == gold_letter)
    # without `choices`, the gold option's text may be the second answer
    return float(not options and len(answers) > 1 and _option_text(pred) == _option_text(answers[1]))


def _yesno(prediction: str, answers: Sequence[str]) -> float:
    """The leading yes / no of the prediction against that of the gold answer."""
    pred, gold = YES_NO.match(prediction), YES_NO.match(answers[0])
    if gold is None:
        raise ValueError(f"yesno grader: gold answer {answers[0]!r} is neither yes nor no")
    return float(pred is not None and pred.group(1).lower() == gold.group(1).lower())


def _ocr(prediction: str, answers: Sequence[str]) -> float:
    """OCRBench's rule (Yuliang-Liu/MultimodalOCR, OCRBench/example.py): a gold answer is contained in the prediction,
    ignoring case; newlines count as spaces."""
    pred = prediction.lower().strip().replace("\n", " ")
    return float(any(answer.lower().strip().replace("\n", " ") in pred for answer in answers))


def _ocr_math(prediction: str, answers: Sequence[str]) -> float:
    """The same script's rule for formulas (HME100k): contained after removing spaces and newlines; case counts."""
    def squeeze(text: str) -> str:
        return text.strip().replace("\n", " ").replace(" ", "")

    return float(any(squeeze(answer) in squeeze(prediction) for answer in answers))


def _point(prediction: str, answers: Sequence[str]) -> float:
    """1.0 if the predicted click lies in the gold box. `answers`: x1, y1, x2, y2 as fractions of width / height.

    The prediction is two numbers (x, y) or a box of four (its centre is taken), on a 0-1000 scale, or fractions if
    none is above 1; anything else (other counts, pixel values above 1000) is wrong.
    """
    numbers = [float(n) for n in NUMBER.findall(prediction)]
    if len(numbers) == 4:
        numbers = [(numbers[0] + numbers[2]) / 2, (numbers[1] + numbers[3]) / 2]
    if len(numbers) != 2:
        return 0.0
    scale = 1.0 if max(numbers) <= 1.0 else 1000.0
    x, y = (n / scale for n in numbers)
    x1, y1, x2, y2 = (float(answer) for answer in answers)
    return float(x1 <= x <= x2 and y1 <= y <= y2)


GRADERS = {
    "numeric_final": score_numeric_final,
    "function_call": score_function_call,
    "point": _point,
    "ocr": _ocr,
    "ocr_math": _ocr_math,
    "exact": _exact,
    "exact_num": _exact_num,
    "clean_num": _clean_num,
    "relaxed": lambda prediction, answers: max(score_chartqa(prediction, (answer,)) for answer in answers),
    "relaxed_clean": _relaxed_clean,
    "anls": lambda prediction, answers: float(anls(prediction, answers) >= ANLS_THRESHOLD),
    "yesno": _yesno,
}


def grade(grader: str, pred: str | None, answers: list[str], choices: list[str] | None = None) -> float | None:
    """1.0 / 0.0 of one prediction under `grader` (exact, exact_num, clean_num, relaxed, relaxed_clean, anls, mc, yesno,
    ocr, ocr_math, point); a missing or blank prediction is 0.0. "judge" gives None: the LLM judge fills it later (`scripts/mvp.py judge`)."""
    if grader == "judge":
        return None
    if grader != "mc" and grader not in GRADERS:
        raise ValueError(f"unknown grader {grader!r}; known: {sorted([*GRADERS, 'mc', 'judge'])}")
    if not answers:
        raise ValueError(f"grader {grader!r}: no gold answers")
    if not pred or not pred.strip():
        return 0.0
    if grader == "mc":
        return _mc(pred, answers, choices)
    return GRADERS[grader](pred, answers)
