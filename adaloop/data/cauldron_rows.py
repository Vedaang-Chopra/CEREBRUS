"""One row of a Cauldron subset (HF HuggingFaceM4/the_cauldron: `images`, `texts` [{user, assistant, source}]) ->
(question, answers, grader, choices), from one of its turns.

A turn whose gold answer cannot be read without guessing gives None and is never chosen. `grader` names a rule of
`core/eval/extra_scorers.grade`; the question holds the request for the answer form that rule reads.
"""
import random
import re

from adaloop.data.extra_rows import LETTER_REQUEST, _options

Turn = tuple[str, tuple[str, ...], str, list[str] | None]  # question, answers, grader, choices

NUMBER_REQUEST = "\nAnswer with the number only."
AMOUNT_REQUEST = "\nAnswer with a number (write a percentage with the % sign) or with yes or no."
VALUE_REQUEST = "\nAnswer with the exact value or name only (write a percentage with the % sign)."

MAX_GOLD_WORDS = 6  # a longer text gold cannot be graded by exact match
A_NUMBER = re.compile(r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
STATED_ANSWER = re.compile(r"(?:^|\n)\s*Answer:\s*([^\n]+?)\s*$")  # "...\nAnswer: 3.8." at the end of a reply
GEOMVERSE_ANSWER = re.compile(r"final answer is\s*\$?(-?\d+(?:\.\d+)?)\$?\.?\s*$")
LETTERED = re.compile(r"Answer: ([A-Z])\.?")
CHOICE_LINE = re.compile(r"([A-Z])\. (.*)")
AOK_OPTIONS = re.compile(r"\nOptions: ([^\n]+?)\.?\s*$")
AOK_ANSWER = re.compile(r"(?:Answer:\s*)?([^\n]+?)\.?\s*(?:\n\s*Rationale:.*)?", re.DOTALL)
HOW_MANY = re.compile(r"\bhow (?:many|much)\b[^.!]*\?\s*$", re.IGNORECASE)
STEP_WORDS = ("count", "find", "add", "subtract", "multiply", "divide", "look", "now")
SCALE_LINE = "\nAnswer scale should be:"


def _gold(text: str) -> str:
    """The reply without surrounding space and its one closing period."""
    return text.strip().removesuffix(".").strip()


def _short(gold: str) -> bool:
    """A single value or short name: no list, no table dump, no "N/A"."""
    return bool(gold) and "\n" not in gold and ", " not in gold and not gold.startswith("{") \
        and gold.lower() != "n/a" and len(gold.split()) <= MAX_GOLD_WORDS


def _stated(reply: str) -> str:
    """The text after a closing "Answer:", else the whole reply."""
    found = STATED_ANSWER.search(reply.strip())
    return _gold(found.group(1) if found else reply)


def _yesno(user: str, reply: str) -> Turn | None:
    gold = _gold(reply).lower()
    return (user, (gold,), "yesno", None) if gold in ("yes", "no") else None


def _raven(user: str, reply: str) -> Turn | None:
    gold = _gold(reply)  # the lettered candidates are drawn in the image
    return (user + LETTER_REQUEST, (gold,), "mc", None) if re.fullmatch("[A-H]", gold) else None


def _lettered(user: str, reply: str) -> Turn | None:
    """"Question: ...\\nChoices:\\nA. x\\n...\\nAnswer with the letter." with the reply "Answer: B"."""
    found = LETTERED.fullmatch(reply.strip())
    body = user.strip().removesuffix("Answer with the letter.").rstrip()
    stem, marker, block = body.rpartition("\nChoices:\n")
    if not found or not marker:
        return None
    lines = [CHOICE_LINE.fullmatch(line) for line in block.split("\n")]
    if not all(lines) or [line.group(1) for line in lines] != [chr(65 + n) for n in range(len(lines))]:
        return None
    choices = [line.group(2).strip() for line in lines]
    index = ord(found.group(1)) - 65
    if index >= len(choices):
        return None
    return stem + marker + block + LETTER_REQUEST, (found.group(1), choices[index]), "mc", choices


def _aokvqa(user: str, reply: str) -> Turn | None:
    """"question\\n<instruction>\\nOptions: a, b, c, d." The instruction (it may ask for a rationale) is left out."""
    options, answer = AOK_OPTIONS.search(user), AOK_ANSWER.fullmatch(reply.strip())
    if not options or not answer:
        return None
    choices = [option.strip() for option in options.group(1).split(", ")]
    gold = answer.group(1).strip().lower()
    hits = [n for n, option in enumerate(choices) if option.lower() == gold]
    if len(choices) != 4 or len(hits) != 1:
        return None
    question = user.split("\n")[0] + _options(choices) + LETTER_REQUEST
    return question, (chr(65 + hits[0]), choices[hits[0]]), "mc", choices


def _clevr_math(user: str, reply: str) -> Turn | None:
    gold = _gold(reply)
    return (user + NUMBER_REQUEST, (gold,), "clean_num", None) if gold.isdigit() else None


def _geomverse(user: str, reply: str) -> Turn | None:
    found = GEOMVERSE_ANSWER.search(reply)
    return (user + NUMBER_REQUEST, (found.group(1),), "clean_num", None) if found else None


def _tabmwp(user: str, reply: str) -> Turn | None:
    """The reply is a worked solution. Only "how many / how much" questions are used, and only when its last line
    holds exactly one number that the question does not."""
    last = reply.strip().split("\n")[-1].strip()
    if not HOW_MANY.search(user) or not last or last.lower().startswith(STEP_WORDS) or "=" in last:
        return None
    asked = set(A_NUMBER.findall(user))
    numbers = [number for number in A_NUMBER.findall(last) if number not in asked]
    return (user + NUMBER_REQUEST, (numbers[0],), "clean_num", None) if len(numbers) == 1 else None


def _finqa(user: str, reply: str) -> Turn | None:
    gold = _stated(reply)
    if not (A_NUMBER.fullmatch(gold) or gold.lower() in ("yes", "no")):
        return None
    return user + AMOUNT_REQUEST, (gold,), "clean_num", None


def _value(user: str, reply: str) -> Turn | None:
    gold = _stated(reply)
    return (user + VALUE_REQUEST, (gold,), "clean_num", None) if _short(gold) else None


def _mapqa(user: str, reply: str) -> Turn | None:
    gold = _gold(reply)
    return (user, (gold,), "exact", None) if _short(gold) else None


def _screen2words(user: str, reply: str) -> Turn | None:
    return (user, (reply.strip(),), "judge", None) if reply.strip() else None


PARSERS = {
    "raven": _raven, "geomverse": _geomverse, "intergps": _lettered, "clevr_math": _clevr_math, "tabmwp": _tabmwp,
    "iconqa": _lettered, "finqa": _finqa, "tat_qa": _value, "hitab": _value, "robut_wtq": _value,
    "ai2d": _lettered, "tqa": _lettered, "scienceqa": _lettered, "figureqa": _yesno, "mapqa": _mapqa,
    "vsr": _yesno, "aokvqa": _aokvqa, "screen2words": _screen2words,
    # several images: only through `scripts/mvp.py multiimage --config configs/multiimage_cauldron.yaml`
    "nlvr2": _yesno, "multihiertt": _value,
}
# later turns refer back to earlier ones ("What about their counterparts?") or ask to dump the table
FIRST_TURN_ONLY = ("hitab", "robut_wtq")


def _tat_context(first_user: str) -> str:
    """TAT-QA gives the page text only in turn 1, ahead of that turn's question (its last line)."""
    return first_user.split(SCALE_LINE)[0].rsplit("\n", 1)[0]


def cauldron_turn(subset: str, texts: list[dict], index: int, seed: int) -> tuple[int, Turn] | None:
    """(turn number, parsed turn) of one row: a seeded choice among its usable turns; None if it has none."""
    usable = []
    for number, turn in enumerate(texts[:1] if subset in FIRST_TURN_ONLY else texts):
        user = turn["user"]
        if subset == "tat_qa" and number:
            user = f"{_tat_context(texts[0]['user'])}\n{user}"
        parsed = PARSERS[subset](user, turn["assistant"])
        if parsed:
            usable.append((number, parsed))
    return random.Random(f"{seed}:{subset}:{index}").choice(usable) if usable else None
