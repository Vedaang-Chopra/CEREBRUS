"""One source row of each controller-training dataset -> (item_id, question, answers, question_type, grader, choices).

`grader` names the rule of `core/eval/extra_scorers.grade`; "judge" rows are graded later. As in `extra_rows`, the
question holds everything the model sees besides the shared `question_suffix` prompt.
"""
from adaloop.data.extra_rows import ROWS

Record = tuple[str, str, tuple[str, ...], str, str, list[str] | None]
NUMERIC_TYPES = ("integer", "float")  # MathVista `answer_type` values graded as numbers


def _visionthink(row: dict, index: int) -> Record:
    question = row["problem"].replace("<image>", "").strip()
    return str(index), question, (str(row["solution"]),), row["data_source"], "judge", None


def _docvqa(row: dict, index: int) -> Record:
    kinds = ", ".join(row["question_types"] or [])
    return str(row["questionId"]), row["question"], tuple(row["answers"]), kinds, "anls", None


def _mathvista(row: dict, index: int) -> Record:
    # `query` is the benchmark's own prompt: hint, question, unit and lettered choices
    item_id, question, answer, kind = str(row["pid"]), row["query"], row["answer"], row["question_type"]
    if kind == "multi_choice":
        choices = list(row["choices"])
        letter = chr(65 + choices.index(answer))
        return item_id, question, (letter, answer), kind, "mc", choices
    grader = "exact_num" if row["answer_type"] in NUMERIC_TYPES else "judge"
    return item_id, question, (answer,), kind, grader, None


def _probe_row(name: str, grader: str):
    """A dataset the headroom probe already maps, under the given grader."""
    def mapper(row: dict, index: int) -> Record:
        return (*ROWS[name](row, index), grader, None)

    return mapper


TRAIN_ROWS = {
    "visionthink": _visionthink,
    "docvqa": _docvqa,
    "chartqa": _probe_row("chartqa", "relaxed"),
    "mathvista": _mathvista,
    "mmstar": _probe_row("mmstar", "mc"),
    "clevr": _probe_row("clevr", "exact"),
    "realworldqa": _probe_row("realworldqa", "mc"),  # a gold word instead of a letter is compared as text by the grader
}
# the image column, where it is not "image"
IMAGE_COLUMNS = {"visionthink": "images", "mathvista": "decoded_image"}
