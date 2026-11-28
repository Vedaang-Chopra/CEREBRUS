"""One source row of each controller-training dataset -> (item_id, question, answers, question_type, grader, choices).

`grader` names the rule of `core/eval/extra_scorers.grade`; "judge" rows are graded later. As in `extra_rows`, the
question holds everything the model sees besides the shared `question_suffix` prompt.
"""
import ast

from adaloop.data.extra_rows import LETTER_REQUEST, ROWS, _options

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


def _mathvision(row: dict, index: int) -> Record:
    question = row["question"].replace("<image1>", "").strip()
    options, answer, kind = list(row["options"] or []), row["answer"].strip(), row["subject"]
    if not options:
        return str(row["id"]), question, (answer,), kind, "exact_num", None
    letters = [chr(65 + n) for n in range(len(options))]
    if options != letters:  # else the lettered options are drawn in the image
        question += _options(options)
    answers = (answer, options[letters.index(answer)]) if answer in letters else (answer,)
    return str(row["id"]), question + LETTER_REQUEST, answers, kind, "mc", options


def _mmmu_pro(row: dict, index: int) -> Record:
    options = [str(option) for option in ast.literal_eval(row["options"])]
    gold = row["answer"].strip()
    question = row["question"] + _options(options) + LETTER_REQUEST
    return row["id"], question, (gold, options[ord(gold) - 65]), row["subject"], "mc", options


def _pope(row: dict, index: int) -> Record:
    return str(row["id"]), row["question"], (row["answer"],), row["category"], "yesno", None


def _ocrbench(row: dict, index: int) -> Record:
    # the official eval treats the formula set (HME100k) differently: case kept, spaces ignored
    grader = "ocr_math" if row["dataset"] == "HME100k" else "ocr"
    return str(index), row["question"], tuple(row["answer"]), row["question_type"], grader, None


# The model card and chat template give no point format, so the question states one; `grade("point", ...)` reads it.
POINT_REQUEST = ("This is a screenshot. Task: {}\nWhich point should be clicked? Answer with the point only, as (x, y) "
                 "with integers from 0 to 1000: x from the left edge to the right edge of the image, y from the top "
                 "edge to the bottom edge.")


def _screenspot(row: dict, index: int) -> Record:
    box = tuple(str(value) for value in row["bbox"])  # fractions of width / height: x1, y1, x2, y2
    return str(index), POINT_REQUEST.format(row["instruction"]), box, row["data_type"], "point", None


def _babyvision(row: dict, index: int) -> Record:
    item_id, question, kind = f"{row['taskId']}_{index}", row["question"], row["subtype"]
    if row["ansType"] != "choice":
        return item_id, question, (str(row["blankAns"]),), kind, "judge", None
    options = [str(option) for option in row["options"]]
    gold = int(row["choiceAns"])  # index into `options`, from 0
    if options != [chr(65 + n) for n in range(len(options))]:  # else the lettered options are drawn in the image
        question += _options(options)
    return item_id, question + LETTER_REQUEST, (chr(65 + gold), options[gold]), kind, "mc", options


def _one_image(row: dict) -> bool:
    """MMMU-Pro: only `image_1` is set."""
    return row.get("image_1") is not None and all(row.get(f"image_{n}") is None for n in range(2, 8))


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
    "mathvision": _mathvision,
    "mmmu_pro": _mmmu_pro,
    "pope": _pope,
    "ocrbench": _ocrbench,
    "screenspot": _screenspot,
    "babyvision": _babyvision,
}
# source rows a dataset can use (default: all)
KEEP = {"mmmu_pro": _one_image}
# the image column, where it is not "image"
IMAGE_COLUMNS = {"visionthink": "images", "mathvista": "decoded_image", "mathvision": "decoded_image",
                 "mmmu_pro": "image_1"}
