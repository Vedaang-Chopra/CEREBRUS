"""Convert text-only training rows into benchmark items."""
import random
import re
from dataclasses import replace

from adaloop.schemas.items import Item


NUMBER = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|[-+]?\.\d+")


def math_short_answer(solution: str) -> str | None:
    """Extract the last boxed plain number or short string, excluding LaTeX."""
    start = solution.rfind(r"\boxed{")
    if start < 0:
        return None
    tail = solution[start + len(r"\boxed{"):]
    end = tail.find("}")
    if end < 0:
        return None
    answer = tail[:end].strip()
    if not answer or "\\" in answer or "{" in answer or "}" in answer:
        return None
    return answer if NUMBER.fullmatch(answer) or len(answer) <= 8 else None


def text_sft_item(source: str, row: dict, index: int, config_name: str = "") -> Item | None:
    """Convert one source row to an item, or return None for an unusable answer."""
    choices = None
    if source == "gsm8k":
        question = row["question"]
        answer = row["answer"].rpartition("####")[2].strip()
        if "####" not in row["answer"] or not NUMBER.fullmatch(answer):
            return None
        answers, grader = (answer,), "numeric_final"
    elif source == "arc_challenge":
        options = row["choices"]
        labels, choices = options["label"], options["text"]
        answer = str(row["answerKey"])
        if answer not in labels:
            return None
        answer = chr(65 + labels.index(answer))
        question = row["question"] + "\n" + "\n".join(
            f"({chr(65 + i)}) {text}" for i, text in enumerate(choices))
        question += "\nAnswer with the option's letter."
        answers, grader = (answer,), "mc"
    elif source == "triviaqa":
        question = row["question"]
        answers = tuple(dict.fromkeys(str(a).strip() for a in row["answer"]["aliases"] if str(a).strip()))
        if not answers:
            return None
        grader = "exact"
    elif source == "math_short":
        question = row["problem"]
        answer = math_short_answer(row["solution"])
        if answer is None:
            return None
        answers, grader = (answer,), "exact_num"
    else:
        raise ValueError(f"unknown text source {source!r}")
    item_id = str(row.get("id") or row.get("question_id") or f"{config_name}:{index}")
    return Item(item_id=item_id, benchmark=source, split="", image_id="", image=None,
                question=question, answers=answers,
                meta={"grader": grader, "choices": choices, "source_question": row.get("question", row.get("problem", ""))})


def normalize_question(question: str) -> str:
    """Normalize case and whitespace for exact question leakage checks."""
    return " ".join(question.casefold().split())


def split_sft_items(items: list[Item], count: int, seed: int, val_fraction: float,
                    by_episode: bool = False) -> dict[str, list[Item]]:
    """Select seeded items with whole groups assigned to one split and exact item counts."""
    if count < 2 or not 0 < val_fraction < 1:
        raise ValueError("split requires at least two items and a fraction strictly between 0 and 1")
    groups: dict[str, list[Item]] = {}
    for item in items:
        key = str(item.meta["episode_id"]) if by_episode else item.item_id
        groups.setdefault(key, []).append(item)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    n_val = max(1, round(count * val_fraction))
    targets = {"sft_val": n_val, "sft_train": count - n_val}
    result: dict[str, list[Item]] = {name: [] for name in targets}
    for key in keys:
        name = next((s for s in targets if len(result[s]) < targets[s]), None)
        if name is None:
            break
        remaining = targets[name] - len(result[name])
        result[name].extend(replace(item, split=name) for item in groups[key][:remaining])
    if any(len(result[name]) != target for name, target in targets.items()):
        raise ValueError(f"not enough eligible groups for split targets {targets}")
    return result
