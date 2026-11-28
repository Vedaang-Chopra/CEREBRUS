"""Which generated tokens of an answer carry the pointing numbers or the answer, and which decode steps to keep."""
import re
from collections.abc import Callable, Sequence

from adaloop.core.eval.actions import NUMBER

NUMBER_ROLES = ("x", "y", "x2", "y2")  # a four-number reply is a box (the grader takes its centre)


def token_texts(decode: Callable, token_ids: Sequence[int]) -> list[str]:
    """The text each generated token adds (`decode`: the tokenizer's, special tokens kept)."""
    texts, before = [], ""
    for n in range(1, len(token_ids) + 1):
        now = decode(list(token_ids[:n]), skip_special_tokens=False)
        texts.append(now[len(before):])
        before = now
    return texts


def target_tokens(texts: Sequence[str], pointing: bool) -> dict[int, str]:
    """{token index: role}: for a pointing answer the tokens of its numbers ("x", "y"), else the first answer token
    ("answer": the first one with a letter or digit). A pointing reply without numbers falls back to "answer".
    Tokens from the first special token on are not looked at.
    """
    stop = next((i for i, text in enumerate(texts) if "<|" in text), len(texts))
    if pointing:
        spans, at = [], 0
        for text in texts[:stop]:
            spans.append((at, at + len(text)))
            at += len(text)
        found = {}
        for role, match in zip(NUMBER_ROLES, NUMBER.finditer("".join(texts[:stop]))):
            for i, (start, end) in enumerate(spans):
                if start < match.end() and end > match.start():
                    found.setdefault(i, role)
        if found:
            return found
    return next(({i: "answer"} for i in range(stop) if re.search(r"[^\W_]", texts[i])), {})


def kept_steps(targets: dict[int, str], n_tokens: int) -> list[int]:
    """Decode steps to keep. Step 0 is the prompt forward (its last position predicts token 0); step s >= 1 reads token
    s - 1 and predicts token s. For each target token: the step that predicts it and the step that reads it back."""
    steps = {0}
    for i in targets:
        steps.add(i)
        if i + 1 < n_tokens:
            steps.add(i + 1)
    return sorted(steps)
