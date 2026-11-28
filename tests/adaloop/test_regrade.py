"""`relaxed_clean` and `correct_clean`, on strings the ChartQA grid rows contain."""
import pandas as pd
import pytest

from adaloop.core.eval.extra_scorers import grade
from adaloop.core.eval.regrade import add_correct_clean


@pytest.mark.parametrize("pred, gold", [
    ("61.2%", "61.2"),
    ("456.4 billion U.S. dollars", "456.4"),
    ("1 198.22 million U.S. dollars", "1198.22"),
    ("1,198.22 million U.S. dollars", "1198.22"),
    ("16 166 million VND", "16166"),
    ("212.63 billion yuan", "212.92"),
    ("140 dollars per carat", "140"),
    ("United Kingdom, Cape Verde", "[United Kingdom, Cape Verde]"),
])
def test_format_only_misses_are_accepted(pred, gold):
    assert grade("relaxed_clean", pred, [gold]) == 1.0


@pytest.mark.parametrize("pred, gold", [
    ("667 million U.S. dollars", "1115.7"),
    ("47 151", "233851"),
    ("25 1782", "233851"),
    ("16 166 million VND", "16.166"),  # off by 1000
    ("3.6 billion", "3600"),
    ("3.6 billion", "3600000000"),  # never rescaled
    ("3.6 million", "3.6 billion"),
    ("-3.4%", "3.4"),
    ("0 t, Verde, 2004", "[United Kingdom, Cape Verde]"),
    ("Cape Verde, United Kingdom", "[United Kingdom, Cape Verde]"),
    ("3.6 or 5", "3.6"),
    ("5 points", "5 star"),
    ("just the right amount", "Just the right number"),
])
def test_wrong_answers_stay_wrong(pred, gold):
    assert grade("relaxed_clean", pred, [gold]) == 0.0


def test_relaxed_is_unchanged_and_other_rows_keep_correct():
    assert grade("relaxed", "61.2%", ["61.2"]) == 0.0
    table = pd.DataFrame({"pred": ["61.2%", "61.2%"], "answers": [["61.2"], ["61.2"]],
                          "grader": ["relaxed", "exact"], "correct": [0.0, 0.0]})
    out = add_correct_clean(table)
    assert out["correct_clean"].tolist() == [1.0, 0.0]
    assert out["correct"].tolist() == [0.0, 0.0] and "correct_clean" not in table
