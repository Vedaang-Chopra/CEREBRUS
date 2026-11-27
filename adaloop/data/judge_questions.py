"""Question texts of result rows, which hold the item id but not the question."""
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from adaloop.data.gqa import load_gqa
from adaloop.data.textvqa import load_textvqa

Loaders = Mapping[str, Callable[[dict, str, Path], list]]  # benchmark -> (cfg, split, root) -> Items

# lazy: no image is decoded
LOADERS: Loaders = {"gqa": lambda cfg, split, root: load_gqa(cfg, split, root=root, lazy=True),
                    "textvqa": lambda cfg, split, root: load_textvqa(cfg, split, root=root, lazy=True)}


def row_questions(rows: Sequence[Mapping], cfg: dict, root: str | Path, loaders: Loaders | None = None) -> dict:
    """(benchmark, item_id) -> question for every row: the row's own `question`, else from the items of its split.

    `loaders` adds benchmarks to GQA and TextVQA. The test split is refused.
    """
    loaders = {**LOADERS, **(loaders or {})}
    questions = {(row["benchmark"], str(row["item_id"])): row["question"] for row in rows if row.get("question")}
    wanted = {(row["benchmark"], row["split"]) for row in rows
              if (row["benchmark"], str(row["item_id"])) not in questions}
    for benchmark, split in sorted(wanted):
        if split == "test":
            raise ValueError("the test split is sealed until stage S12")
        if benchmark not in loaders:
            raise ValueError(f"no question loader for benchmark {benchmark!r}; known: {sorted(loaders)}")
        for item in loaders[benchmark](cfg, split, root):
            questions[(benchmark, item.item_id)] = item.question
    missing = [key for key in ((row["benchmark"], str(row["item_id"])) for row in rows) if key not in questions]
    if missing:
        raise ValueError(f"{len(missing)} rows have no question, e.g. {missing[:3]}")
    return questions
