"""Multi-image probe questions: a seeded sample, held in memory as Items.

MuirBench: `image_list` holds a question's images; "<image>" markers in the question and options say where each one
belongs. Cauldron sets (`multiimage.cauldron`): no markers, so all images come before the text.
"""
import random
from collections.abc import Mapping

import datasets

from adaloop.data.cauldron import cauldron_row, cauldron_table, seeded_rows
from adaloop.data.cauldron_rows import cauldron_turn
from adaloop.data.extra import _decode, _source
from adaloop.data.post.images import dhash, near_eval, phash
from adaloop.schemas.items import Item

BENCHMARK = "muirbench"


def multiimage_question(question: str, options: list[str], post_prompt: str) -> str:
    """Question, one "X. option" line per option, then `post_prompt` (lmms-eval's layout); markers stay in place."""
    lines = [f"{chr(65 + i)}. {option}" for i, option in enumerate(options)]
    return "\n".join([question, *lines]) + post_prompt


def _load_cauldron_multiimage(cfg: dict, eval_hashes: list[tuple[int, int]], dedupe: Mapping) -> list[Item]:
    """`multiimage.n_items` rows of one Cauldron subset with min_images..max_images images, one turn each."""
    settings, seed = cfg["multiimage"], cfg["splits"]["seed"]
    subset, name = settings["cauldron"], f"cauldron_{settings['cauldron']}"
    low, high = settings["min_images"], settings["max_images"]
    table = cauldron_table(settings)
    items, n_near = [], 0
    for index in seeded_rows(table, subset, seed):
        if len(items) == settings["n_items"]:
            break
        row = cauldron_row(table, index)
        turn = cauldron_turn(subset, row["texts"], index, seed) if low <= len(row["images"]) <= high else None
        if turn is None:
            continue
        images = [_decode(value) for value in row["images"]]
        if any(near_eval(phash(image), dhash(image), eval_hashes, dedupe) for image in images):
            n_near += 1
            continue
        number, (question, answers, grader, choices) = turn
        items.append(Item(
            item_id=str(index), benchmark=name, split="probe", image_id=str(index), image=images[0],
            question=question, answers=answers, question_type=f"turn{number}",
            meta={"images": images, "choices": choices, "grader": grader}))
    print(f"{name}: {table.num_rows} rows in the files | {len(items)} taken with {low}..{high} images, {n_near} "
          "skipped as near a GQA / TextVQA or post-training store image")
    if len(items) < settings["n_items"]:
        raise ValueError(f"{name}: only {len(items)} of {settings['n_items']} items survive")
    return items


def load_multiimage(cfg: dict, eval_hashes: list[tuple[int, int]], dedupe: Mapping) -> list[Item]:
    """`multiimage.n_items` questions: eligible rows in a seeded order, skipping those with an image near an eval image.

    `Item.image` is the first image; `Item.meta` holds `images` (all, in order) and `choices`.
    With `multiimage.cauldron` set, the items come from that Cauldron subset instead; `eval_hashes` then also holds
    the images to keep apart from (the post-training store).
    """
    settings = cfg["multiimage"]
    if "cauldron" in settings:
        return _load_cauldron_multiimage(cfg, eval_hashes, dedupe)
    data = _source(settings)
    data = data.cast_column("image_list", datasets.Sequence(datasets.Image(decode=False)))  # decode only what is used
    counts = [len(row["image_list"]) for row in data.select_columns(["image_list"])]
    ids = data["idx"]
    low, high = settings["min_images"], settings["max_images"]
    eligible = sorted((str(ids[i]), i) for i, n in enumerate(counts) if low <= n <= high)
    random.Random(cfg["splits"]["seed"]).shuffle(eligible)

    items, n_near = [], 0
    for item_id, index in eligible:
        if len(items) == settings["n_items"]:
            break
        row = data[index]
        images = [_decode(value) for value in row["image_list"]]
        if any(near_eval(phash(image), dhash(image), eval_hashes, dedupe) for image in images):
            n_near += 1
            continue
        options = list(row["options"])
        items.append(Item(
            item_id=item_id, benchmark=BENCHMARK, split="probe", image_id=item_id, image=images[0],
            question=multiimage_question(row["question"], options, settings["post_prompt"]),
            answers=(row["answer"],), question_type=row["task"], meta={"images": images, "choices": options}))
    print(f"{BENCHMARK}: {len(counts)} questions in the files, {len(eligible)} with {low}..{high} images | "
          f"{len(items)} taken, {n_near} skipped as near a GQA / TextVQA image")
    if len(items) < settings["n_items"]:
        raise ValueError(f"only {len(items)} of {settings['n_items']} items: add shards to multiimage.files")
    return items
