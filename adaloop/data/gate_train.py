"""Items of the gate's training data (configs/gate_train.yaml) for sources without a ready ctrl_train split.

None of these sources has a train split in the repo its loader reads: the items are further rows of the same files as
the dev / probe items, on other images. "Close" means within the pHash / dHash limits of the eval-image check.
"""
import random
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path

import datasets

from adaloop.data.agentic import load_androidcontrol
from adaloop.data.extra import _decode, _image_id, _raw, _source
from adaloop.data.extra_train import _table
from adaloop.data.extra_train_rows import IMAGE_COLUMNS, TRAIN_ROWS
from adaloop.data.multiimage import BENCHMARK, multiimage_question
from adaloop.data.post.images import dhash, near_eval, phash
from adaloop.data.splits import load_manifest
from adaloop.schemas.items import Item


def _hashes(image) -> tuple[int, int]:
    return phash(image), dhash(image)


def new_extra_items(cfg: dict, name: str, split: str, n: int, eval_hashes: list[tuple[int, int]], dedupe: Mapping,
                    root: str | Path) -> list[Item]:
    """Up to `n` seeded questions of a dev-only set whose image is not a dev image and not close to one or to an eval
    image."""
    bcfg = cfg["extra_benchmarks"]["sets"][name]
    dev_ids = set(load_manifest(Path(root) / bcfg["manifest"])["images"]["dev"])
    column = IMAGE_COLUMNS.get(name, "image")
    data = _raw(_table(bcfg), column)

    ### Step-1:- Every question with its image id; each image is hashed once
    records, hashes = {}, {}
    for index, row in enumerate(data):
        image_id = _image_id(name, row, row[column])
        if image_id not in hashes:
            hashes[image_id] = _hashes(_decode(row[column]))
        record = TRAIN_ROWS[name](row, index)
        records[record[0]] = (index, image_id, record)
    if dev_ids - set(hashes):
        raise ValueError(f"{name}: {len(dev_ids - set(hashes))} dev images are not in the files (the source changed)")

    ### Step-2:- Leave out dev images, their near copies and near copies of eval images
    dev_hashes = [hashes[i] for i in dev_ids]
    free = {i for i, (p, d) in hashes.items() if i not in dev_ids
            and not near_eval(p, d, dev_hashes, dedupe) and not near_eval(p, d, eval_hashes, dedupe)}
    eligible = sorted(item_id for item_id, (_, image_id, _) in records.items() if image_id in free)
    seed = f"{cfg['splits']['seed']}:gate:{name}"
    chosen = random.Random(seed).sample(eligible, min(n, len(eligible)))
    print(f"{name}: {len(records)} questions on {len(hashes)} images | {len(dev_ids)} dev images, {len(free)} images "
          f"free | {len(eligible)} questions eligible, {len(chosen)} taken")

    items = []
    for item_id in chosen:
        index, image_id, (_, question, answers, question_type, grader, choices) = records[item_id]
        items.append(Item(item_id=item_id, benchmark=name, split=split, image_id=image_id,
                          image=_decode(data[index][column]), question=question, answers=answers,
                          question_type=question_type, meta={"grader": grader, "choices": choices}))
    return items


def new_muirbench_items(cfg: dict, split: str, n: int, eval_hashes: list[tuple[int, int]], dedupe: Mapping) -> list[Item]:
    """Up to `n` MuirBench questions after the probe's, in the probe's seeded order, sharing no image with the probe.

    `cfg` is configs/multiimage.yaml. The first `multiimage.n_items` rows that pass the eval check are the probe's, as
    `load_multiimage` takes them.
    """
    settings = cfg["multiimage"]
    data = _source(settings).cast_column("image_list", datasets.Sequence(datasets.Image(decode=False)))
    counts = [len(row["image_list"]) for row in data.select_columns(["image_list"])]
    ids = data["idx"]
    low, high = settings["min_images"], settings["max_images"]
    eligible = sorted((str(ids[i]), i) for i, number in enumerate(counts) if low <= number <= high)
    random.Random(cfg["splits"]["seed"]).shuffle(eligible)

    items, probe, probe_hashes, n_near, n_probe = [], 0, [], 0, 0
    for item_id, index in eligible:
        if len(items) == n:
            break
        row = data[index]
        images = [_decode(value) for value in row["image_list"]]
        hashes = [_hashes(image) for image in images]
        if any(near_eval(p, d, eval_hashes, dedupe) for p, d in hashes):
            n_near += 1
            continue
        if probe < settings["n_items"]:  # a probe question: only its images are kept
            probe += 1
            probe_hashes += hashes
            continue
        if any(near_eval(p, d, probe_hashes, dedupe) for p, d in hashes):
            n_probe += 1
            continue
        options = list(row["options"])
        items.append(Item(
            item_id=item_id, benchmark=BENCHMARK, split=split, image_id=item_id, image=images[0],
            question=multiimage_question(row["question"], options, settings["post_prompt"]),
            answers=(row["answer"],), question_type=row["task"],
            meta={"images": images, "choices": options, "grader": "mc"}))
    print(f"{BENCHMARK}: {len(eligible)} questions with {low}..{high} images | {probe} probe, {n_near} near an eval "
          f"image, {n_probe} sharing a probe image | {len(items)} taken")
    return items


def new_androidcontrol_steps(cfg: dict, split: str, n: int, n_episodes: int, eval_hashes: list[tuple[int, int]],
                             dedupe: Mapping) -> tuple[list[list[Item]], list[str]]:
    """(episodes after the probe's, ids of up to `n` of their steps whose screenshot is not close to a probe one).

    `cfg` is configs/agentic_androidcontrol.yaml. Whole episodes are returned, for the gold history of each step.
    """
    n_probe = cfg["agentic"]["n_items"]
    episodes = load_androidcontrol(cfg, eval_hashes, dedupe, n_probe + n_episodes)
    probe_hashes = [_hashes(item.image) for episode in episodes[:n_probe] for item in episode]
    further = [[replace(item, split=split) for item in episode] for episode in episodes[n_probe:]]
    chosen, dropped = [], 0
    for item in (item for episode in further for item in episode):
        if len(chosen) == n:
            break
        if near_eval(*_hashes(item.image), probe_hashes, dedupe):
            dropped += 1
            continue
        chosen.append(item.item_id)
    print(f"androidcontrol: {len(further)} episodes after the probe's | {dropped} steps close to a probe screenshot | "
          f"{len(chosen)} steps taken")
    return further, chosen
