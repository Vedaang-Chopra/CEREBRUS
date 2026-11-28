"""Cauldron variety pack (`cauldron: <subset>` sets of configs/extra_datasets.yaml): dev-only splits and loader.

One shard per subset, read with pyarrow as it is (no converted copy on disk). One item = one turn of one image row.
Rows are taken in a seeded order until the split is full, leaving out images near a GQA / TextVQA eval image or an
image of the post-training candidate store (FineVision, which holds Cauldron sources).
"""
import random
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from adaloop.data.cauldron_rows import cauldron_turn
from adaloop.data.extra import _decode, _image_id
from adaloop.data.post.images import dhash, near_eval, phash
from adaloop.data.splits import build_manifest, check_sizes, load_manifest
from adaloop.schemas.items import Item


def cauldron_table(bcfg: dict) -> pa.Table:
    """The listed parquet files of `repo` (a Hub dataset id, or a local folder in tests) as one memory-mapped table."""
    repo = bcfg["repo"]
    paths = [str(Path(repo) / name) if Path(repo).is_dir() else hf_hub_download(repo, name, repo_type="dataset")
             for name in bcfg["files"]]
    return pa.concat_tables([pq.read_table(path, columns=["images", "texts"], memory_map=True) for path in paths])


def seeded_rows(table: pa.Table, subset: str, seed: int) -> list[int]:
    """All row numbers in the order they are tried."""
    order = list(range(table.num_rows))
    random.Random(f"{seed}:{subset}").shuffle(order)
    return order


def cauldron_row(table: pa.Table, index: int) -> dict:
    """{"images": [{bytes, path}], "texts": [{user, assistant, source}]} of one row."""
    return table.slice(index, 1).to_pylist()[0]


def build_cauldron_splits(name: str, path: Path, bcfg: dict, split_cfg: dict, eval_hashes: list[tuple[int, int]],
                          post_hashes: list[tuple[int, int]], dedupe: dict) -> dict | None:
    """Create the manifest of one dev-only subset if missing; None if its file holds too few usable images."""
    subset = bcfg["cauldron"]
    if path.exists():
        manifest = load_manifest(path)
        check_sizes(manifest, split_cfg["sizes"], path)
        return manifest
    if split_cfg["sizes"].get("ctrl_train"):
        raise ValueError(f"{name}: Cauldron sets are dev-only, set ctrl_train to 0")
    wanted, seed = split_cfg["sizes"]["dev"], split_cfg["seed"]
    table = cauldron_table(bcfg)

    ### Step-1:- One-image rows with a usable turn, each image once, away from eval and post-training images
    items, seen, near, post = [], set(), [], []
    n_several = n_unusable = 0
    for index in seeded_rows(table, subset, seed):
        if len(items) == wanted:
            break
        row = cauldron_row(table, index)
        if len(row["images"]) != 1:
            n_several += 1
            continue
        # some subsets (clevr_math) hold only file paths, no image bytes: such a row cannot be used
        if cauldron_turn(subset, row["texts"], index, seed) is None or not row["images"][0].get("bytes"):
            n_unusable += 1
            continue
        image_id = _image_id(name, row, row["images"][0])
        if image_id in seen:
            continue
        seen.add(image_id)
        image = _decode(row["images"][0])
        hashes = phash(image), dhash(image)
        if near_eval(*hashes, eval_hashes, dedupe):
            near.append(image_id)
        elif near_eval(*hashes, post_hashes, dedupe):
            post.append(image_id)
        else:
            items.append((str(index), image_id))
    print(f"{name}: {table.num_rows} rows in the files | tried: {n_several} with several images, {n_unusable} without "
          f"a usable turn, {len(near)} images near GQA / TextVQA, {len(post)} near the post-training store | "
          f"{len(items)} items")

    ### Step-2:- Freeze them
    if len(items) < wanted:
        print(f"SKIPPED {name}: only {len(items)} of {wanted} items survive; no manifest written")
        return None
    meta = {"dataset": bcfg["repo"], "files": bcfg["files"], "source_split": bcfg["source_split"], "dedupe": dedupe,
            "n_eval_images": len(eval_hashes), "n_post_images": len(post_hashes),
            "s8_check": "done" if post_hashes else "pending", "dropped_near_eval": sorted(near),
            "dropped_near_post": sorted(post), "n_dropped_tall_images": 0}
    return build_manifest(path, [q for q, _ in items], [i for _, i in items], split_cfg, meta)


def load_cauldron(name: str, path: Path, bcfg: dict, split_cfg: dict, limit: int | None = None) -> list[Item]:
    """The items of a saved manifest, in manifest order (`limit`: the first N). Item ids are row numbers."""
    subset = bcfg["cauldron"]
    manifest = load_manifest(path)
    check_sizes(manifest, split_cfg["sizes"], path)
    wanted = [(split, item_id) for split in split_cfg["sizes"] for item_id in manifest["splits"][split]][:limit]
    table = cauldron_table(bcfg)
    items = []
    for split, item_id in wanted:
        row = cauldron_row(table, int(item_id))
        image_id = _image_id(name, row, row["images"][0])
        if image_id not in manifest["images"][split]:
            raise ValueError(f"{name} {item_id}: its image is not the one in {path} (the source files changed)")
        turn, (question, answers, grader, choices) = cauldron_turn(subset, row["texts"], int(item_id),
                                                                   split_cfg["seed"])
        items.append(Item(item_id=item_id, benchmark=name, split=split, image_id=image_id,
                          image=_decode(row["images"][0]), question=question, answers=answers,
                          question_type=f"turn{turn}", meta={"grader": grader, "choices": choices}))
    return items
