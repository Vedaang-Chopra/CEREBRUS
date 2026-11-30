"""Extra controller-training datasets (`cfg["extra_benchmarks"]`, configs/extra_datasets.yaml): splits and loader.

Like the headroom probe (`data/extra.py`, whose helpers are reused): only the listed files are downloaded, images near
a GQA or TextVQA eval image (pHash / dHash) are left out, and `ctrl_train` and `dev` share no image.
"""
from pathlib import Path

import datasets
from huggingface_hub import hf_hub_download

from adaloop.data.cauldron import build_cauldron_splits, cauldron_row, cauldron_table, load_cauldron, seeded_rows
from adaloop.data.cauldron_rows import cauldron_turn
from adaloop.data.extra import _decode, _image_id, _raw, _source
from adaloop.data.extra_train_rows import IMAGE_COLUMNS, KEEP, TRAIN_ROWS
from adaloop.data.post.images import dhash, near_eval, phash
from adaloop.data.splits import build_manifest, check_sizes, grow_dev_manifest, load_manifest
from adaloop.schemas.items import Item


def _table(bcfg: dict) -> datasets.Dataset:
    """The listed files as one table. Arrow shards are memory-mapped as they are (no converted copy on disk)."""
    if not all(name.endswith(".arrow") for name in bcfg["files"]):
        return _source(bcfg)
    repo = bcfg["repo"]
    paths = [str(Path(repo) / name) if Path(repo).is_dir() else hf_hub_download(repo, name, repo_type="dataset")
             for name in bcfg["files"]]
    return datasets.concatenate_datasets([datasets.Dataset.from_file(path) for path in paths])


def _split_cfg(cfg: dict, name: str) -> dict:
    extra = cfg["extra_benchmarks"]
    bcfg = extra["sets"][name]
    sizes = bcfg.get("sizes", extra["sizes"])
    if name in extra.get("grow_dev", {}):
        sizes = {**sizes, "dev": extra["grow_dev"][name]}
    return {"seed": cfg["splits"]["seed"], "sizes": sizes,
            "image_fracs": bcfg.get("image_fracs", extra["image_fracs"])}


def _check_extra_sizes(cfg: dict, name: str, manifest: dict, path: str | Path) -> None:
    """Check fixed split sizes while allowing a recorded dev-pool shortfall or legacy size."""
    split_cfg = _split_cfg(cfg, name)
    sizes = {**split_cfg["sizes"], "dev": None}
    check_sizes(manifest, sizes, path)
    target = split_cfg["sizes"]["dev"]
    allowed = {target}
    if "grown_from" in manifest:
        allowed.add(max(0, target - manifest.get("grow_shortfall", 0)))
    else:
        old_sizes = cfg["extra_benchmarks"]["sets"][name].get(
            "sizes", cfg["extra_benchmarks"]["sizes"])
        allowed.add(old_sizes["dev"])
    actual = len(manifest["splits"]["dev"])
    if actual not in allowed:
        raise ValueError(f"split manifest {path} has {actual} dev items; expected one of {sorted(allowed)}")


def _grow_cauldron(name: str, path: Path, bcfg: dict, split_cfg: dict, eval_hashes: list[tuple[int, int]],
                   post_hashes: list[tuple[int, int]] | None, dedupe: dict) -> dict:
    """Extend an existing Cauldron dev manifest from unused, deduplicated one-image rows."""
    old = load_manifest(path)
    table, subset, eligible = cauldron_table(bcfg), bcfg["cauldron"], set()
    question_ids, image_ids, seen = [], [], set()
    used = {image for values in old["images"].values() for image in values}
    for index in seeded_rows(table, subset, split_cfg["seed"]):
        row = cauldron_row(table, index)
        if len(row["images"]) != 1 or not row["images"][0].get("bytes"):
            continue
        if cauldron_turn(subset, row["texts"], index, split_cfg["seed"]) is None:
            continue
        image_id = _image_id(name, row, row["images"][0])
        if image_id in seen:
            continue
        seen.add(image_id)
        question_id = str(index)
        question_ids.append(question_id)
        image_ids.append(image_id)
        if image_id in used:
            continue
        image = _decode(row["images"][0])
        if near_eval(phash(image), dhash(image), eval_hashes, dedupe):
            continue
        if post_hashes and near_eval(phash(image), dhash(image), post_hashes, dedupe):
            continue
        eligible.add(question_id)
    manifest = grow_dev_manifest(path, question_ids, image_ids, split_cfg["sizes"]["dev"],
                                 split_cfg["seed"], eligible, bcfg["files"],
                                 {"items_per_image": {image: 1 for image in image_ids},
                                  "s8_check": "done" if post_hashes else "pending",
                                  "n_post_images": len(post_hashes or [])})
    return manifest


def build_extra_train_splits(cfg: dict, name: str, eval_hashes: list[tuple[int, int]], dedupe: dict,
                             root: str | Path = ".", post_hashes: list[tuple[int, int]] | None = None,
                             grow: bool = False) -> dict | None:
    """Create the manifest of one dataset if missing (else check its sizes); return it.

    `eval_hashes` are (pHash, dHash) of the eval images, `dedupe` the two distance limits. Cauldron sets also need
    `post_hashes` (the post-training store's images) and give None when too few items survive.
    """
    bcfg = cfg["extra_benchmarks"]["sets"][name]
    path, split_cfg = Path(root) / bcfg["manifest"], _split_cfg(cfg, name)

    if "cauldron" in bcfg:
        if post_hashes is None:
            if cfg["extra_benchmarks"].get("post_store_missing", "error") != "pending":
                raise ValueError(f"{name}: needs `post_hashes` (api.post_store_hashes)")
        if grow and path.exists():
            return _grow_cauldron(name, path, bcfg, split_cfg, eval_hashes, post_hashes, dedupe)
        if path.exists() and not grow:
            manifest = load_manifest(path)
            _check_extra_sizes(cfg, name, manifest, path)
            return manifest
        post_hashes = post_hashes or []
        return build_cauldron_splits(name, path, bcfg, split_cfg, eval_hashes, post_hashes, dedupe)
    old = load_manifest(path) if path.exists() else None
    if path.exists():
        manifest = load_manifest(path)
        if not grow:
            _check_extra_sizes(cfg, name, manifest, path)
            return manifest
    column = IMAGE_COLUMNS.get(name, "image")
    data = _raw(_table(bcfg), column)

    ### Step-1:- Question and image ids; each image is checked once (height limit, then closeness to an eval image)
    max_height = bcfg.get("max_height")
    question_ids, image_ids, why = [], [], {}
    keep, n_unusable = KEEP.get(name), 0
    for index, row in enumerate(data):
        if keep and not keep(row):
            n_unusable += 1
            continue
        image_id = _image_id(name, row, row[column])
        if image_id not in why:
            image = _decode(row[column])
            if max_height and image.height > max_height:
                why[image_id] = "tall"
            else:
                why[image_id] = "near_eval" if near_eval(phash(image), dhash(image), eval_hashes, dedupe) else None
        question_ids.append(TRAIN_ROWS[name](row, index)[0])
        image_ids.append(image_id)
    if len(set(question_ids)) != len(question_ids):
        raise ValueError(f"{name}: item ids are not unique")

    ### Step-2:- Split what is left
    near = sorted(image_id for image_id, reason in why.items() if reason == "near_eval")
    tall = sum(reason == "tall" for reason in why.values())
    kept = [(q, i) for q, i in zip(question_ids, image_ids) if why[i] is None]
    n_near = sum(why[i] == "near_eval" for i in image_ids)
    if keep:
        print(f"{name}: {n_unusable} source rows not usable (several images)")
    print(f"{name}: {len(question_ids)} questions, {len(why)} images | {tall} images over the height limit | "
          f"{len(near)} images ({n_near} questions) near a GQA / TextVQA image | {len(kept)} questions left")
    meta = {"dataset": bcfg["repo"], "files": bcfg["files"], "source_split": bcfg["source_split"], "dedupe": dedupe,
            "n_eval_images": len(eval_hashes), "dropped_near_eval": near, "n_dropped_tall_images": tall}
    if old is not None:
        per_image: dict[str, int] = {}
        for _, image_id in kept:
            per_image[image_id] = per_image.get(image_id, 0) + 1
        return grow_dev_manifest(path, [q for q, _ in kept], [i for _, i in kept],
                                 split_cfg["sizes"]["dev"], split_cfg["seed"],
                                 {q for q, _ in kept}, bcfg["files"], {"items_per_image": per_image})
    return build_manifest(path, [q for q, _ in kept], [i for _, i in kept], split_cfg, meta)


def load_extra_train(cfg: dict, name: str, limit: int | None = None, root: str | Path = ".") -> list[Item]:
    """The questions of one dataset as Items, `ctrl_train` then `dev` in manifest order (`limit`: the first N).

    `Item.meta` holds `grader` and `choices`.
    """
    bcfg = cfg["extra_benchmarks"]["sets"][name]
    path = Path(root) / bcfg["manifest"]
    if not path.exists():
        raise ValueError(f"no split manifest {path}: run `python scripts/mvp.py extra-splits --datasets {name}`")
    split_cfg = _split_cfg(cfg, name)
    if "cauldron" in bcfg:
        manifest = load_manifest(path)
        _check_extra_sizes(cfg, name, manifest, path)
        load_cfg = {**split_cfg, "sizes": {**split_cfg["sizes"], "dev": None}}
        return load_cauldron(name, path, bcfg, load_cfg, limit)
    manifest = load_manifest(path)
    _check_extra_sizes(cfg, name, manifest, path)
    wanted = [(split, item_id) for split in split_cfg["sizes"] for item_id in manifest["splits"][split]][:limit]
    column = IMAGE_COLUMNS.get(name, "image")
    data = _raw(_table(bcfg), column)
    records = {record[0]: (index, record) for index, record in
               ((index, TRAIN_ROWS[name](row, index)) for index, row in enumerate(data.remove_columns(column)))}

    items, images = [], {split: set(ids) for split, ids in manifest["images"].items()}
    for split, item_id in wanted:
        index, (_, question, answers, question_type, grader, choices) = records[item_id]
        row = data[index]
        image_id = _image_id(name, row, row[column])
        if image_id not in images[split]:
            raise ValueError(f"{name} {item_id}: its image is not the one in {path} (the source files changed)")
        items.append(Item(item_id=item_id, benchmark=name, split=split, image_id=image_id,
                          image=_decode(row[column]), question=question, answers=answers,
                          question_type=question_type, meta={"grader": grader, "choices": choices}))
    return items
