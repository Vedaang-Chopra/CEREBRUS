"""Multi-turn GQA: `n_turns` questions on each of `n_images` images, frozen to a manifest.

The images come from the image pools behind configs/splits/mvp_gqa.json named in `multiturn.pools` (lora_train first),
never test or dev; their questions are all of the same GQA question file, not only the ids the split sampled.
"""
import random
from collections.abc import Mapping, Sequence
from functools import partial
from pathlib import Path

from datasets import load_dataset

from adaloop.data.gqa import BENCHMARK, build_gqa_splits
from adaloop.data.rows import row_image
from adaloop.data.splits import load_manifest, question_pools, save_manifest
from adaloop.schemas.items import Item

KEY = "multiturn"  # the manifest's one id list
RESERVED = ("test", "dev")


def select_conversations(pools: Mapping[str, Sequence[str]], image_of: dict[str, str], n_images: int, n_turns: int,
                         seed: int) -> list[tuple[str, list[str]]]:
    """`n_images` (pool name, `n_turns` question ids of one image), seeded.

    The pools are used in their order; a pool's images are shuffled and taken until `n_images` are reached.
    """
    chosen: list[tuple[str, list[str]]] = []
    eligible_n = {}
    rng = random.Random(seed)
    for name, pool in pools.items():
        by_image: dict[str, list[str]] = {}
        for qid in sorted(pool):
            by_image.setdefault(image_of[qid], []).append(qid)
        eligible = sorted(image for image, ids in by_image.items() if len(ids) >= n_turns)
        eligible_n[name] = len(eligible)
        rng.shuffle(eligible)
        chosen += [(name, rng.sample(by_image[image], n_turns)) for image in eligible[: n_images - len(chosen)]]
    if len(chosen) < n_images:
        raise ValueError(f"images with >= {n_turns} questions per pool: {eligible_n}, together fewer than "
                         f"multiturn.n_images = {n_images}")
    return chosen


def build_multiturn(cfg: dict, root: str | Path = ".") -> dict:
    """Create the multi-turn manifest if missing; return it.

    `splits["multiturn"]`: question ids, `n_turns` per conversation; `images` and `pools`: one entry per conversation.
    """
    settings, seed = cfg["multiturn"], cfg["splits"]["seed"]
    path = Path(root) / settings["manifest"]
    names = list(settings["pools"])
    if set(names) & set(RESERVED):
        raise ValueError(f"multiturn.pools {names} must not use the {RESERVED} images")
    wanted = {"seed": seed, "n_images": settings["n_images"], "n_turns": settings["n_turns"], "pool_order": names}
    if path.exists():
        manifest = load_manifest(path)
        have = {key: manifest[key] for key in wanted}
        if have != wanted:
            raise ValueError(f"{path} was built with {have}, the config says {wanted}")
        return manifest
    bcfg = cfg["benchmarks"][BENCHMARK]
    splits = build_gqa_splits(cfg, root)
    questions = load_dataset(bcfg["source"], bcfg["questions_config"], split=bcfg["hf_split"])
    image_of = dict(zip(questions["id"], questions["imageId"], strict=True))
    sizes = cfg["splits"]["sizes"]
    pools, _ = question_pools(questions["id"], questions["imageId"], list(sizes), cfg["splits"]["image_fracs"],
                              random.Random(seed))
    # the rebuilt pools must be the ones the split manifest was drawn from
    other = [name for name in sizes if not set(splits["splits"][name]) <= set(pools[name])]
    if other:
        raise ValueError(f"the rebuilt pools do not hold the splits {other}: other data, seed or image_fracs")
    chosen = select_conversations({name: pools[name] for name in names}, image_of, wanted["n_images"],
                                  wanted["n_turns"], seed)
    images = [image_of[ids[0]] for _, ids in chosen]
    reserved = {image for name in RESERVED for image in [*splits["images"][name], *(image_of[q] for q in pools[name])]}
    if reserved & set(images):
        raise ValueError(f"chosen images are test or dev images: {sorted(reserved & set(images))[:5]}")
    from_pool = {name: sum(pool == name for pool, _ in chosen) for name in names}
    save_manifest(path, {KEY: [q for _, ids in chosen for q in ids]},
                  {"dataset": bcfg["source"], "config": bcfg["questions_config"], **wanted, "n_from": from_pool,
                   "images": images, "pools": [pool for pool, _ in chosen]})
    print(f"{path}: {len(chosen)} images x {wanted['n_turns']} questions | images per pool {from_pool}")
    return load_manifest(path)


def load_multiturn(cfg: dict, root: str | Path = ".", limit: int | None = None) -> list[list[Item]]:
    """The first `limit` conversations: per image its questions as Items, in turn order."""
    manifest = build_multiturn(cfg, root)
    n_turns = manifest["n_turns"]
    ids = manifest["splits"][KEY]
    bcfg = cfg["benchmarks"][BENCHMARK]
    questions = load_dataset(bcfg["source"], bcfg["questions_config"], split=bcfg["hf_split"])
    images = load_dataset(bcfg["source"], bcfg["images_config"], split=bcfg["hf_split"])
    row_of_question = {qid: i for i, qid in enumerate(questions["id"])}
    row_of_image = {iid: i for i, iid in enumerate(images["id"])}
    conversations = []
    for number, start in enumerate(range(0, len(ids), n_turns)[:limit]):
        pool = manifest["pools"][number]
        rows = [questions[row_of_question[qid]] for qid in ids[start : start + n_turns]]
        image_id = rows[0]["imageId"]
        assert all(row["imageId"] == image_id for row in rows), f"manifest conversation mixes images: {image_id}"
        image = partial(row_image, images, row_of_image[image_id])()
        conversations.append([Item(item_id=row["id"], benchmark=BENCHMARK, split=pool, image_id=image_id,
                                   image=image, question=row["question"], answers=(row["answer"],),
                                   question_type=row["types"]["structural"]) for row in rows])
    return conversations
