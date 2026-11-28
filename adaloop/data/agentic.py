"""Samples of the offline agentic tasks (`cfg["agentic"]`), downloading only the files they use.

`repo` is a Hub dataset id, or a local folder in tests. Images near a GQA / TextVQA eval image (pHash / dHash) are
skipped and the next one in the seeded order is taken. The first n of the order are the same for every n.
"""
import json
import random
import re
from collections.abc import Mapping
from functools import partial
from pathlib import Path

from huggingface_hub import hf_hub_download
from PIL import Image

from adaloop.data.post.images import dhash, near_eval, phash
from adaloop.schemas.items import Item, LazyItem

SPLIT = "probe"
OPTION = re.compile(r"^\(([A-Z])\) (.*)$", re.MULTILINE)
CHOICE_SUFFIX = "\nAnswer with the option's letter from the given choices directly."


def _fetch(repo: str, name: str, fetched: dict[str, int]) -> Path:
    """The local path of one file of the dataset, its size noted in `fetched`."""
    path = Path(repo) / name if Path(repo).is_dir() else Path(hf_hub_download(repo, name, repo_type="dataset"))
    fetched[name] = path.stat().st_size
    return path


def _open(path: Path) -> Image.Image:
    """RGB pixels as stored (no EXIF rotation: the recorded boxes are in stored pixels)."""
    with Image.open(path) as image:
        return image.convert("RGB")


def _near(path: Path, eval_hashes: list[tuple[int, int]], dedupe: Mapping) -> tuple[bool, tuple[int, int]]:
    image = _open(path)
    return near_eval(phash(image), dhash(image), eval_hashes, dedupe), image.size


def _report(name: str, taken: int, wanted: int, unit: str, n_near: int, fetched: dict[str, int]) -> None:
    print(f"{name}: {taken} {unit} taken, {n_near} skipped as near a GQA / TextVQA image | {len(fetched)} files, "
          f"{sum(fetched.values()) / 1e6:.1f} MB (downloaded once, then read from the Hugging Face cache)")
    if taken < wanted:
        raise ValueError(f"{name}: only {taken} of {wanted} {unit} survive")


def load_androidcontrol(cfg: dict, eval_hashes: list[tuple[int, int]], dedupe: Mapping,
                        n: int | None = None) -> list[list[Item]]:
    """`n` (default `agentic.n_items`) seeded episodes, each a list of its steps as Items in step order.

    `Item.question` is the episode goal (the per-step `instruction` is never read). `meta`: episode_id, step (1-based),
    action (recorded, pixels), size (screenshot_width, screenshot_height), box (target box as fractions, or None).
    """
    settings = cfg["agentic"]
    repo, wanted = settings["repo"], settings["n_items"] if n is None else n
    fetched: dict[str, int] = {}
    episodes: dict[int, list[dict]] = {}
    with open(_fetch(repo, "steps.jsonl", fetched)) as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                episodes.setdefault(row["episode_id"], []).append(row)
    order = sorted(episodes)
    random.Random(cfg["splits"]["seed"]).shuffle(order)

    taken, n_near, n_resized = [], 0, 0
    for episode_id in order:
        if len(taken) == wanted:
            break
        steps = sorted(episodes[episode_id], key=lambda row: row["step_idx"])
        if [row["step_idx"] for row in steps] != list(range(len(steps))):
            raise ValueError(f"episode {episode_id}: steps are not 0..{len(steps) - 1}, no gold history")
        paths = [_fetch(repo, row["screenshot"], fetched) for row in steps]
        seen = [_near(path, eval_hashes, dedupe) for path in paths]
        if any(near for near, _ in seen):
            n_near += 1
            continue
        items = []
        for row, path, (_, size) in zip(steps, paths, seen):
            width, height = row["screenshot_width"], row["screenshot_height"]
            n_resized += size != (width, height)
            bbox = (row["grounding"] or {}).get("target_bbox")
            box = None if not bbox else [bbox[0] / width, bbox[1] / height, bbox[2] / width, bbox[3] / height]
            items.append(LazyItem(
                item_id=f"{episode_id}_{row['step_idx']}", benchmark="androidcontrol", split=SPLIT,
                image_id=str(episode_id), image=partial(_open, path), question=row["goal"],
                answers=(row["action"]["action_type"],), question_type=row["action"]["action_type"],
                meta={"episode_id": str(episode_id), "step": row["step_idx"] + 1, "action": row["action"],
                      "size": (width, height), "box": box}))
        taken.append(items)
    if n_resized:
        print(f"WARNING: {n_resized} screenshots differ in size from screenshot_width / height")
    _report("androidcontrol", len(taken), wanted, "episodes", n_near, fetched)
    return taken


def load_vstar(cfg: dict, eval_hashes: list[tuple[int, int]], dedupe: Mapping, n: int | None = None) -> list[Item]:
    """`n` (default `agentic.n_items`) seeded V* questions.

    `Item.question` holds the question and its "(A) ..." lines; `meta`: choices, boxes (x, y, w, h pixels), size.
    """
    settings = cfg["agentic"]
    repo, wanted = settings["repo"], settings["n_items"] if n is None else n
    fetched: dict[str, int] = {}
    with open(_fetch(repo, "test_questions.jsonl", fetched)) as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    rows.sort(key=lambda row: int(row["question_id"]))
    random.Random(cfg["splits"]["seed"]).shuffle(rows)

    items, n_near = [], 0
    for row in rows:
        if len(items) == wanted:
            break
        path = _fetch(repo, row["image"], fetched)
        near, size = _near(path, eval_hashes, dedupe)
        if near:
            n_near += 1
            continue
        boxes = json.loads(_fetch(repo, str(Path(row["image"]).with_suffix(".json")), fetched).read_text())["bbox"]
        question = row["text"].removesuffix(CHOICE_SUFFIX)
        items.append(LazyItem(
            item_id=str(row["question_id"]), benchmark="vstar", split=SPLIT, image_id=row["image"],
            image=partial(_open, path), question=question, answers=(row["label"],), question_type=row["category"],
            meta={"choices": [text for _, text in OPTION.findall(question)], "boxes": boxes, "size": size}))
    _report("vstar", len(items), wanted, "questions", n_near, fetched)
    return items
