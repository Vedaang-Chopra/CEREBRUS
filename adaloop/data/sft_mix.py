"""Build and load the seeded depth-SFT mixture."""
import json
import random
from collections import Counter
from functools import partial
from pathlib import Path

from adaloop.core.eval.actions import format_action
from adaloop.core.eval.targets import best_target
from adaloop.data.agentic import _open
from adaloop.data.extra import _decode, _image_id, _raw
from adaloop.data.extra_train import _table, load_extra_train
from adaloop.data.extra_train_rows import IMAGE_COLUMNS, TRAIN_ROWS
from adaloop.data.splits import load_manifest
from adaloop.orchestration.full_run import LOADERS
from adaloop.schemas.items import Item, LazyItem
from utils.hashing import config_hash
from utils.io import load_config


SPLITS = ("sft_train", "sft_val", "sft_dev")


def _read_rows(path: Path) -> list[dict]:
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _item_from_row(row: dict) -> Item:
    return Item(item_id=str(row["item_id"]), benchmark=row["benchmark"], split=row["split"],
                image_id=str(row.get("image_id", "")), image=None, question=row["question"],
                answers=tuple(row["answers"]), question_type=row.get("question_type", ""),
                meta={**row.get("meta", {}), "grader": row["grader"]})


def source_items(cfg: dict, root: Path, source: str, spec: dict) -> list[Item]:
    """Read one source's permitted training pool, never loading a project test partition."""
    if spec["kind"] == "main":
        assert spec["origin"] == "lora_train", f"{source}: project test partition is sealed"
        return LOADERS[source](cfg, spec["origin"], root=root, lazy=True)
    if spec["kind"] == "extra":
        extra = load_config(root / cfg["sft_mix"]["extra_config"])
        _assert_extra_splits(extra, source, spec)
        items = load_extra_train(extra, source, root=root)
        assert all(item.split in {"ctrl_train", "dev"} for item in items), f"{source}: project test partition is sealed"
        return [item for item in items if item.split == spec["origin"]]
    folder = root / cfg["sft_mix"]["pool_dir"] / source
    meta = json.loads((folder / "meta.json").read_text())
    data_cfg = load_config(root / cfg["sft_mix"]["data_config"])
    expected = data_cfg["sources"][source]["full"]
    paths = [folder / f"{split}.jsonl" for split in SPLITS[:2]]
    rows = []
    for split, path in zip(SPLITS[:2], paths):
        part = _read_rows(path)
        assert all(row["split"] == split and row["benchmark"] == source for row in part), (
            f"{source}: unexpected source or sealed partition in {path}")
        rows.extend(part)
    if len(rows) != expected or sum(meta["counts"].values()) != expected:
        raise ValueError(f"{source}: expected full pool of {expected}, found {len(rows)}")
    return [_item_from_row(row) for row in rows]


def _assert_extra_splits(extra: dict, source: str, spec: dict) -> None:
    settings = extra["extra_benchmarks"]
    sizes = settings["sets"][source].get("sizes", settings["sizes"])
    assert spec["origin"] == "ctrl_train" and set(sizes) <= {"ctrl_train", "dev"}, (
        f"{source}: project test partition is sealed")


def eval_ids(cfg: dict, root: Path) -> set[tuple[str, str]]:
    """Collect held-out manifest IDs without loading dev or test examples."""
    settings = load_config(root / cfg["sft_mix"]["sets_config"])
    main = load_config(root / settings["main_config"])
    extra = load_config(root / settings["extra_config"])
    paths = {name: root / spec["manifest"] for name, spec in main["benchmarks"].items()}
    paths.update({name: root / spec["manifest"] for name, spec in extra["extra_benchmarks"]["sets"].items()})
    held = set()
    for name, path in paths.items():
        if path.exists():
            manifest = load_manifest(path)
            for split in ("dev", "test"):
                held.update((name, str(value)) for value in manifest["splits"].get(split, []))
    return held


def apply_source_prompts(items: list[Item], kind: str, prompts: dict, root: Path) -> None:
    """Add source-specific prompts using all available earlier episode steps."""
    if kind == "text":
        for item in items:
            item.meta["system"] = prompts["text_system"]
    elif kind == "episode":
        android = load_config(root / prompts["androidcontrol"])
        episodes = {}
        for item in items:
            episodes.setdefault(str(item.meta["episode_id"]), []).append(item)
        for episode in episodes.values():
            episode.sort(key=lambda item: item.meta["step"])
            history = []
            for item in episode:
                prompt = android["first_turn"].format(goal=item.question)
                if history:
                    prefix, separator, question = prompt.rpartition("\n")
                    if not separator:
                        raise ValueError("AndroidControl first_turn must end with a question line")
                    actions = "\n".join(f"{index}. {action}" for index, action in enumerate(history, 1))
                    prompt = f"{prefix}\nActions so far:\n{actions}\n{question}"
                item.meta["system"] = android["system"]
                item.meta["prompt"] = prompt
                history.append(format_action(item.meta["action"], *item.meta["size"]))


def select_source(items: list[Item], source: str, spec: dict, cfg: dict,
                  held: set[tuple[str, str]]) -> tuple[dict[str, list[dict]], dict]:
    """Select exact split sizes from shuffled, disjoint groups and count rejected candidates."""
    settings = cfg["sft_mix"]
    groups, drops, seen = {}, Counter(), set()
    for item in items:
        identity = (item.benchmark, str(item.item_id))
        if identity in seen:
            drops["duplicate_id"] += 1
            continue
        seen.add(identity)
        if identity in held:
            drops["held_out"] += 1
            continue
        meta = dict(item.meta)
        if source in ("gqa", "textvqa"):
            meta.pop("grader", None)
            scored = Item(item_id=item.item_id, benchmark=item.benchmark, split=item.split,
                          image_id=item.image_id, image=None, question=item.question,
                          answers=item.answers, question_type=item.question_type, meta=meta)
        else:
            scored = item
        target = best_target(scored, cfg["depth_sft"]["scored_graders"])
        if target is None:
            drops["no_target"] += 1
            continue
        if target[1] < cfg["depth_sft"]["min_target_score"]:
            drops["low_score"] += 1
            continue
        if spec["kind"] in ("main", "extra"):
            key = item.image_id
        elif spec["kind"] == "episode":
            key = item.meta["episode_id"]
        else:
            key = item.item_id
        if not str(key):
            raise ValueError(f"{source}/{item.item_id}: missing split group")
        groups.setdefault(str(key), []).append((item, target, meta))
    keys = sorted(groups)
    random.Random(settings["seed"]).shuffle(keys)
    result = {split: [] for split in SPLITS}
    targets = dict(zip(SPLITS, (spec["train"], spec["val"], spec["dev"])))
    for key in keys:
        split = next((name for name in SPLITS if len(result[name]) < targets[name]), None)
        if split is None:
            break
        for item, (answer, score), meta in groups[key][:targets[split] - len(result[split])]:
            grader = meta.get("grader")
            result[split].append({"source": source, "group": spec["group"], "benchmark": item.benchmark,
                                  "item_id": item.item_id, "origin_split": item.split, "mix_split": split,
                                  "image_id": item.image_id, "image": item.meta.get("image_path"),
                                  "question": item.question, "answers": list(item.answers),
                                  "question_type": item.question_type, "grader": grader,
                                  "choices": item.meta.get("choices"), "target": answer,
                                  "target_score": score, "meta": meta})
    short = {split: targets[split] - len(result[split]) for split in SPLITS if len(result[split]) < targets[split]}
    if short:
        raise ValueError(f"{source}: split shortfall {short}; dropped {dict(drops)}")
    return result, dict(drops)


def build_mix(cfg: dict, root: str | Path) -> dict:
    """Build the mixture once, retaining an existing complete matching build."""
    root = Path(root)
    settings = cfg["sft_mix"]
    folder = root / settings["out_dir"]
    digest = config_hash({"sft_mix": settings, "depth_sft": cfg["depth_sft"]})
    meta_path = folder / "meta.json"
    if meta_path.exists() and all((folder / f"{split}.jsonl").exists() for split in SPLITS):
        meta = json.loads(meta_path.read_text())
        if meta["config_hash"] != digest:
            raise ValueError(f"{folder}: existing build has a different config hash")
        for split in SPLITS:
            counts = Counter(row["source"] for row in _read_rows(folder / f"{split}.jsonl"))
            if any(counts[name] != spec[split.removeprefix("sft_")] for name, spec in settings["sources"].items()):
                raise ValueError(f"{folder}: incomplete {split}")
        return meta
    if folder.exists() and any(folder.iterdir()):
        raise ValueError(f"{folder}: partial build exists; resolve it before rebuilding")
    held = eval_ids(cfg, root)
    rows = {split: [] for split in SPLITS}
    counts, dropped, upstream = {}, {}, {}
    extra = load_config(root / settings["extra_config"])
    data_cfg = load_config(root / settings["data_config"])
    for source, spec in settings["sources"].items():
        items = source_items(cfg, root, source, spec)
        apply_source_prompts(items, spec["kind"], settings["prompts"], root)
        selected, dropped[source] = select_source(items, source, spec, cfg, held)
        assert all((row["benchmark"], str(row["item_id"])) not in held
                   for entries in selected.values() for row in entries), f"{source}: held-out item selected"
        if spec["kind"] == "main":
            upstream[source] = cfg["benchmarks"][source]["hf_split"]
        elif spec["kind"] == "extra":
            upstream[source] = extra["extra_benchmarks"]["sets"][source]["source_split"]
        else:
            upstream[source] = data_cfg["sources"][source]["split"]
        counts[source] = {split: len(selected[split]) for split in SPLITS}
        for split in SPLITS:
            rows[split].extend(selected[split])
    folder.mkdir(parents=True, exist_ok=True)
    for split in SPLITS:
        (folder / f"{split}.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows[split]))
    meta = {"seed": settings["seed"], "config_hash": digest, "counts": counts, "dropped": dropped,
            "upstream_splits": upstream, "leakage_check": "dev and test manifest IDs; no test examples loaded"}
    meta_path.write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def _extra_image(data, column: str, index: int, source: str, image_id: str):
    row = data[index]
    assert str(_image_id(source, row, row[column])) == str(image_id), f"{source}: source image changed"
    return _decode(row[column])


def _extra_images(extra: dict, source: str, rows: list[dict]) -> dict:
    _assert_extra_splits(extra, source, {"origin": "ctrl_train"})
    bcfg = extra["extra_benchmarks"]["sets"][source]
    column = IMAGE_COLUMNS.get(source, "image")
    data = _raw(_table(bcfg), column)
    wanted = {str(row["item_id"]): row for row in rows}
    result = {}
    for index, record in enumerate(data.remove_columns(column)):
        item_id = str(TRAIN_ROWS[source](record, index)[0])
        if item_id in wanted:
            result[item_id] = partial(_extra_image, data, column, index, source, wanted[item_id]["image_id"])
    if set(result) != set(wanted):
        raise ValueError(f"{source}: saved item IDs are missing from upstream data")
    return result


def load_mix(cfg: dict, root: str | Path, split: str) -> list[Item]:
    """Load saved items in file order, deferring each image until it is accessed."""
    if split not in SPLITS:
        raise ValueError(f"unknown mixture split {split!r}")
    root = Path(root)
    rows = _read_rows(root / cfg["sft_mix"]["out_dir"] / f"{split}.jsonl")
    main = {}
    for source in {row["source"] for row in rows if cfg["sft_mix"]["sources"][row["source"]]["kind"] == "main"}:
        spec = cfg["sft_mix"]["sources"][source]
        assert spec["origin"] == "lora_train", f"{source}: project test partition is sealed"
        main[source] = {str(item.item_id): item for item in LOADERS[source](cfg, spec["origin"], root=root, lazy=True)}
    extra_images = {}
    extra_sources = {row["source"] for row in rows
                     if cfg["sft_mix"]["sources"][row["source"]]["kind"] == "extra"}
    if extra_sources:
        extra_cfg = load_config(root / cfg["sft_mix"]["extra_config"])
        for source in extra_sources:
            extra_images[source] = _extra_images(extra_cfg, source, [row for row in rows if row["source"] == source])
    result = []
    for row in rows:
        source = row["source"]
        kind = cfg["sft_mix"]["sources"][source]["kind"]
        image = None
        if kind == "main":
            image = main[source][str(row["item_id"])].__dict__["_image"]
        elif kind == "extra":
            image = extra_images[source][str(row["item_id"])]
        elif kind == "episode":
            image = partial(_open, Path(row["image"]))
        meta = {**row.get("meta", {}), "choices": row["choices"], "source": source, "group": row["group"]}
        if source in ("gqa", "textvqa"):
            meta.pop("grader", None)
        else:
            meta["grader"] = row["grader"]
        cls = LazyItem if image is not None else Item
        result.append(cls(item_id=row["item_id"], benchmark=row["benchmark"], split=split,
                          image_id=row["image_id"], image=image, question=row["question"],
                          answers=tuple(row["answers"]), question_type=row["question_type"], meta=meta))
    return result
