"""Build depth-SFT JSONL data from the configured training sources."""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from datasets import get_dataset_config_names, load_dataset

from adaloop.data.agentic import _fetch, load_androidcontrol
from adaloop.data.extra_train import load_extra_train
from adaloop.data.gqa import load_gqa
from adaloop.data.post.eval_hashes import eval_hashes
from adaloop.data.sft_agentic import android_near_eval_count, android_sft_item, xlam_sft_item
from adaloop.data.sft_text import normalize_question, split_sft_items, text_sft_item
from adaloop.data.splits import load_manifest
from adaloop.data.textvqa import load_textvqa
from utils.io import load_config


def eval_questions(root: Path) -> set[str]:
    """Load questions in accessible dev and ctrl_train manifests, never test questions."""
    settings = load_config(root / "configs/sets.yaml")
    main = load_config(root / settings["main_config"])
    extra = load_config(root / settings["extra_config"])
    questions: set[str] = set()
    for name, loader in (("gqa", load_gqa), ("textvqa", load_textvqa)):
        manifest = load_manifest(root / main["benchmarks"][name]["manifest"])
        for split in ("dev", "ctrl_train"):
            if split in manifest["splits"]:
                questions.update(normalize_question(item.question) for item in loader(main, split, root=root, lazy=True))
    folder = root / settings["manifest_dir"]
    for path in sorted(folder.glob(settings["extra_manifest_glob"])):
        name = path.stem.removeprefix("extra_")
        if name not in extra["extra_benchmarks"]["sets"]:
            raise ValueError(f"manifest {path} has no configured loader")
        loaded = load_extra_train(extra, name, root=root)
        questions.update(normalize_question(item.question) for item in loaded if item.split in ("dev", "ctrl_train"))
    return questions


def source_items(name: str, spec: dict, blocked: set[str]) -> tuple[list, dict]:
    """Load, parse and filter one text or xLAM source's training rows."""
    configs = get_dataset_config_names(spec["repo"]) if name == "math_short" else [spec.get("config")]
    items, drops, ids = [], Counter(), set()
    for config in configs:
        table = load_dataset(spec["repo"], config, split=spec["split"])
        for index, row in enumerate(table):
            item = xlam_sft_item(row, index) if name == "xlam" else text_sft_item(name, row, index, config or "")
            if item is None:
                drops["unusable_answer"] += 1
                continue
            if name != "xlam" and normalize_question(item.meta["source_question"]) in blocked:
                drops["eval_question"] += 1
                continue
            if item.item_id in ids:
                drops["duplicate_id"] += 1
                continue
            ids.add(item.item_id)
            items.append(item)
    return items, dict(drops)


def android_items(cfg: dict, root: Path, count: int) -> tuple[list, dict]:
    """Load seeded Android episodes after the probe and remove episodes near eval images."""
    agent = load_config(root / cfg["android_config"])
    post = load_config(root / cfg["dedupe_config"])
    main = load_config(root / post["benchmarks_config"])
    cache = root / cfg["out_dir"] / "eval_hashes.json"
    hashes = eval_hashes(main, post["eval_splits"], root, cache)
    n_probe = agent["agentic"]["n_items"]
    episodes = load_androidcontrol(agent, hashes, post["dedupe"], n=n_probe + count)
    path = _fetch(agent["agentic"]["repo"], "steps.jsonl", {})
    with path.open() as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    n_near = android_near_eval_count(episodes, rows, agent["splits"]["seed"])
    items, dropped = [], 0
    for episode in episodes[n_probe:]:
        for step in episode:
            item = android_sft_item(step)
            if item is None:
                dropped += 1
            else:
                items.append(item)
    return items, {"probe_episodes": n_probe, "ungradable_action": dropped,
                   "near_eval_episodes": n_near}


def item_row(item) -> dict:
    """Serialize one item without image bytes, retaining grader-specific metadata."""
    return {"benchmark": item.benchmark, "item_id": item.item_id, "split": item.split,
            "image_id": item.image_id, "image": item.meta.get("image_path"), "question": item.question,
            "answers": list(item.answers), "grader": item.meta["grader"], "question_type": item.question_type,
            "meta": item.meta}


def build_source(name: str, cfg: dict, root: Path, stage: str, smoke: bool, blocked: set[str]) -> None:
    """Build one source, retaining already-complete split files."""
    spec = cfg["sources"][name]
    count = cfg["smoke_items"] if smoke else spec[stage]
    folder = root / cfg["out_dir"] / ("smoke" if smoke else "") / name
    val = max(1, round(count * cfg["val_fraction"]))
    targets = {"sft_train": count - val, "sft_val": val}
    def complete(path: Path, expected: int) -> bool:
        if not path.exists():
            return False
        with path.open() as handle:
            return sum(bool(line.strip()) for line in handle) == expected
    if all(complete(folder / f"{split}.jsonl", n) for split, n in targets.items()) and (folder / "meta.json").exists():
        print(f"{name}: already complete in {folder}")
        return
    items, dropped = android_items(cfg, root, count) if name == "androidcontrol" else source_items(name, spec, blocked)
    splits = split_sft_items(items, count, cfg["seed"], cfg["val_fraction"], by_episode=name == "androidcontrol")
    folder.mkdir(parents=True, exist_ok=True)
    for split, entries in splits.items():
        path = folder / f"{split}.jsonl"
        content = "".join(json.dumps(item_row(item), ensure_ascii=False) + "\n" for item in entries)
        if complete(path, targets[split]):
            if path.read_text() != content:
                raise ValueError(f"{path} has the expected count but differs from the rebuilt split")
            continue
        temporary = path.with_suffix(".jsonl.tmp")
        temporary.write_text(content)
        temporary.replace(path)
    meta = {"source": name, "repo": spec["repo"], "config": spec.get("config"), "source_split": spec["split"],
            "revision": spec.get("revision"), "seed": cfg["seed"], "counts": targets, "dropped": dropped,
            "filters": ["single answer", "dev and ctrl_train exact question overlap", "episode image dedupe"],
            "leakage_limitation": "sealed test question text was not read or checked"}
    (folder / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"{name}: {targets} -> {folder}")


def main() -> None:
    """Parse the CLI and run configured data-building steps."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="all")
    parser.add_argument("--stage", choices=("pilot", "full"), default="pilot")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    cfg = load_config(ROOT / "configs/depth_sft_data.yaml")
    names = list(cfg["sources"]) if args.source == "all" else [args.source]
    if any(name not in cfg["sources"] for name in names):
        parser.error(f"unknown source {args.source!r}")
    blocked = eval_questions(ROOT) if any(name not in ("androidcontrol", "xlam") for name in names) else set()
    for name in names:
        build_source(name, cfg, ROOT, args.stage, args.smoke, blocked)


if __name__ == "__main__":
    main()
