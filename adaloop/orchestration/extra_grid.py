"""Run folders of the extra controller-training data and of the cross-GPU check: grid runs, one GPU type per folder.

The rows come from `run_grid` unchanged, under the grid's config hash. Datasets are never split over folders or GPU
types, so a dataset's cells are always compared on one kind of hardware.
"""
import json
from collections.abc import Sequence
from pathlib import Path

import pandas as pd
import torch

from adaloop.data.splits import load_manifest
from adaloop.orchestration.evaluate import read_results
from adaloop.orchestration.grid import grid_dir, rerun_items, run_grid
from adaloop.orchestration.results import result_path
from adaloop.orchestration.run_meta import CARD, record_launch
from adaloop.schemas.items import Item
from adaloop.schemas.vlm import LoadedVLM
from utils.hashing import config_hash

EXTRA_CARD = CARD + """
## Extra controller-training data (one folder per dataset, configs/extra_datasets.yaml)
Splits `ctrl_train` and `dev` of the dataset's own manifest. Extra columns: question (the text the model saw before the
shared suffix), grader (exact, exact_num,
clean_num, relaxed, anls, mc, yesno, judge), choices (option texts, or null). `correct`
and `correct_lmms` are the grader's score; empty for grader "judge" until the LLM judge has run (pred, raw_output,
answers, question and grader are what it needs). One folder = one GPU type (meta.json `gpu_type`).
"""


def image_note(manifest: dict) -> str:
    """The card line with the questions and images of each split of a dataset."""
    counts = "; ".join(f"{split} = {len(ids)} questions on {len(manifest['images'][split])} images"
                       for split, ids in manifest["splits"].items())
    return f"\nThis folder: {counts}. Questions on the same image are correlated items.\n"


def extra_dir(cfg: dict, root: str | Path, base: str = "extra", tag: str | None = None) -> Path:
    """<out_dir>/<base>_b<size>[_padded][_<tag>]."""
    folder = grid_dir(cfg, root, base)
    return folder.with_name(f"{folder.name}_{tag}") if tag else folder


def extra_rerun_items(items: Sequence[Item], cfg: dict) -> list[Item]:
    """`extra_benchmarks.n_rerun` of one dataset's items, a seeded sample."""
    return rerun_items(items, cfg["extra_benchmarks"]["n_rerun"], cfg["splits"]["seed"])


def _saved_grid_complete(cfg: dict, root: str | Path, result_name: str, items: Sequence[Item],
                         rerun_items: Sequence[Item], subfolder: str | None = None,
                         model_variant: str | None = None) -> bool:
    """Whether a configured pulled grid has every requested item-cell of this config."""
    wanted = {(item.benchmark, str(item.item_id), item.split, k, R, rerun_id)
              for rerun_id, run_items in ((0, items), (1, rerun_items))
              for item in run_items for k in cfg["k_grid"] for R in cfg["R_grid"]}
    if not wanted:
        return False
    try:
        folder = result_path(result_name, root, subfolder)
    except ValueError:
        return False
    parquet = folder / "grid.parquet"
    rows = pd.read_parquet(parquet).to_dict("records") if parquet.is_file() else [
        row for path in folder.glob("grid_*.jsonl") for row in read_results(path)]
    digest = config_hash(cfg)
    have = {(row.get("benchmark"), str(row.get("item_id")), row.get("split"), row.get("k"), row.get("R"),
             row.get("rerun_id", 0)) for row in rows
            if row.get("config_hash") == digest and (model_variant is None or row.get("model_variant") == model_variant)}
    return wanted <= have


def saved_extra_grid_complete(cfg: dict, root: str | Path, dataset: str, items: Sequence[Item]) -> bool:
    """Whether pulled extra rows cover every requested main item-cell of this grid config."""
    return _saved_grid_complete(cfg, root, "grid_extra", items, [], subfolder=dataset)


def saved_grid_complete(cfg: dict, root: str | Path, items: Sequence[Item], rerun_rows: Sequence[Item]) -> bool:
    """Whether pulled main rows cover every base main and noise re-run cell of this grid config."""
    return _saved_grid_complete(cfg, root, "grid_main", items, rerun_rows, model_variant="base")


def check_one_gpu(folder: str | Path, gpu_type: str) -> None:
    """Refuse to add rows of a second GPU type to a run folder."""
    path = Path(folder) / "meta.json"
    if not path.is_file():
        return
    have = json.loads(path.read_text()).get("gpu_type")
    if have != gpu_type:
        raise ValueError(f"{folder} was started on {have}, this GPU is {gpu_type}: finish it there or use another --tag")


def run_folder(vlm: LoadedVLM, items: Sequence[Item], only: Sequence[Item], again: Sequence[Item], cfg: dict,
               root: str | Path, folder: str | Path, launch: dict, dataset: str | None = None) -> tuple[int, float]:
    """All grid cells of `only` (batches cut from `items`) and the re-run of `again` into `folder`; resumable.

    `dataset`: a key of `extra_benchmarks.sets` (None: GQA / TextVQA items, the cross-GPU check).
    Returns (answers generated, seconds on the batches).
    """
    gpu = torch.cuda.get_device_name(0)
    check_one_gpu(folder, gpu)
    extra = cfg["extra_benchmarks"]
    # meta.json lists the split manifests of what the folder holds, and only those need to exist (not hashed)
    sets = {dataset: extra["sets"][dataset]} if dataset else {}
    run_cfg = {**cfg, "extra_benchmarks": {**extra, "sets": sets}}
    notes = {"gpu_type": gpu, **({"kind": "extra", "dataset": dataset} if dataset else {})}
    manifest = load_manifest(Path(root) / sets[dataset]["manifest"]) if dataset else None
    if manifest and "s8_check" in manifest:  # overlap with the post-training store: done or pending
        notes["s8_check"] = manifest["s8_check"]
    card = {"card": EXTRA_CARD + image_note(manifest)} if dataset else {}
    with record_launch(folder, run_cfg, root, only, again, launch, extra=notes, **card):
        generated, seconds = run_grid([vlm], items, cfg, folder, only=only)
        if again:
            n, s = run_grid([vlm], items, cfg, folder, rerun_id=1, only=again)
            generated, seconds = generated + n, seconds + s
    return generated, seconds
