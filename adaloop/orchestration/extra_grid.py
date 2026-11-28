"""Run folders of the extra controller-training data and of the cross-GPU check: grid runs, one GPU type per folder.

The rows come from `run_grid` unchanged, under the grid's config hash. Datasets are never split over folders or GPU
types, so a dataset's cells are always compared on one kind of hardware.
"""
import json
from collections.abc import Sequence
from pathlib import Path

import torch

from adaloop.data.splits import load_manifest
from adaloop.orchestration.grid import grid_dir, rerun_items, run_grid
from adaloop.orchestration.run_meta import CARD, record_launch
from adaloop.schemas.items import Item
from adaloop.schemas.vlm import LoadedVLM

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
