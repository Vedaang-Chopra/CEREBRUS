"""Stage B capture (docs/03_training_adaptor/gate_signal_review.md §6): one file per item with labels and features of R = 1..5.

Pass p is the run at R = p (its last pass), so pass p's answer, label, features and gold NLL belong to one R, one
batch-1 run on one GPU type. Layout: <out>/<task>/{meta.json, items.json, items/<split>_<item_id>.pt}. Nothing is
shared between tasks, so two processes may run two task sets side by side.
"""
import fcntl
import json
import os
import time
import traceback
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

import torch
import transformers

from adaloop.core.eval.extra_scorers import grade
from adaloop.core.inspect.head_hooks import head_attention_stats, record_pass_internals
from adaloop.core.model.gold_nll import gold_targets, target_ids, teacher_forced_logp
from adaloop.core.model.inference import END
from adaloop.core.model.loops import set_loops
from adaloop.data.extra_train import load_extra_train
from adaloop.orchestration.cells import ChunkInputs
from adaloop.orchestration.evaluate import read_answer
from adaloop.orchestration.extra_grid import check_one_gpu
from adaloop.orchestration.gate_train import capture_cells, single_image_config, single_image_items
from adaloop.schemas.items import Item
from adaloop.schemas.vlm import LoadedVLM
from utils.hashing import config_hash, git_hash
from utils.io import load_config
from utils.servers import server_name

SPLITS = ("ctrl_train", "dev")  # anything else (the sealed test split above all) is refused


@contextmanager
def _locked(path: Path, wait: bool) -> Iterator[None]:
    """Hold an exclusive lock file; without `wait` a held lock is an error."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX if wait else fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError(f"{path} is locked: another process is running this folder") from None
        yield  # closing the file releases the lock


def _write_json(path: Path, value: dict) -> None:
    temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=1))
    temporary.replace(path)


def check_stage_b_items(task: str, items: Sequence[Item]) -> None:
    """Refuse a test row (or any split but ctrl_train and dev), another task's item, or an image in both splits."""
    bad = sorted({item.split for item in items} - set(SPLITS))
    if bad:
        raise ValueError(f"{task}: splits {bad} are not allowed (test is sealed); only {SPLITS}")
    if any(item.benchmark != task for item in items):
        raise ValueError(f"{task}: items of {sorted({item.benchmark for item in items})}")
    images = {split: {item.image_id for item in items if item.split == split} for split in SPLITS}
    if images["ctrl_train"] & images["dev"]:
        raise ValueError(f"{task}: {len(images['ctrl_train'] & images['dev'])} images are in ctrl_train and dev")
    if len({(item.split, item.item_id) for item in items}) != len(items):
        raise ValueError(f"{task}: item ids are not unique")


def stage_b_items(cfg: dict, settings: dict, root: str | Path, task: str, limit: int | None = None) -> list[Item]:
    """The task's ctrl_train items (chosen as `gate_config` does) and its first `n_dev` dev items.

    `limit`: the first N of each split (a sample of the full list, not a new draw).
    """
    root = Path(root)
    if task not in settings["tasks"]:
        raise ValueError(f"unknown task {task!r}; known: {settings['tasks']}")
    gate = load_config(root / settings["gate_config"])
    own = single_image_config(cfg, gate, root)
    # the image-hash cache under out_dir is shared by every process: choose one process at a time
    with _locked(root / settings["gpu_lock_dir"] / "stage_b_select.lock", wait=True):
        train, source = single_image_items(own, task, gate, root)
        dev = [item for item in load_extra_train(own, task, root=root) if item.split == "dev"][: settings["n_dev"]]
    check_stage_b_items(task, [*train, *dev])
    train, dev = train[:limit], dev[:limit]
    print(f"{task}: {len(train)} ctrl_train ({source}) + {len(dev)} dev items")
    return [*train, *dev]


def capture_stage_b_item(vlm: LoadedVLM, item: Item, cfg: dict, settings: dict, k: float) -> dict:
    """One item at every R, batch 1. `cfg`: the grid config the model runs under."""
    Rs, layers = sorted(settings["Rs"]), list(settings["state_layers"])
    inputs, info = ChunkInputs(vlm, [item], cfg).compressed(0, cfg["compressor"], k)
    visual = inputs["input_ids"][0] == vlm.model.config.image_token_id  # (T,)
    grader, choices = item.meta["grader"], item.meta.get("choices")
    targets = gold_targets(grader, item.answers, settings["scored_graders"])
    ids = [target_ids(vlm, answer, settings["answer_lead"]) for answer in targets]

    ### Step-1:- The runs at R = 1..5: answers, controller features and the internals of every pass
    first: dict[int, torch.Tensor] = {}
    with record_pass_internals(vlm, layers, settings["head_layer"], visual) as record:
        cells = capture_cells(vlm, inputs, cfg, Rs, first_logits=first)
    calls = {len(record["head_out"]), len(record["head_attn"]), *(len(v) for v in record["states"].values())}
    if calls != {sum(Rs)}:
        raise RuntimeError(f"expected {sum(Rs)} pass records for R = {Rs}, got {sorted(calls)}")

    passes, end = {}, 0
    for R in Rs:
        end += R  # the run at R made R entries; the last one is pass R
        gen, features = cells[R]
        mass, entropy = head_attention_stats(record["head_attn"][end - 1])
        # the first-logits hook reads lm_head, before the softcap the model applies to its logits
        log_p = torch.log_softmax(vlm.model.logit_softcap(first[R].float()), dim=-1)
        pred = read_answer(gen, cfg)
        for target, wanted in zip(targets, ids):  # a reply that is the gold string must be the target's token ids
            if gen.raw_text == settings["answer_lead"] + target + END and gen.token_ids.tolist() != wanted:
                raise RuntimeError(f"target ids {wanted} of {target!r} are not what the model wrote, "
                                   f"{gen.token_ids.tolist()}")

        ### Step-2:- The gold answer after R passes: its first token (same logits as the answer) and the whole string
        scored = []
        if settings["full_nll"] and ids:
            set_loops(vlm, R)
            scored = [teacher_forced_logp(vlm, inputs, target) for target in ids]
        passes[R] = {
            "pred": pred, "correct": float(grade(grader, pred, list(item.answers), choices)),
            "raw_output": gen.raw_text, "token_ids": gen.token_ids.tolist(),
            "features": features,
            "states": torch.stack([record["states"][i][end - 1] for i in layers]).half(),  # (L, D)
            "head_out": record["head_out"][end - 1].half(),  # (heads, head_dim)
            "head_img_mass": mass, "head_img_entropy": entropy,  # (heads,)
            "gold_first_logp": max(log_p[target[0]].item() for target in ids) if ids else None,
            "gold_logp": scored,  # one (n_tokens,) per target, the end token last
            "gold_nll": min(-logp.sum().item() for logp in scored) if scored else None,
        }
    return {
        "task": item.benchmark, "item_id": item.item_id, "split": item.split, "image_id": item.image_id,
        "question": item.question, "question_type": item.question_type, "grader": grader, "choices": choices,
        "answers": list(item.answers), "k": k, "Rs": Rs, "n_input": len(visual), "n_vis": int(visual.sum()),
        "grid_hw": [int(v) for v in info["grid_hw"]], "state_layers": layers, "head_layer": settings["head_layer"],
        "gold_targets": targets, "gold_target_ids": ids, "gpu_type": torch.cuda.get_device_name(0),
        "git_hash": git_hash(), "config_hash": config_hash(cfg), "settings_hash": config_hash(settings),
        "server": server_name(), "passes": passes,
    }


def _start_folder(vlm: LoadedVLM, folder: Path, task: str, items: Sequence[Item], cfg: dict, settings: dict,
                  k: float, sample: bool) -> None:
    """Write meta.json and items.json once; a rerun with another GPU type, config or item list is refused."""
    gpu = torch.cuda.get_device_name(0)
    for sibling in folder.parent.glob("*/meta.json"):  # one GPU type for the whole dataset
        check_one_gpu(sibling.parent, gpu)
    hashes = {"config_hash": config_hash(cfg), "settings_hash": config_hash(settings)}
    meta_path, items_path = folder / "meta.json", folder / "items.json"
    chosen = [[item.split, item.item_id] for item in items]
    if meta_path.exists():
        have = json.loads(meta_path.read_text())
        changed = [name for name, value in hashes.items() if have[name] != value]
        if changed:
            raise ValueError(f"{folder}: {changed} differ from the first launch; use another folder (`out`)")
    if items_path.exists():
        if json.loads(items_path.read_text())["chosen"] != chosen:
            raise ValueError(f"{items_path}: this launch chooses other items than the first one did")
    else:
        _write_json(items_path, {"task": task, "sample": sample, "chosen": chosen})
    if not meta_path.exists():
        text = vlm.model.model.language_model.config
        _write_json(meta_path, {
            "kind": "stage_b", "task": task, "sample": sample, "gpu_type": gpu, "git_hash": git_hash(),
            "server": server_name(), **hashes, "model_id": cfg["model_id"], "res_px": cfg["res_px"], "k": k,
            "batch_size": 1, "hidden_size": text.hidden_size, "heads": text.num_attention_heads,
            "torch_version": str(torch.__version__), "transformers_version": transformers.__version__,
            "settings": {key: settings[key] for key in ("Rs", "state_layers", "head_layer", "full_nll",
                                                        "answer_lead", "scored_graders", "n_dev")}})


def run_stage_b(vlm: LoadedVLM, items: dict[str, list[Item]], cfg: dict, settings: dict, root: str | Path,
                limit: int | None = None) -> list[str]:
    """Capture {task: items} (from `stage_b_items`) into <out>[_sample]/<task>; return what failed.

    Saved items are skipped, so a rerun resumes. A failing item or task is printed and skipped.
    """
    root = Path(root)
    gate = load_config(root / settings["gate_config"])
    own = single_image_config(cfg, gate, root)
    out_dir = root / (settings["out"] + ("" if limit is None else "_sample"))
    failed: list[str] = []
    for task, chosen in items.items():
        folder = out_dir / task
        (folder / "items").mkdir(parents=True, exist_ok=True)
        print(f"[STAGE] stage B capture: {task}, {len(chosen)} items -> {folder}")
        try:
            check_stage_b_items(task, chosen)
            with _locked(folder / ".lock", wait=False):
                _start_folder(vlm, folder, task, chosen, own, settings, gate["k"], limit is not None)
                failed += _run_task(vlm, chosen, own, settings, gate["k"], folder)
        except Exception as error:
            failed.append(task)
            traceback.print_exc()
            print(f"{task}: FAILED | {type(error).__name__}: {error}")
    return failed


def _run_task(vlm: LoadedVLM, items: Sequence[Item], cfg: dict, settings: dict, k: float, folder: Path) -> list[str]:
    """The items of one task that have no file yet; return the names that failed."""
    failed, done, start = [], 0, time.perf_counter()
    for n, item in enumerate(items, 1):
        name = f"{item.split}_{item.item_id}"
        path = folder / "items" / f"{name}.pt"
        if path.exists():
            continue
        began = time.perf_counter()
        try:  # one item must not stop the run
            capture = capture_stage_b_item(vlm, item, cfg, settings, k)
            temporary = path.with_name(f"{path.name}.{os.getpid()}.tmp")
            torch.save(capture, temporary)
            temporary.replace(path)  # a stopped run leaves no half-written item
        except Exception as error:
            failed.append(f"{item.benchmark}_{name}")
            traceback.print_exc()
            print(f"[{n}/{len(items)}] {name}: FAILED, skipped | {type(error).__name__}: {error}")
            continue
        done += 1
        right = "".join(str(int(p["correct"])) for p in capture["passes"].values())
        nll = [p["gold_nll"] for p in capture["passes"].values()]
        shown = "none" if nll[0] is None else " ".join(f"{v:.2f}" for v in nll)
        mean = (time.perf_counter() - start) / done
        print(f"[{n}/{len(items)}] {name} | right at R = 1..5: {right} | gold NLL: {shown} | "
              f"{path.stat().st_size / 1e6:.2f} MB | {time.perf_counter() - began:.1f}s (mean {mean:.1f}s)")
    return failed


def load_stage_b_item(path: str | Path) -> dict:
    """Read one saved item."""
    return torch.load(path, map_location="cpu", weights_only=True)
