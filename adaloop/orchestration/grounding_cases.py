"""The items of the grounding capture, from the loaders and prompts that made each task's rows."""
import traceback
from itertools import zip_longest
from pathlib import Path

from adaloop.data.agentic import load_androidcontrol, load_vstar
from adaloop.data.extra_train import load_extra_train
from adaloop.data.post.eval_hashes import all_eval_hashes
from adaloop.orchestration.agentic_calls import android_calls, vstar_calls
from adaloop.orchestration.grid import grid_config
from adaloop.schemas.grounding import GroundingCase
from utils.hashing import config_hash
from utils.io import load_config


def screenspot_cases(settings: dict, grid_cfg: dict, root: Path, n: int) -> list[GroundingCase]:
    """The first `n` items of the split in manifest order; the gold answer is the box. Same config hash as the grid."""
    own = grid_config(load_config(root / settings["config"]))
    if config_hash(own) != config_hash(grid_cfg):
        raise ValueError(f"{settings['config']}: config hash {config_hash(own)}, the grid's is {config_hash(grid_cfg)}")
    items = [i for i in load_extra_train(own, "screenspot", root=root) if i.split == settings["split"]][:n]
    return [GroundingCase("screenspot", item, [tuple(float(v) for v in item.answers)], True, own) for item in items]


def _agentic_source(settings: dict, root: Path) -> tuple[dict, list, dict]:
    """(task config, eval image hashes, dedupe distances), as `mvp.py agentic` builds them."""
    cfg = load_config(root / settings["config"])
    own = cfg["agentic"]
    dedupe = load_config(root / own["dedupe_config"])["dedupe"]
    return cfg, all_eval_hashes(cfg, root / cfg["out_dir"] / own["hash_cache"]), dedupe


def vstar_cases(settings: dict, grid_cfg: dict, root: Path, n: int) -> list[GroundingCase]:
    """The first `n` V* questions of the seeded order, asked directly (one turn, no zoom offered)."""
    cfg, hashes, dedupe = _agentic_source(settings, root)
    cases = []
    for item in load_vstar(cfg, hashes, dedupe, n):
        width, height = item.meta["size"]
        boxes = [(x / width, y / height, (x + w) / width, (y + h) / height) for x, y, w, h in item.meta["boxes"]]
        cases.append(GroundingCase("vstar", item, boxes, False, cfg, vstar_calls(item, cfg)[0]))
    return cases


def click_cases(episodes: list[list], cfg: dict, n: int) -> list[GroundingCase]:
    """The click steps with a gold box, one per episode in turn, so `n` items cover many episodes."""
    clicks = [[call for call in android_calls(episode, cfg)
               if call.item.question_type == "click" and call.item.meta["box"] is not None] for episode in episodes]
    calls = [call for turn in zip_longest(*clicks) for call in turn if call is not None][:n]
    return [GroundingCase("androidcontrol", call.item, [tuple(call.item.meta["box"])], True, cfg, call)
            for call in calls]


def androidcontrol_cases(settings: dict, grid_cfg: dict, root: Path, n: int) -> list[GroundingCase]:
    """`click_cases` of the episodes of `mvp.py agentic --task androidcontrol`."""
    cfg, hashes, dedupe = _agentic_source(settings, root)
    return click_cases(load_androidcontrol(cfg, hashes, dedupe), cfg, n)


CASES = {"screenspot": screenspot_cases, "vstar": vstar_cases, "androidcontrol": androidcontrol_cases}


def load_grounding_cases(settings: dict, grid_cfg: dict, root: str | Path,
                         limit: int | None = None) -> list[GroundingCase]:
    """The cases of every task of `settings` (`limit`: at most that many each); a task that fails is skipped."""
    n = settings["n_items"] if limit is None else limit
    cases = []
    for task, own in settings["tasks"].items():
        try:  # one task's data must not stop the others
            found = CASES[task](own, grid_cfg, Path(root), n)
        except Exception as error:
            traceback.print_exc()
            print(f"{task}: items FAILED, skipped | {type(error).__name__}: {error}")
            continue
        print(f"{task}: {len(found)} items with a gold box")
        cases += found
    return cases
