"""Convert agentic source records to single-step depth-SFT items."""
import json
import random
from functools import partial

from adaloop.core.eval.actions import format_action
from adaloop.schemas.items import Item


def android_near_eval_count(episodes: list[list[Item]], rows: list[dict], seed: int) -> int:
    """Count episodes skipped by the loader before its final accepted episode, including probe selection."""
    if not episodes:
        return 0
    accepted = {str(episode[0].meta["episode_id"]) for episode in episodes}
    order = sorted({row["episode_id"] for row in rows})
    random.Random(seed).shuffle(order)
    last = str(episodes[-1][0].meta["episode_id"])
    if last not in {str(value) for value in order}:
        raise ValueError(f"accepted episode {last} is missing from steps.jsonl")
    skipped = 0
    for episode_id in order:
        key = str(episode_id)
        if key not in accepted:
            skipped += 1
        if key == last:
            break
    return skipped


def xlam_sft_item(row: dict, index: int) -> Item | None:
    """Read one xLAM row when it has exactly one well-formed function call."""
    try:
        calls = json.loads(row["answers"]) if isinstance(row["answers"], str) else row["answers"]
        tools = json.loads(row["tools"]) if isinstance(row["tools"], str) else row["tools"]
    except (ValueError, TypeError):
        return None
    if not isinstance(calls, list) or len(calls) != 1 or not isinstance(calls[0], dict):
        return None
    call = calls[0]
    if not isinstance(call.get("name"), str) or not isinstance(call.get("arguments"), dict):
        return None
    answer = json.dumps({"name": call["name"], "arguments": call["arguments"]}, sort_keys=True, separators=(",", ":"))
    question = str(row["query"]) + "\nAvailable tools: " + json.dumps(tools, sort_keys=True)
    question += "\nReturn one function call as JSON with name and arguments."
    return Item(item_id=str(row.get("id", index)), benchmark="xlam", split="", image_id="", image=None,
                question=question, answers=(answer,), meta={"grader": "function_call"})


def android_sft_item(item: Item) -> Item | None:
    """Convert an AndroidControl step, preserving its screenshot path and action-grading metadata."""
    action = item.meta["action"]
    if action["action_type"] in ("click", "long_press") and item.meta["box"] is None:
        return None
    source = item.__dict__.get("_image")
    if not isinstance(source, partial) or not source.args:
        raise ValueError(f"{item.item_id}: expected the existing lazy screenshot loader")
    width, height = item.meta["size"]
    answer = format_action(action, width, height)
    return Item(item_id=item.item_id, benchmark="androidcontrol", split="", image_id=item.image_id, image=None,
                question=item.question, answers=(answer,), question_type=item.question_type,
                meta={**item.meta, "grader": "action", "image_path": str(source.args[0])})
