"""The model calls of the offline agentic tasks (history teacher-forced) and how one answer is graded."""
from adaloop.core.eval.actions import (
    check_zoom,
    format_action,
    format_zoom,
    gold_crop,
    grade_action,
    parse_action,
    parse_zoom,
)
from adaloop.core.eval.extra_scorers import grade
from adaloop.core.model.conversation import history_answer
from adaloop.schemas.agentic import Call
from adaloop.schemas.items import Item


def _gold_reply(text: str, cfg: dict) -> str:
    """The assistant turn of a gold action, written as the model's own replies are re-fed (prefill, space, text)."""
    return history_answer(" " + text, cfg["answer_prefill"])


def android_calls(episode: list[Item], cfg: dict) -> list[Call]:
    """One call per step: the goal, the gold actions so far as assistant turns, the current screenshot only."""
    prompts = cfg["prompts"]
    calls, history = [], []
    for item in episode:
        ask = prompts["next_turn"] if history else prompts["first_turn"].format(goal=item.question)
        turns = [*history, ("user", ask, [item.image])]
        calls.append(Call(item, item.meta["episode_id"], "gold_history", item.meta["step"], turns))
        history += [("user", ask, []),
                    ("assistant", _gold_reply(format_action(item.meta["action"], *item.meta["size"]), cfg), [])]
    return calls


def vstar_calls(item: Item, cfg: dict) -> list[Call]:
    """`direct` (no zoom offered), `zoom` step 1, and `zoom` step 2 after the gold zoom call with its crop."""
    prompts, settings = cfg["prompts"], cfg["agentic"]
    image = item.image
    crop = gold_crop(item.meta["boxes"], image.size, settings["crop_pad"], settings["crop_min_side"])
    offer = ("user", item.question + prompts["zoom_suffix"], [image])
    zoomed = [offer, ("assistant", _gold_reply(format_zoom(crop, image.size), cfg), []),
              ("user", prompts["crop_turn"], [image.crop(crop)])]
    direct = [("user", item.question + prompts["direct_suffix"], [image])]
    return [Call(item, item.item_id, "direct", 1, direct), Call(item, item.item_id, "zoom", 1, [offer]),
            Call(item, item.item_id, "zoom", 2, zoomed)]


def grade_call(call: Call, pred: str | None, cfg: dict) -> dict:
    """The task's row fields of one answer: correct, parsed action and what the table needs."""
    item = call.item
    if item.benchmark == "androidcontrol":
        action, parsed = item.meta["action"], parse_action(pred)
        return {"correct": grade_action(parsed, action, item.meta["box"]), "parsed": parsed,
                "type_correct": float(parsed is not None and parsed["type"] == action["action_type"]),
                "gold_action": format_action(action, *item.meta["size"]), "gold_box": item.meta["box"],
                "goal": item.question}
    zoom = parse_zoom(pred)
    asked = (pred or "").strip().lower().startswith("zoom")
    row = {"correct": grade("mc", pred, list(item.answers), item.meta["choices"]), "answers": list(item.answers),
           "category": item.question_type, "n_choices": len(item.meta["choices"]),
           "parsed": {"type": "zoom", "box": zoom} if asked else {"type": "answer", "text": pred}}
    if (call.mode, call.step) == ("zoom", 1):
        row["asked_zoom"] = asked
        row.update(check_zoom(zoom, item.meta["boxes"], item.meta["size"], cfg["agentic"]["area_cap"]))
    return row
