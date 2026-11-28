"""Verifiers of the offline agentic tasks: GUI actions (AndroidControl) and zoom calls (V*).

Action strings: click(x,y), long_press(x,y) on a 0-1000 scale, scroll(down|up|left|right), type("..."),
open_app("..."), navigate_back(), navigate_home(), wait(). Scroll direction is the data's own: where one moves in the
content (scroll down shows what is below; the finger swipes up).
"""
import re
from collections.abc import Mapping, Sequence

from adaloop.core.eval.extra_scorers import grade

POINT_ACTIONS = ("click", "long_press")
TEXT_ACTIONS = {"input_text": "text", "open_app": "app_name"}  # data action type -> its argument
BARE_ACTIONS = ("wait", "navigate_back", "navigate_home")
DIRECTIONS = ("up", "down", "left", "right")
WRITTEN = {"input_text": "type"}  # the name in the answer format, where it differs from the data's
ACTION = re.compile(r"\b(click|long_press|scroll|type|input_text|open_app|wait|navigate_back|navigate_home)\b"
                    r"\s*(?:\((.*)\))?", re.IGNORECASE | re.DOTALL)
ZOOM = re.compile(r"\bzoom\s*\(([^)]*)\)", re.IGNORECASE)
NUMBER = re.compile(r"\d+(?:\.\d+)?|\.\d+")


def format_action(action: Mapping, width: int, height: int) -> str:
    """A recorded action (pixel coordinates) as the answer format writes it; used for the teacher-forced history."""
    kind = action["action_type"]
    name = WRITTEN.get(kind, kind)
    if kind in POINT_ACTIONS:
        return f"{name}({round(action['x'] / width * 1000)},{round(action['y'] / height * 1000)})"
    if kind == "scroll":
        return f"{name}({action['direction']})"
    if kind in TEXT_ACTIONS:
        return f'{name}("{action[TEXT_ACTIONS[kind]]}")'
    if kind in BARE_ACTIONS:
        return f"{name}()"
    raise ValueError(f"unknown action type {kind!r}")


def _plain(text: str) -> str:
    """Lower case, single spaces, without surrounding quotes or a final period."""
    return " ".join(text.lower().split()).strip(" \"'`“”‘’.")


def parse_action(pred: str | None) -> dict | None:
    """The first action written in `pred` as {"type" (the data's name), "args" (raw text)}; None if there is none."""
    found = ACTION.search(pred or "")
    if not found:
        return None
    kind = found.group(1).lower()
    return {"type": "input_text" if kind == "type" else kind, "args": (found.group(2) or "").strip()}


def grade_action(parsed: Mapping | None, action: Mapping, box: Sequence[float] | None) -> float:
    """1.0 if the type matches and: the point is in `box` (left, top, right, bottom as fractions) for click and
    long_press; the direction matches for scroll; the normalised string matches for type and open_app."""
    kind = action["action_type"]
    if parsed is None or parsed["type"] != kind:
        return 0.0
    args = parsed["args"]
    if kind in POINT_ACTIONS:
        if box is None:
            raise ValueError(f"{kind} without a target box")
        return grade("point", args, [str(value) for value in box])
    if kind == "scroll":
        return float(_plain(args) == action["direction"])
    if kind in TEXT_ACTIONS:
        return float(_plain(args) == _plain(action[TEXT_ACTIONS[kind]]))
    return 1.0


def gold_crop(boxes: Sequence[Sequence[float]], size: tuple[int, int], pad: float,
              min_side: int) -> tuple[int, int, int, int]:
    """(x1, y1, x2, y2) pixels: the box around all `boxes` (x, y, w, h), each side times `pad` and at least `min_side`,
    centred on it and shifted to stay inside the image of `size` (width, height)."""
    spans = []
    for axis in (0, 1):
        low = min(box[axis] for box in boxes)
        high = max(box[axis] + box[axis + 2] for box in boxes)
        if low < 0 or high > size[axis] or high <= low:
            raise ValueError(f"target boxes {boxes} do not fit an image of size {size}: expected x, y, w, h pixels")
        side = min(size[axis], round(max((high - low) * pad, min_side)))
        start = min(max(0, round((low + high - side) / 2)), size[axis] - side)
        spans.append((start, start + side))
    return spans[0][0], spans[1][0], spans[0][1], spans[1][1]


def format_zoom(crop: Sequence[int], size: tuple[int, int]) -> str:
    """The zoom call of a pixel crop, 0-1000."""
    return "zoom({},{},{},{})".format(*(round(1000 * value / size[i % 2]) for i, value in enumerate(crop)))


def parse_zoom(pred: str | None) -> tuple[float, float, float, float] | None:
    """(x1, y1, x2, y2) as fractions from "zoom(x1,y1,x2,y2)" in 0-1000; None unless it is a box inside the image."""
    found = ZOOM.search(pred or "")
    numbers = [float(n) / 1000.0 for n in NUMBER.findall(found.group(1))] if found else []
    if len(numbers) != 4 or max(numbers) > 1.0 or numbers[2] <= numbers[0] or numbers[3] <= numbers[1]:
        return None
    return tuple(numbers)


def check_zoom(zoom: Sequence[float] | None, boxes: Sequence[Sequence[float]], size: tuple[int, int],
               area_cap: float) -> dict:
    """zoom_contains (every target box inside the zoom, to half a 0-1000 step), zoom_area (share of the image) and
    zoom_hit (contains and area <= `area_cap`). No zoom: False, None, False."""
    if zoom is None:
        return {"zoom_contains": False, "zoom_area": None, "zoom_hit": False}
    x1, y1, x2, y2 = zoom
    width, height = size
    slack = 0.0005
    contains = all(x1 - slack <= x / width and y1 - slack <= y / height and (x + w) / width <= x2 + slack
                   and (y + h) / height <= y2 + slack for x, y, w, h in boxes)
    area = (x2 - x1) * (y2 - y1)
    return {"zoom_contains": contains, "zoom_area": area, "zoom_hit": contains and area <= area_cap}
