"""One item of the grounding capture: an item with a gold box."""
from dataclasses import dataclass

from adaloop.schemas.agentic import Call
from adaloop.schemas.items import Item


@dataclass(frozen=True)
class GroundingCase:
    """`boxes` are (x1, y1, x2, y2) fractions of the image. `cfg` is the config the task's rows were made with.

    `call` is the agentic model call (V* direct, AndroidControl step); None: the item goes through the grid's inputs.
    """

    task: str
    item: Item
    boxes: list[tuple[float, float, float, float]]
    pointing: bool
    cfg: dict
    call: Call | None = None
