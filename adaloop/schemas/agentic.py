"""One model call of an offline agentic task."""
from dataclasses import dataclass

from PIL import Image

from adaloop.schemas.items import Item


@dataclass(frozen=True)
class Call:
    """One answer to generate: the teacher-forced conversation up to it.

    `turns` are (role, text, images) in order; the images are full size (resized to `res_px` before the processor).
    `mode` is "gold_history" (AndroidControl), "direct" or "zoom" (V*); `step` counts from 1.
    """

    item: Item
    episode_id: str
    mode: str
    step: int
    turns: list[tuple[str, str, list[Image.Image]]]
