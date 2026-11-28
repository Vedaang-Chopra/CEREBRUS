"""A few items saved next to a run, so a notebook can show them without loading the datasets."""
import json
from collections.abc import Sequence
from pathlib import Path

from adaloop.schemas.items import Item


def save_preview(items: Sequence[Item], folder: str | Path, name: str) -> Path:
    """Write `<name>.json` (every item without its image) and `<name>.jpg` (the first item's image)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    fields = ("item_id", "image_id", "benchmark", "split", "question", "answers", "question_type")
    rows = [{**{field: getattr(item, field) for field in fields}, "image_size": list(item.image.size)}
            for item in items]
    items[0].image.convert("RGB").save(folder / f"{name}.jpg")
    path = folder / f"{name}.json"
    path.write_text(json.dumps(rows, indent=1))
    return path


def load_preview(folder: str | Path, name: str) -> list[dict]:
    """The rows `save_preview` wrote; the first row also gets `image_path`."""
    rows = json.loads((Path(folder) / f"{name}.json").read_text())
    rows[0]["image_path"] = str(Path(folder) / f"{name}.jpg")
    return rows
