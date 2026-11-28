"""The image of one GQA / TextVQA item read from the local Hugging Face cache only: no download, nothing written."""
from io import BytesIO
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import constants
from PIL import Image


def _cached_files(repo: str, pattern: str) -> list[Path]:
    """Files of a cached dataset repo whose snapshot path matches `pattern` (broken links are left out)."""
    folder = Path(constants.HF_HUB_CACHE) / f"datasets--{repo.replace('/', '--')}" / "snapshots"
    return sorted(p for p in folder.glob(f"*/{pattern}") if p.exists())


def _row(files: list[Path], key: str, value: str, column: str):
    """`column` of the first row whose `key` equals `value` (compared as text), or None."""
    for path in files:
        keys = [str(v) for v in pq.read_table(path, columns=[key])[key].to_pylist()]
        if value in keys:
            return pq.read_table(path, columns=[column])[column][keys.index(value)].as_py()
    return None


def cached_image(benchmark: str, split_name: str, item_id: str, cfg: dict) -> Image.Image | None:
    """The RGB image of a "gqa" or "textvqa" item, or None when its files are not cached here.

    `split_name` is the dataset's own split (`hf_split`), not dev / ctrl_train.
    """
    if benchmark not in ("gqa", "textvqa"):
        return None
    source = cfg["benchmarks"][benchmark]["source"]
    if benchmark == "gqa":
        bcfg = cfg["benchmarks"][benchmark]
        questions = _cached_files(source, f"{bcfg['questions_config']}/{split_name}-*.parquet")
        image_id = _row(questions, "id", item_id, "imageId")
        images = _cached_files(source, f"{bcfg['images_config']}/{split_name}-*.parquet")
        data = None if image_id is None else _row(images, "id", image_id, "image")
    else:
        data = _row(_cached_files(source, f"data/{split_name}-*.parquet"), "question_id", item_id, "image")
    return None if data is None else Image.open(BytesIO(data["bytes"])).convert("RGB")
