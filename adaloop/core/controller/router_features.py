"""CPU feature blocks for upfront routing, without loading the VLM."""
import hashlib
import json
from collections.abc import Mapping, Sequence
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd


def router_feature_blocks(grid: pd.DataFrame, questions: Mapping[tuple, str],
                          token_ids: Mapping[tuple, Sequence[int]], sizes: Mapping[tuple, tuple[int, int]],
                          embedding: np.ndarray, train_split: str = "ctrl_train") -> dict[tuple, dict[str, np.ndarray]]:
    """Build task, metadata and mean-question blocks; vocabularies come from training items only."""
    if "test" in set(grid["split"]) or ("fit_split" in grid and "test" in set(grid["fit_split"])):
        raise ValueError("test split is not allowed for the compute router")
    split_col = "fit_split" if "fit_split" in grid else "split"
    full = grid[grid["k"] == 1.0].sort_values(["benchmark", "item_id", "R"])
    items = full.drop_duplicates(["benchmark", "item_id"])
    train = items[items[split_col] == train_split]
    if train.empty:
        raise ValueError("no router training items")
    tasks = sorted(train["benchmark"].unique())
    types = sorted(train.loc[train["benchmark"] == "gqa", "question_type"].fillna("").unique())
    out = {}
    for row in items.itertuples(index=False):
        key = (row.benchmark, row.item_id)
        ids = np.asarray(token_ids[key], dtype=int)
        if not len(ids):
            raise ValueError(f"question has no tokens: {key}")
        width, height = sizes[key]
        if width <= 0 or height <= 0 or row.n_vis_full <= 0 or row.n_txt <= 0:
            raise ValueError(f"nonpositive image dimensions or token counts: {key}")
        task = np.array([row.benchmark == name for name in tasks], dtype=np.float32)
        kind = np.array([row.benchmark == "gqa" and row.question_type == name for name in types], dtype=np.float32)
        meta = np.concatenate((np.log([1 + len(ids), 1 + len(questions[key]), row.n_vis_full, row.n_txt]),
                               [width, height, np.log(width / height)], kind)).astype(np.float32)
        out[key] = {"task": task, "meta": meta, "question": embedding[ids].astype(np.float32).mean(axis=0)}
    return out


def embedding_from_cache(model_id: str, embedding_key: str) -> np.ndarray:
    """Read only the decoder embedding tensor from locally cached safetensors."""
    from huggingface_hub import snapshot_download
    from safetensors import safe_open

    folder = Path(snapshot_download(model_id, local_files_only=True))
    index = json.loads((folder / "model.safetensors.index.json").read_text())
    weights = index["weight_map"]
    if embedding_key not in weights:
        keys = [key for key in weights if "embed" in key.lower()]
        raise ValueError(f"embedding key {embedding_key!r} not found; available embed keys: {keys}")
    with safe_open(folder / weights[embedding_key], framework="pt", device="cpu") as handle:
        return handle.get_tensor(embedding_key).float().numpy()


def lazy_image_size(item) -> tuple[int, int]:
    """Read dimensions from encoded bytes or a lazy image file without decoding pixels."""
    from datasets import Image as DatasetImage
    from PIL import Image

    source = item.__dict__.get("_image", item.__dict__.get("image"))
    if hasattr(source, "args") and len(source.args) == 2:
        data, index = source.args
        raw = data.cast_column("image", DatasetImage(decode=False))[index]["image"]
        image_source = BytesIO(raw["bytes"]) if raw.get("bytes") is not None else raw["path"]
        with Image.open(image_source) as image:
            return image.size
    if source is not None and not callable(source):
        return source.size
    raise ValueError(f"cannot read lazy image size for {item.benchmark}/{item.item_id}")


def load_router_features(grid: pd.DataFrame, items: Sequence, model_id: str, cache: str | Path,
                         cache_config: dict) -> dict[tuple, dict[str, np.ndarray]]:
    """Build or reuse keyed feature blocks, invalidated by config, questions, dimensions and grid metadata."""
    from transformers import AutoProcessor

    if "test" in set(grid["split"]) or ("fit_split" in grid and "test" in set(grid["fit_split"])):
        raise ValueError("test split is not allowed for the compute router")
    lookup = {(item.benchmark, item.item_id): item for item in items}
    rows = grid[grid["k"] == 1.0].sort_values(["benchmark", "item_id", "R"]).drop_duplicates(["benchmark", "item_id"])
    keys = list(zip(rows["benchmark"], rows["item_id"]))
    missing = [key for key in keys if key not in lookup]
    if missing:
        raise ValueError(f"missing {len(missing)} router items, first: {missing[0]}")
    sizes = {key: lazy_image_size(lookup[key]) for key in keys}
    questions = {key: lookup[key].question for key in keys}
    metadata = rows[["benchmark", "item_id", "split", "question_type", "n_vis_full", "n_txt"]].fillna("").to_json(orient="split")
    fit = rows["fit_split"].tolist() if "fit_split" in rows else []
    payload = [model_id, cache_config, metadata, fit, [questions[k] for k in keys], [sizes[k] for k in keys]]
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()
    cache = Path(cache)
    if cache.is_file():
        with np.load(cache, allow_pickle=False) as saved:
            if str(saved["config_hash"].item()) == digest and list(zip(saved["benchmark"], saved["item_id"])) == keys:
                return {key: {name: saved[name][i] for name in ("task", "meta", "question")}
                        for i, key in enumerate(keys)}
    processor = AutoProcessor.from_pretrained(model_id, local_files_only=True)
    tokenizer = processor.tokenizer
    ids = {key: tokenizer(questions[key], return_tensors="pt", add_special_tokens=False)["input_ids"].squeeze(0).tolist()
           for key in keys}
    blocks = router_feature_blocks(grid, questions, ids, sizes, embedding_from_cache(model_id, cache_config["embedding_key"]))
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, config_hash=np.array(digest), benchmark=np.array([k[0] for k in keys]),
                        item_id=np.array([k[1] for k in keys]),
                        **{name: np.stack([blocks[key][name] for key in keys]) for name in ("task", "meta", "question")})
    return blocks
