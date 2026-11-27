"""Measured size of the KV cache after one prefill, to hold the analytic `kv_cache_bytes` against."""
from collections.abc import Mapping

import torch

from adaloop.core.model.loops import set_loops
from adaloop.schemas.vlm import LoadedVLM


def _bytes(tensor: object) -> int:
    return tensor.numel() * tensor.element_size() if torch.is_tensor(tensor) else 0


@torch.inference_mode()
def measure_kv_bytes(vlm: LoadedVLM, inputs: Mapping, R: int) -> tuple[int, int]:
    """(bytes of cached keys and values, bytes of the convolution states) after the prefill of single-item `inputs`."""
    set_loops(vlm, R)
    out = vlm.model.generate(**inputs, max_new_tokens=1, do_sample=False, use_cache=True, return_dict_in_generate=True)
    cache = out.get("past_key_values")  # newer transformers calls it `cache`
    if cache is None:
        cache = out.get("cache")
    if cache is None:
        raise RuntimeError(f"generate returned no cache; keys: {list(out.keys())}")
    kv = sum(_bytes(getattr(layer, name, None)) for layer in cache.layers for name in ("keys", "values"))
    conv = sum(_bytes(state) for layer in cache.layers for state in getattr(layer, "conv_states", {}).values())
    return kv, conv
