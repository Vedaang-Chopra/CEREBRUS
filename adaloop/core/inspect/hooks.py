"""Hooks that read every pass of the shared (looped) layers during one prompt forward."""
from collections.abc import Iterator, Sequence
from contextlib import contextmanager

import torch

from adaloop.schemas.vlm import LoadedVLM


def shared_layers(vlm: LoadedVLM) -> list[int]:
    """Indices of the looped layers, from the model config; the last one is where the controller would sit."""
    config = vlm.model.model.language_model.config
    return list(range(config.loop_layer_index_start, config.loop_layer_index_end))


@contextmanager
def record_loop_layers(vlm: LoadedVLM, layers: Sequence[int], visual: torch.Tensor) -> Iterator[dict]:
    """Yield {layer: {"h_last", "h_vis", "attn"}}, each a list with one CPU float32 tensor per pass. Batch 1.

    `visual` (T,) bool marks the image positions of the prompt. `h_last` (D,): layer output at the last prompt
    position. `h_vis` (n_vis, D): layer output at the image positions. `attn` (heads, n_vis): attention of the last
    prompt token on the image positions (needs the eager attention). Cached decode steps (T = 1) are skipped.
    """
    language_model = vlm.model.model.language_model
    rows = visual.cpu().nonzero().flatten()  # (n_vis,)
    record = {i: {"h_last": [], "h_vis": [], "attn": []} for i in layers}
    handles = []

    def state_hook(store):
        def hook(module, args, output):
            if output.shape[1] == 1:
                return
            assert output.shape[0] == 1 and output.shape[1] == len(visual), f"one prompt of {len(visual)} tokens"
            store["h_last"].append(output[0, -1].detach().float().cpu())
            store["h_vis"].append(output[0, rows.to(output.device)].detach().float().cpu())

        return hook

    def attention_hook(store):
        def hook(module, args, output):
            weights = output[1]  # (1, heads, T_query, T_key)
            if weights is None:
                raise RuntimeError("the attention returned no weights; it needs the eager implementation")
            if weights.shape[2] == 1:
                return
            if weights.shape[3] != len(visual):
                raise RuntimeError(f"attention keys {weights.shape[3]} do not match the prompt {len(visual)}")
            store["attn"].append(weights[0, :, -1][:, rows.to(weights.device)].detach().float().cpu())

        return hook

    for i in layers:
        layer = language_model.layers[i]
        handles.append(layer.register_forward_hook(state_hook(record[i])))
        handles.append(layer.self_attn.register_forward_hook(attention_hook(record[i])))
    try:
        yield record
    finally:
        for handle in handles:
            handle.remove()
