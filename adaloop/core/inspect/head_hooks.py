"""Hooks for the Stage B capture: last-token states of the looped layers, per-head outputs and image attention."""
from collections.abc import Iterator, Sequence
from contextlib import contextmanager

import torch

from adaloop.core.inspect.hooks import shared_layers
from adaloop.schemas.vlm import LoadedVLM


@contextmanager
def record_pass_internals(vlm: LoadedVLM, state_layers: Sequence[int], head_layer: int,
                          visual: torch.Tensor) -> Iterator[dict]:
    """Yield {"states": {layer: []}, "head_out": [], "head_attn": []}, one entry per pass of every prompt forward.

    Batch 1, CPU float32, in call order (several `generate` calls just append). Cached decode steps (T = 1) are
    skipped. `states[layer]` (D,): that layer's output at the last prompt position. `head_out` (heads, head_dim): the
    input of `head_layer`'s o_proj at that position, split by head (before o_proj's sigmoid gate and linear).
    `head_attn` (heads, n_vis): that layer's attention of the last prompt token on the image positions (`visual`, (T,)
    bool); needs the eager attention.
    """
    if not set(state_layers) | {head_layer} <= set(shared_layers(vlm)):
        raise ValueError(f"layers {sorted({*state_layers, head_layer})} must be looped layers {shared_layers(vlm)}")
    layers = vlm.model.model.language_model.layers
    attention = layers[head_layer].self_attn
    rows = visual.cpu().nonzero().flatten()  # (n_vis,)
    record = {"states": {i: [] for i in state_layers}, "head_out": [], "head_attn": []}

    def state_hook(store):
        def hook(module, args, output):
            if output.shape[1] == 1:
                return
            assert output.shape[0] == 1 and output.shape[1] == len(visual), f"one prompt of {len(visual)} tokens"
            store.append(output[0, -1].detach().float().cpu())

        return hook

    def head_hook(module, args):
        merged = args[0]  # (1, T, heads * head_dim)
        if merged.shape[1] == 1:
            return
        record["head_out"].append(merged[0, -1].detach().float().cpu().view(attention.num_heads, attention.head_dim))

    def attention_hook(module, args, output):
        weights = output[1]  # (1, heads, T_query, T_key)
        if weights is None:
            raise RuntimeError("the attention returned no weights; it needs the eager implementation")
        if weights.shape[2] == 1:
            return
        if weights.shape[3] != len(visual):
            raise RuntimeError(f"attention keys {weights.shape[3]} do not match the prompt {len(visual)}")
        record["head_attn"].append(weights[0, :, -1][:, rows.to(weights.device)].detach().float().cpu())

    handles = [layers[i].register_forward_hook(state_hook(record["states"][i])) for i in state_layers]
    handles.append(attention.o_proj.register_forward_pre_hook(head_hook))
    handles.append(attention.register_forward_hook(attention_hook))
    try:
        yield record
    finally:
        for handle in handles:
            handle.remove()


def head_attention_stats(attn: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """From attention on the image patches (heads, n_vis): (mass (heads,), entropy (heads,)).

    mass = sum of the head's weights on the image patches (the rest went to text and the attention sink).
    entropy = -sum q_i ln q_i in nats, q_i = a_i / mass: the spread over the patches only, whatever the mass is.
    0 = one patch, ln(n_vis) = uniform. NaN for a head with no mass on the image.
    """
    mass = attn.sum(dim=-1)  # (heads,)
    entropy = torch.special.entr(attn / mass[:, None]).sum(dim=-1)  # mass 0 gives 0/0 = NaN
    return mass, entropy
