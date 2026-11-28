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


@contextmanager
def record_decode_attention(vlm: LoadedVLM, layers: Sequence[int], visual: torch.Tensor, R: int) -> Iterator[dict]:
    """Record the last pass of every forward of one `generate` at R passes, prompt and decode steps. Batch 1.

    `visual` (T,) bool marks the image positions of the prompt. Yields {layer: {"h", "attn", "in_window", "z"}}, one
    entry per forward (step 0: the prompt) in "h" (D,), the layer output at the last position; "attn" (heads, n_vis),
    that position's attention on the image positions; "in_window" (n_vis,) bool, the image positions the layer can see
    from there (sliding layers see the last `sliding_window_size` positions; the others are stored as 0). "z"
    (n_vis, D) is the layer output at the image positions in the prompt forward. "calls": module calls seen.
    """
    language_model = vlm.model.model.language_model
    config = language_model.config
    shared = shared_layers(vlm)
    if not set(layers) <= set(shared):
        raise ValueError(f"layers {list(layers)} are not all shared (looped) layers {shared}")
    rows, T = visual.cpu().nonzero().flatten(), len(visual)  # (n_vis,)
    record = {i: {"h": [], "attn": [], "in_window": [], "z": None, "calls": {"h": 0, "attn": 0}} for i in layers}
    handles = []

    def last_pass(store, name) -> int | None:
        """The forward's step number when this call is its pass R, else None."""
        step, pass_ = divmod(store["calls"][name], R)
        store["calls"][name] += 1
        return step if pass_ == R - 1 else None

    def state_hook(store):
        def hook(module, args, output):
            step = last_pass(store, "h")
            if step is None:
                return
            assert output.shape[0] == 1 and output.shape[1] == (T if step == 0 else 1), f"step {step}: {output.shape}"
            store["h"].append(output[0, -1].detach().float().cpu())
            if step == 0:
                store["z"] = output[0, rows.to(output.device)].detach().float().cpu()

        return hook

    def attention_hook(store, window):
        def hook(module, args, output):
            step = last_pass(store, "attn")
            if step is None:
                return
            weights = output[1]  # (1, heads, T_query, T_key)
            if weights is None:
                raise RuntimeError("the attention returned no weights; it needs the eager implementation")
            length = T + step  # positions seen so far; a sliding cache may hold only the last of them as keys
            offset = length - weights.shape[3]
            if offset < 0:
                raise RuntimeError(f"step {step}: {weights.shape[3]} attention keys for {length} positions")
            columns = rows - offset
            seen = columns >= 0
            if window:
                seen &= rows > length - 1 - window
            attn = torch.zeros(weights.shape[1], len(rows))
            attn[:, seen] = weights[0, :, -1][:, columns[seen].to(weights.device)].detach().float().cpu()
            store["attn"].append(attn)
            store["in_window"].append(seen)

        return hook

    for i in layers:
        layer = language_model.layers[i]
        window = config.sliding_window_size if i in config.local_layer_ids else None
        handles.append(layer.register_forward_hook(state_hook(record[i])))
        handles.append(layer.self_attn.register_forward_hook(attention_hook(record[i], window)))
    try:
        yield record
    finally:
        for handle in handles:
            handle.remove()
