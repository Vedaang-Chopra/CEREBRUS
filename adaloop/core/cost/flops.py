"""Analytic FLOPs (2 per multiply-add) for the looped VLM. Cost model: docs/DEC3_MVP.md §6.

Counts the matrix products, short convolutions and attention products of the transformers `inkling2_loop` code.
Left out: norms, softmax, activations, router top-k, block and message attention residuals beyond their parameters.
Weights are counted as run: the NVFP4/MXFP8 experts of the checkpoint are dequantized to bf16 on load.
`n_out` is every generated token, thinking and markers included (result rows: `n_out_tokens`). Thinking length may
change with R, so it is logged per row (`n_think_tokens`).
A forced answer (thinking budget, core/model/budget.py) runs the vision tower and the prompt forward a second time over
`n_reprefill_tokens`; pass that to `flops_total` as `n_reprefill`.
The KV cache size of a row (`kv_cache_bytes`) is memory, not FLOPs; it lives here because it uses the same layout.
"""
import re
from collections.abc import Sequence

from transformers import PreTrainedModel

from adaloop.schemas.cost import CostParams

REF_R = 3  # loop count of the reference cost (DEC3 §6); a definition, not a tunable
BF16_BYTES = 2  # the model is loaded in bf16 (core/model/load.py), so cached keys and values are bf16


def cost_params(model: PreTrainedModel) -> CostParams:
    """Count active parameters per part from parameter shapes; works for sharded and meta-device models."""
    text, vision = model.config.text_config, model.config.vision_config
    sliding = [kind == "hybrid_sliding" for kind in text.layer_types]
    heads = [text.swa_num_attention_heads if s else text.num_attention_heads for s in sliding]
    head_dims = [text.swa_head_dim if s else text.head_dim for s in sliding]
    kv_heads = [text.swa_num_key_value_heads if s else text.num_key_value_heads for s in sliding]
    expert_share = text.num_experts_per_tok / text.n_routed_experts

    parts = dict.fromkeys(
        ["embed", "prelude", "core", "core_message", "coda", "lm_head", "vit_patch", "vit_layers", "vit_projector"], 0
    )
    for name, param in model.named_parameters():
        n = param.numel()
        layer = re.search(r"language_model\.layers\.(\d+)\.", name)
        if "embed_tokens." in name:
            parts["embed"] += n if param.ndim > 1 else 0
            continue
        # 1D parameters are norms, scales and biases (elementwise)
        if param.ndim < 2 or "embeddings.position_embedding." in name:
            continue

        if "vision_tower.embeddings.patch_embedding." in name:
            parts["vit_patch"] += n
        elif "vision_tower.layers." in name:
            parts["vit_layers"] += n
        elif "vision_tower.merger." in name:
            parts["vit_projector"] += n
        elif "message_input." in name:
            parts["core_message"] += n
        elif "final_input." in name:
            parts["coda"] += n
        elif "lm_head." in name:
            parts["lm_head"] += n
        elif layer:
            i = int(layer.group(1))
            if "experts." in name:
                n = round(n * expert_share)
            elif name.endswith("relative_position_bias.proj"):
                n *= heads[i]  # (d_rel, rel_extent) bank, multiplied once per head
            if "message_gate." in name:
                parts["core_message"] += n
            elif i < text.loop_layer_index_start:
                parts["prelude"] += n
            elif i < text.loop_layer_index_end:
                parts["core"] += n
            else:
                parts["coda"] += n
        else:
            raise ValueError(f"cost_params does not know where parameter {name} {tuple(param.shape)} runs")

    empty = [part for part, n in parts.items() if n == 0]
    if empty:
        raise ValueError(f"no parameters found for {empty}; module names differ from the expected model")

    return CostParams(
        **parts,
        core_start=text.loop_layer_index_start,
        core_end=text.loop_layer_index_end,
        attn_dims=tuple(h * d for h, d in zip(heads, head_dims)),
        attn_windows=tuple(text.sliding_window_size if s else None for s in sliding),
        kv_dims=tuple(h * d for h, d in zip(kv_heads, head_dims)),
        vit_n_layers=vision.num_hidden_layers,
        vit_hidden=vision.hidden_size,
        vit_merge=vision.spatial_merge_size,
    )


def _causal_pairs(n: int, window: int | None) -> int:
    """Query-key pairs of causal attention over n tokens."""
    if window is None or n <= window:
        return n * (n + 1) // 2
    return window * (window + 1) // 2 + (n - window) * window


def _attention(params: CostParams, layers: range, n_tokens: int) -> int:
    """Q·K and attention·V over one run of `layers`: 4 FLOPs per pair per (head, head_dim) entry."""
    return sum(4 * params.attn_dims[i] * _causal_pairs(n_tokens, params.attn_windows[i]) for i in layers)


def _through_pass(params: CostParams, n_tokens: int, p: int) -> int:
    """Prelude plus the first p core passes."""
    if p < 1:
        raise ValueError(f"loop passes must be >= 1, got {p}")
    dense = params.prelude + p * params.core + (p - 1) * params.core_message
    prelude = range(0, params.core_start)
    core = range(params.core_start, params.core_end)
    return 2 * n_tokens * dense + _attention(params, prelude, n_tokens) + p * _attention(params, core, n_tokens)


def _coda(params: CostParams, n_tokens: int) -> int:
    layers = range(params.core_end, len(params.attn_dims))
    return 2 * n_tokens * params.coda + _attention(params, layers, n_tokens)


def flops_prefill(params: CostParams, n_tokens: int, R: int) -> int:
    """Prompt forward at R passes, without lm_head (counted with the first output token in `flops_decode`)."""
    return _through_pass(params, n_tokens, R) + _coda(params, n_tokens)


def flops_partial(params: CostParams, n_tokens: int, p: int) -> int:
    """Prompt forward stopped after pass p (no coda)."""
    return _through_pass(params, n_tokens, p)


def flops_readout(params: CostParams, n_tokens: int) -> int:
    """Coda over the prompt plus lm_head at one position: the extra cost of reading logits at a pass."""
    return _coda(params, n_tokens) + 2 * params.lm_head


def flops_features(params: CostParams, n_tokens: int, n_vis: int, n_heads: int, hidden: int) -> dict[str, int]:
    """Extra cost of one pass's controller features on a prompt of n_tokens.

    `flops_readout`: coda + lm_head, needed by entropy, kl_prev and top1_prob (nothing extra when the pass is the
    last one, which reads out anyway). `flops_state`: delta_norm (two norms and a difference) and the visual
    attention mass (a sum over n_vis weights per head). `h_last` is a copy.
    """
    return {"flops_readout": flops_readout(params, n_tokens), "flops_state": 5 * hidden + n_vis * n_heads}


def flops_decode(params: CostParams, n_out: int, ctx: int, R: int) -> int:
    """n_out cached steps after a prompt of ctx tokens; every step runs all R passes and lm_head."""
    if R < 1:
        raise ValueError(f"loop passes must be >= 1, got {R}")
    dense = params.prelude + R * params.core + (R - 1) * params.core_message + params.coda + params.lm_head
    total = 2 * n_out * dense
    for i, (dim, window) in enumerate(zip(params.attn_dims, params.attn_windows)):
        passes = R if params.core_start <= i < params.core_end else 1
        keys = sum(ctx + step if window is None else min(ctx + step, window) for step in range(1, n_out + 1))
        total += 4 * dim * passes * keys
    return total


def flops_vit(params: CostParams, image_grid_thw: Sequence[Sequence[int]]) -> int:
    """Vision tower and projector on the full image(s); independent of how many tokens are kept later."""
    total = 0
    for row in image_grid_thw:  # (t, h, w) in language-model image tokens; a (n_images, 3) tensor works
        t, h, w = (int(x) for x in row)
        n_tokens = t * h * w
        n_patches = n_tokens * params.vit_merge**2
        seq = n_patches + 1  # one class token per image
        total += 2 * (n_patches * params.vit_patch + seq * params.vit_layers + n_tokens * params.vit_projector)
        total += 4 * params.vit_n_layers * params.vit_hidden * seq**2  # not causal: seq^2 pairs
    return total


def flops_total(
    params: CostParams, n_tokens: int, n_out: int, R: int, image_grid_thw: Sequence[Sequence[int]],
    n_reprefill: int = 0,
) -> dict[str, int]:
    """Cost of one answer. n_tokens is the prompt length after pruning (text + kept visual tokens).

    `n_out` is every generated token; `n_reprefill` > 0 adds a forced answer's second vision and prompt forward.
    """
    parts = {
        "flops_vit": flops_vit(params, image_grid_thw),
        "flops_prefill": flops_prefill(params, n_tokens, R),
        "flops_decode": flops_decode(params, n_out, n_tokens, R),
    }
    if n_reprefill:
        parts["flops_reprefill"] = flops_vit(params, image_grid_thw) + flops_prefill(params, n_reprefill, R)
    parts["flops_total"] = sum(parts.values())
    return parts


def kv_cache_bytes(params: CostParams, n_tokens: int, R: int) -> int:
    """Bytes of the decoder's cached keys and values after the prefill of one n_tokens prompt at R passes.

    Every core layer has R caches (one per pass), prelude and coda layers one. A sliding layer keeps its last
    window - 1 tokens. Counts K and V only: each cache also holds four short-convolution states of fixed size (not per
    token). Per item: a batch holds this for every row at its padded length. Past the window, a sliding layer's kept
    K, V are still a view of the whole prefill tensor, so the allocator holds more until the next step.
    """
    if R < 1:
        raise ValueError(f"loop passes must be >= 1, got {R}")
    total = 0
    for i, (dim, window) in enumerate(zip(params.kv_dims, params.attn_windows)):
        copies = R if params.core_start <= i < params.core_end else 1
        kept = n_tokens if window is None else min(n_tokens, window - 1)
        total += copies * kept * dim
    return 2 * BF16_BYTES * total  # 2: keys and values


def kv_mb(params: CostParams, row: dict) -> float:
    """MB (1e6 bytes) of one answer row's cache at the end of generation: `kv_cache_bytes` over prompt + generated tokens.

    The last generated token is never fed back, so it is not cached. A forced answer ends with the cache of its second
    prefill plus the answer tokens.
    """
    if (row.get("n_reprefill_tokens") or 0) > 0:
        n_prompt, n_generated = row["n_reprefill_tokens"], row["n_answer_tokens"]
    else:
        n_prompt, n_generated = row["n_input"], row["n_out_tokens"]
    return kv_cache_bytes(params, int(n_prompt) + max(int(n_generated) - 1, 0), int(row["R"])) / 1e6


def row_flops(params: CostParams, row: dict) -> dict[str, int | float]:
    """`flops_total` of one result row plus its compression step (`flops_compression`, included in the total).

    The vision tower runs on the row's `grid_hw` (the full image for post-ViT methods, smaller for `lowres`);
    the decoder runs on `n_input`, the prompt after compression.

    Also returns `kv_cache_bytes` (not FLOPs) at the end of the first prefill, over `n_input`. A forced row's second
    prefill builds a new cache over `n_reprefill_tokens`, and decoding grows it; neither is in the column.
    `kv_mb` is the cache at the end of the answer (`kv_mb`), which has both.
    """
    height, width = row["grid_hw"]
    parts = flops_total(params, row["n_input"], row["n_out_tokens"], row["R"], [(1, height, width)],
                        n_reprefill=row.get("n_reprefill_tokens", 0))
    parts["flops_compression"] = row["compression_flops"]
    parts["flops_total"] += row["compression_flops"]
    parts["kv_cache_bytes"] = kv_cache_bytes(params, row["n_input"], row["R"])
    parts["kv_mb"] = kv_mb(params, row)
    return parts


def cost_ref(params: CostParams, n_tokens_full: int, n_out: int, image_grid_thw: Sequence[Sequence[int]]) -> int:
    """Total FLOPs with all visual tokens (k = 1.0) at R = 3."""
    return flops_total(params, n_tokens_full, n_out, REF_R, image_grid_thw)["flops_total"]


def flops_multi_image(params: CostParams, n_tokens: int, n_out: int, R: int,
                      image_grid_thw: Sequence[Sequence[int]], flops_selector: int = 0) -> dict[str, int]:
    """Count multiple image vision passes, one decoder sequence, and selector work."""
    if flops_selector < 0:
        raise ValueError(f"flops_selector must be non-negative, got {flops_selector}")
    parts = {"flops_vit": flops_vit(params, image_grid_thw),
             "flops_selector": flops_selector,
             "flops_prefill": flops_prefill(params, n_tokens, R),
             "flops_decode": flops_decode(params, n_out, n_tokens, R)}
    parts["flops_total"] = sum(parts.values())
    return parts
