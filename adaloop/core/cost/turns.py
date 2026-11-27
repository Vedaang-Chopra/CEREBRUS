"""FLOPs of one turn of a conversation: what re-feeding the history runs, and what a carried KV cache would run."""
from adaloop.core.cost.flops import flops_decode, flops_prefill, flops_vit
from adaloop.schemas.cost import CostParams


def turn_flops(params: CostParams, row: dict, n_cached: int, new_image: bool) -> dict[str, int]:
    """Cost of one answer row (n_input, n_out_tokens, R, grid_hw, compression_flops).

    `new_image`: the vision tower and compression ran for this turn. `n_cached`: prompt tokens a carried cache would
    already hold (previous prompt + generated tokens but the last, which is never fed back); 0 without a history.
    Both are the analytic FLOPs formula, not a hardware count:
    - `*_refeed`, "measured (re-feed)": of the tokens that were actually run (prefill of the whole prompt).
    - `*_cached`, "analytic cached (image prefilled once)": not run; prefill of the `n_input - n_cached` new tokens,
      attending to all keys.
    """
    n_input, n_out, R = row["n_input"], row["n_out_tokens"], row["R"]
    if not 0 <= n_cached < n_input:
        raise ValueError(f"cached tokens {n_cached} must be below the prompt length {n_input}")
    height, width = row["grid_hw"]
    vit = flops_vit(params, [(1, height, width)]) if new_image else 0
    compression = row["compression_flops"] if new_image else 0
    full = flops_prefill(params, n_input, R)
    new = full - flops_prefill(params, n_cached, R) if n_cached else full
    decode = flops_decode(params, n_out, n_input, R)
    return {"flops_vit": vit, "flops_compression": compression, "flops_prefill_refeed": full,
            "flops_prefill_cached": new, "flops_decode": decode, "flops_total_refeed": vit + compression + full + decode,
            "flops_total_cached": vit + compression + new + decode}
