"""Numbers derived from the per-pass states, attention and answer logits."""
import torch
from torch.nn import functional as F


def readout(logits: torch.Tensor, top_k: int) -> dict:
    """Per-pass summary of the first-answer-token logits `logits` (R, V) of the R = 1..R runs.

    Same logits as the controller features (`record_first_logits`). `kl_prev` = KL(p_p || p_{p-1}) (NaN at pass 1),
    `kl_last` = KL(p_p || p_R). Entropy and KL in nats.
    """
    log_p = F.log_softmax(logits.float(), dim=-1)  # (R, V)
    p = log_p.exp()
    kl_prev = torch.full((len(logits),), float("nan"))
    kl_prev[1:] = (p[1:] * (log_p[1:] - log_p[:-1])).sum(dim=-1)
    top = p.topk(min(top_k, p.shape[-1]), dim=-1)
    return {"entropy": -(p * log_p).sum(dim=-1), "kl_prev": kl_prev,
            "kl_last": (p * (log_p - log_p[-1:])).sum(dim=-1),
            "top_p": top.values, "top_ids": top.indices}  # (R, top_k)


def attention_summary(attn: torch.Tensor) -> dict:
    """`attn` (R, heads, n_vis): head mean (R, n_vis), mass on the image (R,), entropy over the patches (R,).

    The entropy is of the weights renormalized over the image patches, in nats; log(n_vis) is a uniform map.
    """
    mean = attn.float().mean(dim=1)  # (R, n_vis)
    mass = mean.sum(dim=-1)
    q = mean / mass.clamp(min=1e-12)[:, None]
    return {"attn": mean, "vis_mass": mass, "attn_entropy": -(q * q.clamp(min=1e-12).log()).sum(dim=-1)}


def position_change(h_vis: torch.Tensor) -> dict:
    """`h_vis` (R, n_vis, D): ||h_p - h_{p-1}|| per image position, passes 2..R (R-1, n_vis), also over ||h_{p-1}||."""
    delta = (h_vis[1:] - h_vis[:-1]).norm(dim=-1)
    return {"change": delta, "change_rel": delta / h_vis[:-1].norm(dim=-1).clamp(min=1e-12)}
