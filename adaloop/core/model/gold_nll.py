"""Teacher-forced score of a gold answer after R passes: target tokens and their log-probs."""
from collections.abc import Mapping, Sequence

import torch
from torch.nn import functional as F

from adaloop.core.model.inference import END, token_id
from adaloop.core.model.prompting import append_ids
from adaloop.schemas.vlm import LoadedVLM


def gold_targets(grader: str, answers: Sequence[str], scored_graders: Sequence[str]) -> list[str]:
    """The gold answer strings to score; [] when the grader has no single string the model should write."""
    if grader not in scored_graders:
        return []
    # multiple choice: answers[0] is the letter the prompt asks for; answers[1], if present, is the option's text
    found = answers[:1] if grader == "mc" else answers
    return list(dict.fromkeys(a.strip() for a in found if a.strip()))


def target_ids(vlm: LoadedVLM, answer: str, lead: str) -> list[int]:
    """Token ids of `lead + answer`, then <|end_message|>: what a reply of exactly this answer generates."""
    ids = vlm.processor.tokenizer(lead + answer, add_special_tokens=False)["input_ids"]
    return [*ids, token_id(vlm, END)]


@torch.inference_mode()
def teacher_forced_logp(vlm: LoadedVLM, inputs: Mapping, ids: Sequence[int]) -> torch.Tensor:
    """Log-prob (n,) of each of the n target ids given the prompt and the ids before it, at the current R.

    One forward without a KV cache over prompt + ids[:-1]; the loop count is the one set by `set_loops`.
    """
    longer = append_ids(inputs, list(ids[:-1]))
    out = vlm.model(**longer, use_cache=False, logits_to_keep=len(ids))
    log_p = F.log_softmax(out.logits[0].float(), dim=-1)  # (n, V): positions T-1 .. T+n-2
    assert log_p.shape[0] == len(ids), f"{log_p.shape[0]} logit rows for {len(ids)} target tokens"
    target = torch.tensor(list(ids), device=log_p.device)
    return log_p.gather(1, target[:, None])[:, 0].cpu()
