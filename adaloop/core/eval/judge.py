"""LLM judge: one yes / no decision per (question, gold answers, prediction), read off the next-token logits.

`judge` is the `judge` block of configs/judge.yaml.
"""
from collections.abc import Sequence

import torch

from utils.hashing import config_hash

# what decides a label; a change here re-judges every row
LABEL_KEYS = ("model_id", "revision", "dtype", "system", "user", "yes_tokens", "no_tokens")


def judge_hash(judge: dict) -> str:
    """Hash of the judge settings a label depends on."""
    return config_hash({key: judge[key] for key in LABEL_KEYS})


def judge_prompt(tokenizer, judge: dict, question: str, answers: Sequence[str], pred: str) -> str:
    """The full chat prompt of one decision; repeated gold answers are listed once."""
    user = judge["user"].format(question=question, answers=" | ".join(dict.fromkeys(map(str, answers))), pred=pred)
    messages = [{"role": "system", "content": judge["system"]}, {"role": "user", "content": user}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def word_ids(tokenizer, words: Sequence[str]) -> list[int]:
    """The token id of each word; a word that is not exactly one token is refused."""
    ids = []
    for word in words:
        encoded = tokenizer.encode(word, add_special_tokens=False)
        if len(encoded) != 1:
            raise ValueError(f"judge answer word {word!r} is {len(encoded)} tokens, needs 1")
        ids.append(encoded[0])
    return ids


@torch.inference_mode()
def judge_batch(model, tokenizer, prompts: Sequence[str], judge: dict) -> list[dict]:
    """One forward pass over left-padded prompts: label, yes / no logits and the raw argmax token of each."""
    yes_ids, no_ids = word_ids(tokenizer, judge["yes_tokens"]), word_ids(tokenizer, judge["no_tokens"])
    tokenizer.padding_side = "left"  # so position -1 is the last real token of every prompt
    batch = tokenizer(list(prompts), return_tensors="pt", padding=True, add_special_tokens=False)
    ids, mask = batch["input_ids"].to(model.device), batch["attention_mask"].to(model.device)  # (B, T)
    positions = (mask.cumsum(-1) - 1).clamp(min=0)  # padding does not count
    logits = model(input_ids=ids, attention_mask=mask, position_ids=positions, use_cache=False,
                   logits_to_keep=1).logits[:, -1].float()  # (B, V)
    yes, no = logits[:, yes_ids].amax(-1), logits[:, no_ids].amax(-1)  # (B,)
    p_yes = torch.sigmoid(yes - no)  # softmax over the two
    raw = logits.argmax(-1)  # greedy next token over the whole vocabulary
    return [{"label": "yes" if y > n else "no", "yes_logit": y, "no_logit": n, "p_yes": p,
             "raw_token_id": token, "raw_output": tokenizer.decode([token])}
            for y, n, p, token in zip(yes.tolist(), no.tolist(), p_yes.tolist(), raw.tolist())]
