"""Multi-turn inputs by re-feeding: every turn is a fresh prompt of the whole history.

No KV cache is carried across turns. In a left-padded batch, rows that finish early are stepped on until the longest row
ends, and the model measures token distances and short convolutions by cache index (docs/01_looping/modeling_code.md): a
carried cache would hold those pad steps inside the history, and an attention mask does not take them out of the index.

The chat template renders an earlier assistant turn as `<|message_model|><|content_text|>{content}<|end_message|>
<|content_model_end_sampling|>`, which is what the prefill plus the generated tokens spell, so the re-fed prompt repeats
the generated tokens (checked per row: `history_exact`). The image is part of turn 1 only.
"""
from collections.abc import Mapping, Sequence

import torch
from PIL import Image
from transformers import BatchFeature

from adaloop.core.eval.extract import prefill_answer_text
from adaloop.core.model.inference import END_SAMPLING
from adaloop.core.model.prompting import append_ids
from adaloop.schemas.vlm import LoadedVLM

END_MESSAGE = "<|end_message|>"


def history_answer(raw_output: str, prefill: str | None) -> str:
    """The content of the assistant turn: the prefill's answer text plus the generated text up to the first stop."""
    text = raw_output.split(END_MESSAGE)[0].split(END_SAMPLING)[0]
    return prefill_answer_text(prefill) + text


def conversation_messages(system: str | None, history: Sequence[tuple[str, str]], question: str,
                          image: Image.Image) -> list[dict]:
    """Chat messages for the next question after `history` [(question, assistant content)]; image in the first turn."""
    def text(role: str, content: str) -> dict:
        return {"role": role, "content": [{"type": "text", "text": content}]}

    messages = [] if system is None else [text("system", system)]
    for earlier, answer in history:
        messages += [text("user", earlier), text("assistant", answer)]
    messages.append(text("user", question))
    first_user = next(message for message in messages if message["role"] == "user")
    first_user["content"].insert(0, {"type": "image", "image": image})
    return messages


def prepare_conversation(vlm: LoadedVLM, history: Sequence[tuple[str, str]], question: str, image: Image.Image,
                         prefill: str | None, system: str | None, reasoning_effort: float | str) -> BatchFeature | dict:
    """`prepare_inputs` for a conversation (full visual tokens); with no history the same inputs as `prepare_inputs`."""
    inputs = vlm.processor.apply_chat_template(
        conversation_messages(system, history, question, image), reasoning_effort=reasoning_effort,
        add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt",
    ).to(vlm.model.device)
    if prefill is not None:
        ids = vlm.processor.tokenizer(prefill, add_special_tokens=False)["input_ids"]
        inputs.update(append_ids(inputs, ids))
    return inputs


def interleaved_content(text: str, images: Sequence[Image.Image]) -> list[dict]:
    """User content with each image at its "<image>" marker; if the counts differ, all images first, then the text."""
    parts = text.split("<image>")
    if len(parts) - 1 != len(images):
        return [*({"type": "image", "image": image} for image in images), {"type": "text", "text": text}]
    content = [{"type": "text", "text": parts[0]}]
    for image, after in zip(images, parts[1:]):
        content += [{"type": "image", "image": image}, {"type": "text", "text": after}]
    return [part for part in content if part["type"] == "image" or part["text"]]


def prepare_multi_image(vlm: LoadedVLM, text: str, images: Sequence[Image.Image], prefill: str | None,
                        system: str | None, reasoning_effort: float | str) -> BatchFeature | dict:
    """`prepare_inputs` for one user turn with several images."""
    messages = [{"role": "user", "content": interleaved_content(text, images)}]
    if system is not None:
        messages.insert(0, {"role": "system", "content": [{"type": "text", "text": system}]})
    inputs = vlm.processor.apply_chat_template(
        messages, reasoning_effort=reasoning_effort, add_generation_prompt=True, tokenize=True, return_dict=True,
        return_tensors="pt",
    ).to(vlm.model.device)
    if prefill is not None:
        ids = vlm.processor.tokenizer(prefill, add_special_tokens=False)["input_ids"]
        inputs.update(append_ids(inputs, ids))
    return inputs


def with_kept_vision(inputs: Mapping, packed: Mapping, image_token_id: int) -> dict:
    """The conversation prompt around turn 1's compressed image: as many placeholders as `packed` kept, its features.

    All placeholders are the same id and the model packs positions, so which ones stay does not matter.
    """
    vision = packed["mm_encoder_outputs"]
    n_vis = len(vision["image"].pooler_output[0])
    input_ids = inputs["input_ids"]  # (1, T)
    image_mask = input_ids[0] == image_token_id
    if int(image_mask.sum()) < n_vis:
        raise ValueError(f"prompt has {int(image_mask.sum())} image placeholders, the kept image has {n_vis}")
    keep = ~image_mask | (torch.cumsum(image_mask, 0) <= n_vis)
    return {"input_ids": input_ids[:, keep], "attention_mask": inputs["attention_mask"][:, keep],
            "mm_encoder_outputs": vision}


def prepare_turns(vlm: LoadedVLM, turns: Sequence[tuple[str, str, Sequence[Image.Image]]], prefill: str | None,
                  system: str | None, reasoning_effort: float | str) -> BatchFeature | dict:
    """`prepare_inputs` for a given conversation: (role, text, images) turns, a turn's images before its text."""
    messages = [] if system is None else [{"role": "system", "content": [{"type": "text", "text": system}]}]
    messages += [{"role": role, "content": [*({"type": "image", "image": image} for image in images),
                                            {"type": "text", "text": text}]} for role, text, images in turns]
    inputs = vlm.processor.apply_chat_template(
        messages, reasoning_effort=reasoning_effort, add_generation_prompt=True, tokenize=True, return_dict=True,
        return_tensors="pt",
    ).to(vlm.model.device)
    if prefill is not None:
        ids = vlm.processor.tokenizer(prefill, add_special_tokens=False)["input_ids"]
        inputs.update(append_ids(inputs, ids))
    return inputs
