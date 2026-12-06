"""Decoder-only models (Qwen2.5-0.5B-Instruct) fine-tuned with LoRA.

The parts that differ from the seq2seq models (Flan-T5) in src/train.py:
  * the input text of src/inputs.py goes into the user turn of the model's chat template;
    the comment is the assistant's answer, ended by the end-of-turn token (<|im_end|>);
  * one sequence per example = prompt + answer, and the loss is on the answer tokens only
    (prompt and padding labels are -100);
  * the base model is frozen; only LoRA adapters are trained and saved (a few MB);
  * generation pads on the left (the answer must follow the prompt directly) and is plain
    greedy decoding: the model's own generation config samples (temperature, top-p,
    repetition penalty) and is replaced, so decoding is the same as for Flan-T5.
"""

from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig


def load_causal(source: str | Path, cfg: dict, trainable: bool):
    """(model, tokenizer). `source` is the hub name (new run: fresh LoRA adapters) or a
    checkpoint folder holding adapters (resume, or evaluation of best/). The base weights
    are loaded in fp32; mixed precision, when used, comes from autocast as for Flan-T5."""
    base = AutoModelForCausalLM.from_pretrained(cfg["model"], dtype=torch.float32)
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"])
    if str(source) == cfg["model"]:
        model = get_peft_model(base, LoraConfig(task_type="CAUSAL_LM", **cfg["lora"]))
        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
        n_all = sum(p.numel() for p in model.parameters())
        print(f"LoRA: {n_train:,} trainable parameters of {n_all:,} ({n_train / n_all:.2%})")
    else:
        model = PeftModel.from_pretrained(base, source, is_trainable=trainable)
    return model, tokenizer


def prompt_ids(tokenizer, source: str, cfg: dict) -> list[int]:
    """Token ids of the chat prompt for one input text (truncated to max_source_tokens)."""
    ids = tokenizer(source, add_special_tokens=False)["input_ids"]
    if len(ids) > cfg["max_source_tokens"]:
        source = tokenizer.decode(ids[:cfg["max_source_tokens"]])
    text = tokenizer.apply_chat_template([{"role": "user", "content": source}], add_generation_prompt=True,
                                         tokenize=False)
    return tokenizer(text, add_special_tokens=False)["input_ids"]


def encode_causal(tokenizer, sources: list[str], targets: list[str], cfg: dict) -> dict[str, torch.Tensor]:
    """One training batch: prompt + answer + <|im_end|>, padded on the right; labels -100
    everywhere except on the answer and its end token."""
    sequences, labels = [], []
    for source, target in zip(sources, targets):
        prompt = prompt_ids(tokenizer, source, cfg)
        answer = tokenizer(target, add_special_tokens=False)["input_ids"][:cfg["max_target_tokens"]]
        answer = answer + [tokenizer.eos_token_id]  # <|im_end|>: the model learns to stop
        sequences.append(prompt + answer)
        labels.append([-100] * len(prompt) + answer)
    width = max(map(len, sequences))
    pad = lambda rows, value: torch.tensor([r + [value] * (width - len(r)) for r in rows])
    return {"input_ids": pad(sequences, tokenizer.pad_token_id),
            "attention_mask": pad([[1] * len(s) for s in sequences], 0),
            "labels": pad(labels, -100)}


@torch.no_grad()
def generate_causal(model, tokenizer, sources: list[str], cfg: dict, device: torch.device,
                    dtype: torch.dtype | None) -> list[str]:
    """Greedy answers to the prompts (left padding), decoded without the prompt."""
    model.eval()
    settings = GenerationConfig(**{"do_sample": False, **cfg["generation"]}, pad_token_id=tokenizer.pad_token_id,
                                eos_token_id=[tokenizer.eos_token_id, tokenizer.pad_token_id])
    comments, size = [], 2 * cfg["batch_size"]
    for start in range(0, len(sources), size):
        prompts = [prompt_ids(tokenizer, s, cfg) for s in sources[start:start + size]]
        width = max(map(len, prompts))
        input_ids = torch.tensor([[tokenizer.pad_token_id] * (width - len(p)) + p for p in prompts], device=device)
        attention = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p in prompts], device=device)
        with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
            out = model.generate(input_ids=input_ids, attention_mask=attention, generation_config=settings)
        comments += tokenizer.batch_decode(out[:, width:], skip_special_tokens=True)
    return [c.strip() for c in comments]
