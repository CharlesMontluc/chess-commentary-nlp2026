"""Tests for the decoder-only (Qwen + LoRA) parts, with a tiny random Qwen2 model on CPU.

The real tokenizer is used (it is small); the tests are skipped if it is not cached.
"""

import math

import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer, Qwen2Config, Qwen2ForCausalLM

from src.causal_lm import encode_causal, generate_causal, prompt_ids
from src.utils import load_config

QWEN = load_config()["training_qwen"]
CFG = {**load_config()["training"], **QWEN}


@pytest.fixture(scope="module")
def tokenizer():
    try:
        return AutoTokenizer.from_pretrained(QWEN["model"], local_files_only=True)
    except OSError:
        pytest.skip("Qwen tokenizer not in the local cache")


def tiny_qwen(tokenizer) -> Qwen2ForCausalLM:
    torch.manual_seed(0)
    config = Qwen2Config(vocab_size=len(tokenizer), hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                         num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=512)
    return Qwen2ForCausalLM(config)


def test_loss_only_on_the_answer_and_its_end_token(tokenizer):
    batch = encode_causal(tokenizer, ["comment on this chess move | move: 2. Nf3", "short"], ["Develops.", "OK"], CFG)
    first_prompt = prompt_ids(tokenizer, "comment on this chess move | move: 2. Nf3", CFG)
    answer = tokenizer("Develops.", add_special_tokens=False)["input_ids"] + [tokenizer.eos_token_id]
    labels = batch["labels"][0].tolist()
    assert labels[:len(first_prompt)] == [-100] * len(first_prompt)
    assert labels[len(first_prompt):len(first_prompt) + len(answer)] == answer
    # the shorter sequence is padded on the right, ignored by attention and loss
    n_real = int(batch["attention_mask"][1].sum())
    assert batch["labels"][1, n_real:].eq(-100).all() and batch["attention_mask"][1, n_real:].eq(0).all()
    assert "<|im_start|>assistant" in tokenizer.decode(first_prompt)


def test_lora_trains_only_the_adapters(tokenizer):
    model = get_peft_model(tiny_qwen(tokenizer), LoraConfig(task_type="CAUSAL_LM", **QWEN["lora"]))
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert trainable and all("lora_" in n for n in trainable)
    batch = encode_causal(tokenizer, ["comment on this chess move"], ["A good move."], CFG)
    loss = model(**batch).loss
    assert math.isfinite(loss.item())
    loss.backward()
    assert all(p.grad is None for n, p in model.named_parameters() if n not in trainable)


def test_generation_returns_only_the_new_text(tokenizer):
    model = tiny_qwen(tokenizer)
    cfg = {**CFG, "generation": {"num_beams": 1, "max_new_tokens": 5}}
    sources = ["comment on this chess move | move: 2. Nf3", "x"]  # different lengths: left padding
    out = generate_causal(model, tokenizer, sources, cfg, torch.device("cpu"), None)
    assert len(out) == 2
    assert all("comment on this chess move" not in o and "<|im_start|>" not in o for o in out)


def test_adapter_checkpoint_reloads_the_same_trainable_parameters(tokenizer, tmp_path):
    # resume = adapters saved by save_pretrained, reloaded with is_trainable=True: the optimizer
    # state only lines up if the trainable parameters come back in the same order with the same values
    from peft import PeftModel

    model = get_peft_model(tiny_qwen(tokenizer), LoraConfig(task_type="CAUSAL_LM", **QWEN["lora"]))
    with torch.no_grad():
        for n, p in model.named_parameters():
            if p.requires_grad:
                p.add_(0.01)  # as after some training (lora_B starts at zero)
    model.save_pretrained(tmp_path)
    assert (tmp_path / "adapter_model.safetensors").exists()
    reloaded = PeftModel.from_pretrained(tiny_qwen(tokenizer), tmp_path, is_trainable=True)
    before = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    after = [(n, p) for n, p in reloaded.named_parameters() if p.requires_grad]
    assert [n for n, _ in before] == [n for n, _ in after]
    assert all(torch.equal(a, b) for (_, a), (_, b) in zip(before, after))
