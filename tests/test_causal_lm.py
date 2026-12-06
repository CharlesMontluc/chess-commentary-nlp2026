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


def _tiny_run_config(tmp_path, precision: str, max_steps: int) -> dict:
    config = load_config()
    config["training"] = {**CFG, "precision": precision, "device": "cpu", "batch_size": 4, "limit_train": 64,
                          "limit_val": 4, "max_steps": max_steps, "eval_every": 1000, "save_every": 1000,
                          "output_dir": str(tmp_path), "run_name": f"tiny_{precision}"}
    return config


@pytest.fixture
def needs_data():
    from src.utils import REPO_ROOT

    if not (REPO_ROOT / "data" / "processed" / "truncate" / "train.parquet").exists():
        pytest.skip("processed data not available")


def test_fp16_training_scales_the_loss_and_saves_the_scaler(tokenizer, tmp_path, needs_data):
    import json

    from src.train import train

    model = get_peft_model(tiny_qwen(tokenizer), LoraConfig(task_type="CAUSAL_LM", **QWEN["lora"]))
    run = train(_tiny_run_config(tmp_path, "fp16", 12), model=model, tokenizer=tokenizer)
    state = torch.load(run / "last" / "state.pt", weights_only=False)
    assert state["scaler"] is not None and state["scaler"]["scale"] > 0
    log = [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines()]
    first = log[0]
    assert first["step"] == 10 and "loss_scale" in first and first["nonfinite_losses"] == 0
    assert math.isfinite(first["train_loss"])
    assert all(math.isfinite(e["val_loss"]) for e in log if "val_loss" in e)


def test_non_finite_losses_stop_the_run_with_their_exit_code(tokenizer, tmp_path, needs_data, monkeypatch):
    import src.train as train_module

    real = train_module.batch_loss
    monkeypatch.setattr(train_module, "batch_loss", lambda *a, **k: real(*a, **k) * float("nan"))
    model = get_peft_model(tiny_qwen(tokenizer), LoraConfig(task_type="CAUSAL_LM", **QWEN["lora"]))
    with pytest.raises(SystemExit) as stop:
        train_module.train(_tiny_run_config(tmp_path, "fp16", 40), model=model, tokenizer=tokenizer)
    assert stop.value.code == train_module.NONFINITE_EXIT


def test_fp16_is_refused_for_t5(tmp_path, needs_data):
    from src.train import train

    config = load_config()
    config["training"] = {**config["training"], "precision": "fp16", "device": "cpu", "output_dir": str(tmp_path)}
    with pytest.raises(SystemExit, match="fp16"):
        train(config, model=object(), tokenizer=object())


def test_fp16_check_compares_the_two_precisions(tokenizer):
    from src.fp16_check import compare_precisions, is_safe

    model = get_peft_model(tiny_qwen(tokenizer), LoraConfig(task_type="CAUSAL_LM", **QWEN["lora"]))
    sources = ["comment on this chess move | move: 2. Nf3", "comment on this chess move | move: 9... Qxf2#"] * 2
    report = compare_precisions(model, tokenizer, sources, ["Develops.", "Mate!"] * 2, {**CFG, "batch_size": 8},
                                torch.device("cpu"))  # micro-batches of 8 / grad_accum_steps (4) = 2 rows
    assert len(report["fp32_losses"]) == len(report["fp16_losses"]) == 2
    assert report["finite"] and report["finite_grads"]
    assert report["max_relative_difference"] < 0.05
    assert all(p.grad is None or not p.grad.any() for p in model.parameters())  # gradients cleared
    assert not is_safe({**report, "finite_grads": False}, 1.0) and not is_safe(report, -1.0)


def test_generation_accepts_a_sampling_decoding(tokenizer):
    model = tiny_qwen(tokenizer)
    cfg = {**CFG, "generation": {"do_sample": True, "top_p": 0.9, "top_k": 0, "max_new_tokens": 4}}
    torch.manual_seed(0)
    first = generate_causal(model, tokenizer, ["comment on this chess move"], cfg, torch.device("cpu"), None)
    torch.manual_seed(0)
    assert generate_causal(model, tokenizer, ["comment on this chess move"], cfg, torch.device("cpu"), None) == first


def test_accumulated_micro_batches_give_the_full_batch_gradient(tokenizer):
    """Qwen settings (4 micro-batches, gradient checkpointing) give the step of one batch of 4."""
    from src.train import accumulate_gradients, enable_gradient_checkpointing, micro_batches

    sources = ["comment on this chess move | move: 2. Nf3", "move: 9... Qxf2#", "move: 3. Bb5", "move: 1. e4"]
    targets = ["Develops.", "Mate in one, the end of a long and sad game!", "The Ruy Lopez.", "Best by test."]
    cfg = {**CFG, "batch_size": 4}
    assert micro_batches(cfg) == (1, 4) and cfg["gradient_checkpointing"]
    grads = []
    for parts in ([encode_causal(tokenizer, sources, targets, cfg)],
                  [encode_causal(tokenizer, [s], [t], cfg) for s, t in zip(sources, targets)]):
        lora = LoraConfig(task_type="CAUSAL_LM", **{**QWEN["lora"], "lora_dropout": 0.0})  # no randomness
        model = get_peft_model(tiny_qwen(tokenizer), lora)
        torch.manual_seed(1)
        for p in model.parameters():  # LoRA B starts at zero: give it values so every gradient is tested
            if p.requires_grad:
                p.data.normal_(0, 0.1)
        enable_gradient_checkpointing(model, cfg)
        model.train()
        loss = accumulate_gradients(model, parts, cfg, torch.device("cpu"), None, torch.amp.GradScaler("cpu", enabled=False))
        grads.append((loss.item(), [p.grad.clone() for p in model.parameters() if p.requires_grad]))
    (full_loss, full), (acc_loss, acc) = grads
    assert math.isclose(full_loss, acc_loss, rel_tol=1e-5)
    assert all(torch.allclose(a, b, atol=1e-6, rtol=1e-4) for a, b in zip(full, acc))
