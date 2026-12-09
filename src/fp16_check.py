"""Is fp16 mixed precision numerically safe for the decoder-only model (Qwen + LoRA)?

Run on the GPU before training (notebooks/kaggle_train.ipynb):
    python -m src.fp16_check --section training_qwen
Exit code 0 = safe: train with --precision fp16; 3 = not safe: train in fp32.

Check: on the first validation batches, the loss in fp16 autocast must be finite and within
`--tolerance` (relative) of the fp32 loss, and one fp16 backward pass with loss scaling must
give finite gradients. During training, src/train.py also stops an fp16 run on non-finite
losses (exit code 3), so a later overflow is caught too.
"""

import argparse
import math
from pathlib import Path

import torch

from src.train import (NONFINITE_EXIT, enable_gradient_checkpointing, encode, load_model, load_rows, micro_batches,
                       pick_device, to_texts)
from src.utils import DEFAULT_CONFIG, load_config


def compare_precisions(model, tokenizer, sources: list[str], targets: list[str], cfg: dict,
                       device: torch.device) -> dict:
    """fp32 and fp16 losses on the same micro-batches (the training's micro-batch size), and
    whether fp16 gradients are finite. Batches go to the GPU one at a time."""
    size = micro_batches(cfg)[0]
    batches = [encode(tokenizer, sources[i:i + size], targets[i:i + size], cfg) for i in range(0, len(sources), size)]
    on_device = lambda b: {k: v.to(device) for k, v in b.items()}
    model.eval()
    fp32, fp16 = [], []
    with torch.no_grad():
        for b in batches:
            b = on_device(b)
            fp32.append(model(**b).loss.item())
            with torch.autocast(device.type, dtype=torch.float16):
                fp16.append(model(**b).loss.item())
    model.train()
    scaler = torch.amp.GradScaler(device.type)
    with torch.autocast(device.type, dtype=torch.float16):
        loss = model(**on_device(batches[0])).loss
    scaler.scale(loss).backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    finite_grads = bool(grads) and all(torch.isfinite(g).all() for g in grads)  # scaled: inf here = overflow
    model.zero_grad()
    rel = max(abs(a - b) / abs(a) for a, b in zip(fp32, fp16))
    return {"fp32_losses": fp32, "fp16_losses": fp16, "max_relative_difference": rel,
            "finite": all(map(math.isfinite, fp32 + fp16)), "finite_grads": finite_grads}


def is_safe(report: dict, tolerance: float) -> bool:
    """fp16 is safe: finite losses and gradients, and a relative loss difference within the tolerance."""
    return report["finite"] and report["finite_grads"] and report["max_relative_difference"] <= tolerance


def main() -> None:
    """Command line: compare fp16 and fp32 losses and gradients on a few batches and print the verdict."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default=DEFAULT_CONFIG, type=Path)
    parser.add_argument("--section", default="training_qwen")
    parser.add_argument("--batches", type=int, default=4, help="micro-batches compared")
    parser.add_argument("--tolerance", type=float, default=0.01, help="max relative loss difference fp16 vs fp32")
    args = parser.parse_args()
    config = load_config(args.config)
    cfg = {**config["training"], **config[args.section]}
    device = pick_device(cfg["device"])
    model, tokenizer = load_model(cfg["model"], cfg)  # fresh LoRA adapters, as at the start of training
    model.to(device)
    enable_gradient_checkpointing(model, cfg)  # as in training
    rows = load_rows("val", {**cfg, "limit_val": args.batches * micro_batches(cfg)[0]}, config)
    sources, targets = to_texts(rows, cfg)
    report = compare_precisions(model, tokenizer, sources, targets, cfg, device)
    print({k: [round(x, 4) for x in v] if isinstance(v, list) else v for k, v in report.items()})
    if is_safe(report, args.tolerance):
        print("fp16 is safe: train with --precision fp16")
    else:
        print("fp16 is NOT safe: train in fp32")
        raise SystemExit(NONFINITE_EXIT)


if __name__ == "__main__":
    main()
