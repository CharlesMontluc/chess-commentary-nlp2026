"""Fine-tune a model to write the comment of a chess move: a seq2seq model (Flan-T5,
section `training`) or, with `--section training_qwen`, a decoder-only model with LoRA
adapters (Qwen2.5-0.5B-Instruct; the model-specific parts are in src/causal_lm.py).

Input: the text of src/inputs.py (position, move, engine features, concepts).
Target: the human comment. Loss: token cross-entropy (teacher forcing).
Everything is set in configs/config.yaml (section `training`); a few options can be
overridden on the command line (learning rate for the sweep, output folder on Colab).

A run lives in <output_dir>/<run_name>/:
  last/       model + tokenizer + state.pt (optimizer, scheduler, step, RNG): the resume point
  best/       model + tokenizer with the lowest validation loss so far (used for evaluation)
  config.json the training settings of the run
  log.jsonl   training and validation losses
  val_metrics.json, val_sample.csv
              at the end: the best/ model generates on a fixed sample of validation rows,
              scored with chrF, BLEU, ROUGE-L and the factuality checker (sweep table:
              python -m src.sweep)
  done.json   written when all epochs are done; last/ (2.8 GB for flan-t5-base, mostly the
              optimizer state) is then deleted to save Drive space
Running the same command again resumes from last/ (e.g. after a Colab disconnect) and
continues exactly where it stopped: same data order, same learning-rate schedule.

Run with:  python -m src.train [--lr 3e-4] [--output-dir /content/drive/MyDrive/...]
"""

import argparse
import json
import math
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, get_linear_schedule_with_warmup

from src.causal_lm import encode_causal, generate_causal, load_causal
from src.data import load_examples, load_features
from src.engine_features import KEY
from src.evaluate import claims_table, score_functions
from src.inputs import build_source
from src.utils import DEFAULT_CONFIG, REPO_ROOT, load_config

# Settings that must not change when a run is resumed (the others, e.g. max_steps, may).
NONFINITE_LIMIT = 20  # this many non-finite training losses in a row stop the run (fp16 not safe)
NONFINITE_EXIT = 3    # exit code of such a stop (the Kaggle notebook then reruns in fp32)


def stop_not_finite(message: str) -> None:
    """Stop a run whose numbers overflowed, with its own exit code."""
    print(f"NOT FINITE: {message}", flush=True)
    raise SystemExit(NONFINITE_EXIT)
MUST_MATCH_ON_RESUME = ["model", "data", "inputs", "max_source_tokens", "max_target_tokens", "batch_size",
                        "learning_rate", "weight_decay", "warmup_ratio", "epochs", "limit_train", "kind", "lora", "seed"]


def is_causal(cfg: dict) -> bool:
    """Decoder-only model with LoRA (src/causal_lm.py)? Default: seq2seq (Flan-T5)."""
    return cfg.get("kind", "seq2seq") == "causal"


def micro_batches(cfg: dict) -> tuple[int, int]:
    """(micro-batch size, accumulation steps). batch_size is the effective batch of one optimizer
    step; it is cut into grad_accum_steps micro-batches (to fit the GPU memory), whose gradients
    are summed with token weights, so a step's gradient is the same as with one full batch."""
    steps = int(cfg.get("grad_accum_steps") or 1)
    if steps < 1 or cfg["batch_size"] % steps:
        raise SystemExit(f"grad_accum_steps ({steps}) must divide batch_size ({cfg['batch_size']})")
    return cfg["batch_size"] // steps, steps


def eval_batch_size(cfg: dict) -> int:
    """Batch of the validation loss: two micro-batches (no gradients). The token-weighted mean
    does not depend on it."""
    return 2 * micro_batches(cfg)[0]


def n_loss_tokens(batch: dict[str, torch.Tensor], cfg: dict) -> int:
    """Number of target tokens the model's mean loss is taken over (a causal model predicts each
    token from the previous ones: its labels are shifted by one)."""
    labels = batch["labels"][:, 1:] if is_causal(cfg) else batch["labels"]
    return int((labels != -100).sum())


def enable_gradient_checkpointing(model, cfg: dict) -> None:
    """Recompute activations in the backward pass instead of keeping them (less GPU memory,
    about 30% slower; the gradients are the same). Non-reentrant: works with frozen LoRA bases."""
    if cfg.get("gradient_checkpointing"):
        model.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})


def load_model(source: str | Path, cfg: dict, trainable: bool = True):
    """(model, tokenizer) from the hub name or a checkpoint folder."""
    if is_causal(cfg):
        return load_causal(source, cfg, trainable)
    return AutoModelForSeq2SeqLM.from_pretrained(source), AutoTokenizer.from_pretrained(source)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def subset_games(clean_rows: pd.DataFrame, n_rows: int, seed: int) -> set:
    """Random training games (fixed seed) taken in turn until their clean rows reach n_rows:
    the games of a training subset. Sampling games, not rows, lets the raw-data run use the raw
    rows of the same games (rows would touch most games)."""
    games = np.random.default_rng(seed).permutation(np.sort(clean_rows["game_id"].unique()))
    counts = clean_rows.groupby("game_id").size().reindex(games).to_numpy()
    return set(games[:int(np.searchsorted(np.cumsum(counts), n_rows)) + 1])


def load_rows(split: str, cfg: dict, config: dict) -> pd.DataFrame:
    """The examples of a split (with engine features), as set in the training config.
    data.subset_rows (train only): the rows of a fixed random set of games, chosen on the clean
    rows of the mode with the global seed, so every run with it trains on the same games."""
    data = cfg["data"]
    clean = True if split == "val" else data["clean"]  # validation is always the clean rows
    mode = data["val_mode"] if split == "val" else data["mode"]
    features = load_features(config)
    rows = load_examples(split, clean=clean, mode=mode, config=config, features=features)
    if split == "train" and data.get("subset_rows"):
        clean_rows = rows if clean else load_examples(split, clean=True, mode=mode, config=config, features=features)
        rows = rows[rows["game_id"].isin(subset_games(clean_rows, data["subset_rows"], config["seed"]))]
        rows = rows.reset_index(drop=True)
    return rows.iloc[:cfg["limit_val"] if split == "val" else cfg["limit_train"]].reset_index(drop=True)


def to_texts(rows: pd.DataFrame, cfg: dict) -> tuple[list[str], list[str]]:
    """(input texts, target comments) of some examples."""
    records = rows.to_dict("records")
    sources = [build_source(r, cfg["inputs"]["engine_features"], cfg["inputs"]["concepts"]) for r in records]
    return sources, [r["comment"] for r in records]


def encode(tokenizer, sources: list[str], targets: list[str], cfg: dict) -> dict[str, torch.Tensor]:
    """Tokenize one batch, padded to its longest text. Padding in the labels is set to
    -100 so the loss ignores it."""
    if is_causal(cfg):
        return encode_causal(tokenizer, sources, targets, cfg)
    batch = tokenizer(sources, max_length=cfg["max_source_tokens"], truncation=True, padding=True,
                      return_tensors="pt")
    target_ids = tokenizer(text_target=targets, max_length=cfg["max_target_tokens"], truncation=True,
                           padding=True, return_tensors="pt")["input_ids"]
    target_ids[target_ids == tokenizer.pad_token_id] = -100
    return {"input_ids": batch["input_ids"], "attention_mask": batch["attention_mask"], "labels": target_ids}


def epoch_order(n_rows: int, epoch: int, seed: int) -> np.ndarray:
    """The shuffled row order of an epoch: a function of (seed, epoch) only, so a resumed
    run sees exactly the batches it would have seen."""
    return np.random.default_rng(seed + epoch).permutation(n_rows)


# ---------------------------------------------------------------------------
# Model steps
# ---------------------------------------------------------------------------


def pick_device(name: str = "auto") -> torch.device:
    """The device named in the config, or for "auto": GPU if there is one (CUDA on Colab,
    MPS on a Mac), else CPU."""
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def autocast_dtype(precision: str, device: torch.device) -> torch.dtype | None:
    """bf16 mixed precision on a CUDA GPU ("bf16", or "auto" if the GPU has native bf16), fp16
    when asked ("fp16": decoder-only models only, with loss scaling in the training loop), else
    None = full fp32. T5 activations overflow in fp16, so seq2seq models never use it."""
    if precision == "fp16":
        return torch.float16 if device.type in ("cuda", "cpu") else None  # cpu: tests only
    if device.type != "cuda" or precision == "fp32":
        return None
    # including_emulation=False: torch's default also says yes on GPUs that only emulate bf16
    # (T4, P100: slow); "auto" uses bf16 only where it is native (compute capability 8+: A100, L4)
    if precision == "auto" and not torch.cuda.is_bf16_supported(including_emulation=False):
        return None
    return torch.bfloat16


def batch_loss(model, batch: dict[str, torch.Tensor], device: torch.device, dtype: torch.dtype | None) -> torch.Tensor:
    """Mean token cross-entropy of one batch (the model computes it from `labels`)."""
    batch = {k: v.to(device) for k, v in batch.items()}
    with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
        return model(**batch).loss


def accumulate_gradients(model, parts: list[dict[str, torch.Tensor]], cfg: dict, device: torch.device,
                         dtype: torch.dtype | None, scaler: torch.amp.GradScaler) -> torch.Tensor:
    """Backward pass over the micro-batches of one step. Each micro-batch's mean loss is weighted
    by its share of the step's target tokens, so the summed gradients equal those of the mean
    loss of the whole batch. Returns that mean loss (detached)."""
    counts = [n_loss_tokens(b, cfg) for b in parts]
    loss = torch.zeros((), device=device)
    for part, n in zip(parts, counts):
        part_loss = batch_loss(model, part, device, dtype) * (n / sum(counts))
        scaler.scale(part_loss).backward()  # without fp16 the scaler is off: plain backward
        loss += part_loss.detach()
    return loss


@torch.no_grad()
def validation_loss(model, tokenizer, sources: list[str], targets: list[str], cfg: dict,
                    device: torch.device, dtype: torch.dtype | None) -> float:
    """Token-weighted mean loss over the whole validation set."""
    model.eval()
    total, n_tokens = 0.0, 0
    size = eval_batch_size(cfg)
    for start in range(0, len(sources), size):
        batch = encode(tokenizer, sources[start:start + size], targets[start:start + size], cfg)
        n = n_loss_tokens(batch, cfg)
        total += batch_loss(model, batch, device, dtype).item() * n
        n_tokens += n
    model.train()
    return total / n_tokens


@torch.no_grad()
def generate_comments(model, tokenizer, sources: list[str], cfg: dict, device: torch.device,
                      dtype: torch.dtype | None) -> list[str]:
    """Generate one comment per input text, with the decoding settings of the config."""
    if is_causal(cfg):
        return generate_causal(model, tokenizer, sources, cfg, device, dtype)
    model.eval()
    comments, size = [], 2 * cfg["batch_size"]
    for start in range(0, len(sources), size):
        batch = tokenizer(sources[start:start + size], max_length=cfg["max_source_tokens"], truncation=True,
                          padding=True, return_tensors="pt").to(device)
        with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
            ids = model.generate(**batch, **cfg["generation"])
        comments += tokenizer.batch_decode(ids, skip_special_tokens=True)
    return comments


def val_sample_report(model, tokenizer, val_rows: pd.DataFrame, cfg: dict, config: dict,
                      device: torch.device, dtype: torch.dtype | None) -> tuple[dict, pd.DataFrame]:
    """Generate on a fixed sample of validation rows and score it like the test set
    (src/evaluate.py; no BERTScore). The sample depends only on the seed, so every run of
    a sweep is scored on the same rows. The human comments of these rows are scored too,
    as a reference for the factuality numbers."""
    rng = np.random.default_rng(config["seed"])
    rows = val_rows.iloc[np.sort(rng.choice(len(val_rows), min(cfg["sample_size"], len(val_rows)), replace=False))]
    rows = rows.reset_index(drop=True)
    sources, refs = to_texts(rows, cfg)
    predictions = generate_comments(model, tokenizer, sources, cfg, device, dtype)
    everything = np.arange(len(rows))
    report = {"n_rows": len(rows), "generation": cfg["generation"]}
    for name, texts, references in (("model", predictions, refs), ("human", refs, None)):
        claims, _ = claims_table(texts, rows, config["engine"]["thresholds"])
        report[name] = {metric: fn(everything) for metric, fn in score_functions(texts, references, claims, None).items()}
    sample = rows[list(KEY)].assign(source=sources, reference=refs, prediction=predictions)
    return report, sample


# ---------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------


def save_checkpoint(path: Path, model, tokenizer, state: dict | None = None) -> None:
    """Write a checkpoint folder safely: write to <path>.tmp, then swap it in, so a
    disconnect during the write never leaves a half-written checkpoint as the only one."""
    tmp, old = path.with_name(path.name + ".tmp"), path.with_name(path.name + ".old")
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(tmp)
    tokenizer.save_pretrained(tmp)
    if state is not None:
        torch.save(state, tmp / "state.pt")
    if path.exists():
        path.rename(old)
    tmp.rename(path)
    shutil.rmtree(old, ignore_errors=True)


def resume_folder(run: Path) -> Path | None:
    """The resume checkpoint of a run, if any (last/, or last.old/ if a swap was cut short)."""
    for name in ("last", "last.old"):
        if (run / name / "state.pt").exists():
            return run / name
    return None


def run_name(cfg: dict) -> str:
    """Folder name of a run: from the config, or <model>_lr<learning rate>."""
    return cfg["run_name"] or f"{cfg['model'].split('/')[-1]}_lr{cfg['learning_rate']:g}"


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------


def train(config: dict, model=None, tokenizer=None) -> Path:
    """Train (or resume) the run described by config["training"]; returns the run folder.
    `model`/`tokenizer` can be passed in (tests); otherwise they are loaded from the hub
    or from the resume checkpoint."""
    cfg = config["training"]
    seed = config["seed"] if cfg.get("seed") is None else cfg["seed"]  # training randomness only; the val sample keeps config["seed"]
    run = Path(cfg["output_dir"])
    run = (run if run.is_absolute() else REPO_ROOT / run) / run_name(cfg)
    run.mkdir(parents=True, exist_ok=True)
    if (run / "done.json").exists():
        print(f"{run} is finished: {(run / 'done.json').read_text()}")
        return run
    (run / "config.json").write_text(json.dumps(cfg, indent=1))  # the settings of the run (sweep table)
    device = pick_device(cfg["device"])
    if cfg["precision"] == "fp16" and not is_causal(cfg):
        raise SystemExit("fp16 is for the decoder-only model only: T5 activations overflow in fp16")
    dtype = autocast_dtype(cfg["precision"], device)
    # fp16 needs loss scaling (small gradients underflow in fp16); off = plain fp32/bf16 steps
    scaler = torch.amp.GradScaler(device.type, enabled=dtype == torch.float16)
    torch.manual_seed(seed)

    train_src, train_tgt = to_texts(load_rows("train", cfg, config), cfg)
    val_rows = load_rows("val", cfg, config)
    val_src, val_tgt = to_texts(val_rows, cfg)
    steps_per_epoch = len(train_src) // cfg["batch_size"]  # the last incomplete batch is dropped
    total_steps = cfg["epochs"] * steps_per_epoch           # the schedule ignores max_steps
    stop_at = min(total_steps, cfg["max_steps"] or total_steps)

    resume = resume_folder(run)
    if model is None:
        model, tokenizer = load_model(resume or cfg["model"], cfg)
    model.to(device).train()
    enable_gradient_checkpointing(model, cfg)
    micro, accum = micro_batches(cfg)
    trainable = [p for p in model.parameters() if p.requires_grad]  # all of them, or the LoRA adapters only
    optimizer = torch.optim.AdamW(trainable, lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    scheduler = get_linear_schedule_with_warmup(optimizer, math.ceil(cfg["warmup_ratio"] * total_steps), total_steps)
    state = {"step": 0, "best_val_loss": float("inf"), "config": cfg}
    if resume:
        saved = torch.load(resume / "state.pt", weights_only=False)
        changed = [k for k in MUST_MATCH_ON_RESUME if saved["config"].get(k) != cfg.get(k)]
        if changed:
            raise SystemExit(f"{run} was started with other settings ({changed}): use another run_name")
        optimizer.load_state_dict(saved["optimizer"])
        if saved.get("scaler"):
            scaler.load_state_dict(saved["scaler"])
        scheduler.load_state_dict(saved["scheduler"])
        torch.random.set_rng_state(saved["rng"])
        if torch.cuda.is_available() and saved.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(saved["cuda_rng"])
        state.update(step=saved["step"], best_val_loss=saved["best_val_loss"])
    print(f"run {run} | device {device} {dtype or 'fp32'} | train {len(train_src):,} val {len(val_src):,} | "
          f"{steps_per_epoch:,} steps/epoch, {total_steps:,} in all | batch {cfg['batch_size']} = {accum} x {micro} | "
          + (f"resumed at step {state['step']:,}" if resume else "new run"))

    def log(entry: dict) -> None:
        """Print a log entry and append it to the run's log.jsonl."""
        print(" ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in entry.items()), flush=True)
        with open(run / "log.jsonl", "a") as f:
            f.write(json.dumps(entry) + "\n")

    def checkpoint() -> None:
        """Save the resume checkpoint (last/): weights, optimizer, scheduler, scaler, step and random states."""
        save_checkpoint(run / "last", model, tokenizer, {
            "step": state["step"], "best_val_loss": state["best_val_loss"], "config": cfg,
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict() if scaler.is_enabled() else None,
            "rng": torch.random.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None})

    losses, started, bad_losses, bad_in_a_row = [], time.time(), 0, 0
    logged_at = state["step"]
    limit = cfg.get("time_limit_hours")
    deadline = time.time() + 3600 * limit if limit else None  # e.g. Kaggle's 12-hour sessions
    while state["step"] < stop_at:
        epoch, i = divmod(state["step"], steps_per_epoch)
        rows = epoch_order(len(train_src), epoch, seed)[i * cfg["batch_size"]:(i + 1) * cfg["batch_size"]]
        parts = [encode(tokenizer, [train_src[r] for r in rows[j:j + micro]], [train_tgt[r] for r in rows[j:j + micro]], cfg)
                 for j in range(0, len(rows), micro)]
        loss = accumulate_gradients(model, parts, cfg, device, dtype, scaler)
        scaler.unscale_(optimizer)     # clip the true gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)         # fp16: skipped when a gradient is inf/NaN (the scale is then lowered)
        scaler.update()
        scheduler.step()
        optimizer.zero_grad()
        state["step"] += 1
        if math.isfinite(loss.item()):
            losses.append(loss.item())
            bad_in_a_row = 0
        else:  # an overflow in the forward pass, not just in the gradients
            bad_losses, bad_in_a_row = bad_losses + 1, bad_in_a_row + 1
            if bad_in_a_row >= NONFINITE_LIMIT:
                stop_not_finite(f"{bad_in_a_row} non-finite training losses in a row at step {state['step']:,} "
                                f"({cfg['precision']}); rerun in fp32")

        step, last = state["step"], state["step"] == stop_at
        if step % 50 == 0 or step == 10 or last:  # step 10: an early sec_per_step
            entry = {"step": step, "epoch": epoch, "train_loss": float(np.mean(losses)) if losses else float("nan"),
                     "lr": scheduler.get_last_lr()[0], "sec_per_step": (time.time() - started) / (step - logged_at)}
            if scaler.is_enabled():  # fp16 health: loss scale and non-finite losses so far
                entry.update(loss_scale=scaler.get_scale(), nonfinite_losses=bad_losses)
            log(entry)
            losses, started, logged_at = [], time.time(), step
        if step % cfg["eval_every"] == 0 or last:
            val = validation_loss(model, tokenizer, val_src, val_tgt, cfg, device, dtype)
            if not math.isfinite(val):
                stop_not_finite(f"validation loss {val} at step {step:,} ({cfg['precision']}); rerun in fp32")
            improved = val < state["best_val_loss"]
            if improved:
                state["best_val_loss"] = val
                save_checkpoint(run / "best", model, tokenizer)
            log({"step": step, "val_loss": val, "best_val_loss": state["best_val_loss"], "saved_best": improved})
        if step % cfg["save_every"] == 0 or last:
            checkpoint()
        if deadline is not None and time.time() > deadline and not last:
            if step % cfg["save_every"] != 0:
                checkpoint()
            print(f"time limit ({limit} h) reached at step {step:,} of {total_steps:,}: last/ saved, "
                  "run again to resume", flush=True)
            return run
    print(f"done: step {state['step']:,} of {total_steps:,}, best val loss {state['best_val_loss']:.4f}")
    if state["step"] == total_steps:  # finished: score best/ on the val sample, then free the Drive space
        best = load_model(run / "best", cfg, trainable=False)[0].to(device)
        report, sample = val_sample_report(best, tokenizer, val_rows, cfg, config, device, dtype)
        sample.to_csv(run / "val_sample.csv", index=False)
        (run / "val_metrics.json").write_text(json.dumps(report, indent=1, default=float))
        print("val sample:", {k: round(v, 4) for k, v in report["model"].items() if not k.startswith(("precision_", "coverage_"))})
        (run / "done.json").write_text(json.dumps({"steps": total_steps, "best_val_loss": state["best_val_loss"],
                                                   "config": cfg}, indent=1))
        shutil.rmtree(run / "last")
    return run


def merge(base: dict, over: dict) -> dict:
    """`base` with the keys of `over`; nested dicts are merged key by key."""
    out = dict(base)
    for key, value in over.items():
        out[key] = merge(base[key], value) if isinstance(value, dict) and isinstance(base.get(key), dict) else value
    return out


def ablation_config(training: dict, ablations: dict, name: str) -> dict:
    """The training settings of one ablation run (config section `ablations`): `training`, then
    the shared ablation settings (learning rate, epochs), then the run's own one-factor change."""
    if name not in ablations["runs"]:
        raise SystemExit(f"unknown ablation {name!r}; known: {', '.join(ablations['runs'])}")
    if ablations["learning_rate"] is None:
        raise SystemExit("set ablations.learning_rate in the config (the Flan-T5 sweep winner) first")
    shared = {k: v for k, v in ablations.items() if k not in ("runs", "run_prefix")}
    cfg = merge(merge(training, shared), ablations["runs"][name] or {})
    return {**cfg, "run_name": f"{ablations['run_prefix']}_{name}"}


def main() -> None:
    """Command line: the config file plus a few overrides."""
    parser = argparse.ArgumentParser(description="Fine-tune a model on the chess comments.")
    parser.add_argument("--config", default=DEFAULT_CONFIG, type=Path)
    parser.add_argument("--section", default="training",
                        help="config section, e.g. training_qwen (its keys override those of `training`)")
    parser.add_argument("--ablation", help="one run of the config section `ablations`, e.g. no_engine")
    parser.add_argument("--lr", type=float, help="learning rate (overrides training.learning_rate)")
    parser.add_argument("--model", help="hub name, e.g. google/flan-t5-small for the ablations")
    parser.add_argument("--run-name")
    parser.add_argument("--output-dir", help="folder of the runs, e.g. on Google Drive")
    parser.add_argument("--device", help="auto, cuda, mps or cpu")
    parser.add_argument("--batch-size", type=int, help="e.g. smaller for a local test")
    parser.add_argument("--grad-accum-steps", type=int,
                        help="micro-batches per step (batch-size / this per pass; same effective batch)")
    parser.add_argument("--limit-train", type=int)
    parser.add_argument("--limit-val", type=int)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--precision", choices=["auto", "bf16", "fp16", "fp32"], help="fp16: Qwen only")
    parser.add_argument("--time-limit-hours", type=float,
                        help="stop cleanly after this long (last/ saved; rerun to resume), e.g. for Kaggle sessions")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.ablation:  # learning rate, epochs and the run's one change come from the `ablations` section
        config["training"] = ablation_config(config["training"], config["ablations"], args.ablation)
    elif args.section != "training":  # same data, inputs, validation and decoding; only the listed keys differ
        config["training"] = {**config["training"], **config[args.section]}
    overrides = {"learning_rate": args.lr, "model": args.model, "run_name": args.run_name,
                 "output_dir": args.output_dir, "batch_size": args.batch_size, "grad_accum_steps": args.grad_accum_steps, "device": args.device, "limit_train": args.limit_train,
                 "limit_val": args.limit_val, "max_steps": args.max_steps, "precision": args.precision,
                 "time_limit_hours": args.time_limit_hours}
    config["training"].update({k: v for k, v in overrides.items() if v is not None})
    train(config)


if __name__ == "__main__":
    main()
