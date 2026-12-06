"""Test-set predictions of a trained checkpoint (the best/ folder of a training run).

The model writes one comment per test row from the same input text as in training: the
input settings (engine / concept blocks, token limits) are read from the run's config.json,
so an ablation checkpoint gets the inputs it was trained with. Decoding is the same for
every model: training.generation of the current config (greedy, at most 128 new tokens).

Generation is the slow part, so predictions are cached in the predictions folder of the
evaluation (git-ignored) and reused as long as the checkpoint, the input settings, the
decoding and the test rows are unchanged.
"""

import json
from pathlib import Path

import pandas as pd
import torch

from src.engine_features import KEY
from src.train import autocast_dtype, generate_comments, load_model, pick_device, to_texts


def system_name(checkpoint: Path) -> str:
    """Name of a model in the tables: its run folder (".../flan-t5-base_lr0.0001/best")."""
    return checkpoint.parent.name if checkpoint.name == "best" else checkpoint.name


def run_settings(checkpoint: Path, config: dict, generation: dict | None = None) -> dict:
    """The training settings of the run (inputs, token limits, batch size, precision), with
    the decoding settings of the current config (or `generation`, for the decoding ablation).
    Runs without a config.json (none from src/train.py) fall back to the current training config."""
    path = checkpoint.parent / "config.json"
    settings = json.loads(path.read_text()) if path.exists() else dict(config["training"])
    if not path.exists():
        print(f"warning: {path} not found, using the input settings of the current config")
    return {**settings, "generation": generation or config["training"]["generation"]}


def _fingerprint(checkpoint: Path, settings: dict, test: pd.DataFrame) -> dict:
    """What the cached predictions depend on: the weights (file sizes and times), the
    input and decoding settings, and the test rows."""
    weights = sorted(checkpoint.glob("*.safetensors"))  # full model, or LoRA adapters
    return {"checkpoint": str(checkpoint.resolve()),
            "weights": [[w.name, w.stat().st_size, w.stat().st_mtime] for w in weights],
            "inputs": settings["inputs"], "max_source_tokens": settings["max_source_tokens"],
            "generation": settings["generation"], "precision": settings.get("precision", "auto"), "n_rows": len(test),
            "first_key": list(map(str, test.iloc[0][KEY])), "last_key": list(map(str, test.iloc[-1][KEY]))}


def predict_checkpoint(checkpoint: Path, test: pd.DataFrame, config: dict, cache_dir: Path,
                       generation: dict | None = None, name: str | None = None) -> list[str]:
    """Generated comments of a checkpoint for every test row (cached). `generation`/`name`:
    another decoding and the system name it is cached under (decoding ablation)."""
    settings = run_settings(checkpoint, config, generation)
    name = name or system_name(checkpoint)
    cache, meta_path = cache_dir / f"{name}.generations.parquet", cache_dir / f"{name}.generations.json"
    fingerprint = _fingerprint(checkpoint, settings, test)
    if cache.exists() and meta_path.exists() and json.loads(meta_path.read_text()) == fingerprint:
        print(f"{name}: cached predictions")
        return pd.read_parquet(cache)["prediction"].tolist()

    device = pick_device("auto")  # whatever the run was trained on
    dtype = autocast_dtype(settings.get("precision", "auto"), device)  # fp16 only for a run trained in fp16 (Qwen)
    model, tokenizer = load_model(checkpoint, settings, trainable=False)
    model.to(device)
    sources, _ = to_texts(test, settings)
    print(f"{name}: generating {len(sources):,} comments on {device} {dtype or 'fp32'} ...")
    if settings["generation"].get("do_sample"):
        torch.manual_seed(config["seed"])  # sampling: the same draws on a rerun (same hardware)
    predictions = generate_comments(model, tokenizer, sources, settings, device, dtype)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    cache_dir.mkdir(parents=True, exist_ok=True)
    test[KEY].assign(prediction=predictions).to_parquet(cache)
    meta_path.write_text(json.dumps(fingerprint, indent=1))
    return predictions
