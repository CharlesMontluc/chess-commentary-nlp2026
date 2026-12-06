"""Helpers for training on Kaggle (notebooks/kaggle_train.ipynb).

Kaggle sessions end after 12 hours and only /kaggle/working is kept, as the output of the
notebook version. To go on in a new session, the previous version's output is attached as an
input; `restore_runs` copies its run folders back into /kaggle/working, so a finished run is
skipped (done.json), an unfinished one resumes from its last/, and the new version's output
again holds every run.
"""

import json
import shutil
from pathlib import Path

DATA_FILES = ("engine_features.parquet", "truncate/train.parquet", "drop/val.parquet")


def find_data(input_root: Path) -> Path:
    """The processed data among the inputs: the archive colab_data.tar.gz, or the folder it
    was unpacked into (Kaggle may unpack uploaded archives)."""
    for folder in sorted(p.parent for p in input_root.rglob("engine_features.parquet")):
        if all((folder / f).exists() for f in DATA_FILES):
            return folder
    archives = sorted(input_root.rglob("colab_data.tar.gz"))
    if archives:
        return archives[0]
    raise FileNotFoundError(f"no colab_data.tar.gz nor unpacked data under {input_root}")


def run_progress(run: Path) -> float:
    """How far a run folder got: inf when finished, else the last step it logged (0 if none)."""
    if (run / "done.json").exists():
        return float("inf")
    log = run / "log.jsonl"
    steps = [json.loads(line)["step"] for line in log.read_text().splitlines()] if log.exists() else []
    return float(max(steps, default=0))


def restore_runs(input_root: Path, runs_dir: Path) -> dict[str, Path]:
    """Copy every run folder found under `input_root` (a folder with a config.json and a run's
    files) into `runs_dir`. When several inputs hold the same run, the most advanced copy wins.
    Runs already in `runs_dir` are left alone. Returns {run name: copied from}."""
    found: dict[str, Path] = {}
    for config in input_root.rglob("config.json"):
        run = config.parent
        if not any((run / f).exists() for f in ("log.jsonl", "last", "done.json")):
            continue  # a model's config.json (inside best/ or last/), not a run folder
        if run.name not in found or run_progress(run) > run_progress(found[run.name]):
            found[run.name] = run
    restored = {}
    for name, source in sorted(found.items()):
        if not (runs_dir / name).exists():
            shutil.copytree(source, runs_dir / name)
            restored[name] = source
    return restored
