"""Helpers for training on Kaggle (notebooks/kaggle_train.ipynb).

Kaggle sessions end after 12 hours and only /kaggle/working is kept, as the output of the
notebook version. To go on in a new session, the previous version's output is attached as an
input; `restore_runs` copies its run folders back into /kaggle/working, so a finished run is
skipped (done.json), an unfinished one resumes from its last/, and the new version's output
again holds every run.
"""

import json
import os
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

NONFINITE_EXIT = 3  # = src.train.NONFINITE_EXIT (not imported: this module must not load torch)
PROGRESS = ("run ", "step ", "done", "time limit", "NOT FINITE", "val sample", "Traceback", "Error", "error",
            "LoRA", "fp16", "rescored")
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
    """Copy every run folder found under `input_root` in a `runs/` folder (the output of an
    earlier version of the notebook: a folder with a config.json and a run's files) into
    `runs_dir`. Runs uploaded as datasets (not in a `runs/` folder) are left to `find_run`. When several inputs hold the same run, the most advanced copy wins.
    Runs already in `runs_dir` are left alone. Returns {run name: copied from}."""
    found: dict[str, Path] = {}
    for config in input_root.rglob("config.json"):
        run = config.parent
        if run.parent.name != "runs" or not any((run / f).exists() for f in ("log.jsonl", "last", "done.json")):
            continue  # a model's config.json (inside best/ or last/), not a run folder
        if run.name not in found or run_progress(run) > run_progress(found[run.name]):
            found[run.name] = run
    restored = {}
    for name, source in sorted(found.items()):
        if not (runs_dir / name).exists():
            shutil.copytree(source, runs_dir / name)
            restored[name] = source
    return restored


def find_run(input_root: Path, run_name: str) -> Path | None:
    """A finished run uploaded as a dataset (e.g. the final Flan-T5 run from Google Drive): the
    folder holding best/ and the run's config.json, found by the run name (folder name) or, if
    Kaggle renamed the folder, by the model and learning rate in its config.json."""
    candidates = [p.parent.parent for p in input_root.rglob("best/config.json") if (p.parent.parent / "config.json").exists()]
    for run in candidates:
        if run.name == run_name:
            return run
    model, _, lr = run_name.partition("_lr")
    for run in candidates:
        cfg = json.loads((run / "config.json").read_text())
        if cfg.get("model", "").split("/")[-1] == model and f"{cfg.get('learning_rate'):g}" == lr:
            return run
    return None


@dataclass
class Job:
    """One command of the queue (or a function giving it, called at launch: for arguments known
    only then). "{hours}" in the command is replaced, at launch, by the time left in the session. `fallback` runs instead when the command stops on non-finite numbers.
    `ready`: the job waits until it returns True (e.g. its models are trained). Jobs of the same
    `group` never run at the same time (evaluations share caches). `min_hours`: the session time
    a job needs to start (default: the queue's)."""
    name: str
    cmd: list[str] | Callable[[], list[str]]
    fallback: "Job | None" = None
    ready: Callable[[], bool] | None = None
    group: str | None = None
    min_hours: float | None = None


def run_queue(jobs: list[Job], gpus: list[str], log_dir: Path, hours_left: Callable[[], float],
              min_hours: float = 0.5, poll: float = 30.0, echo: Callable[[str], None] = print) -> dict[str, int | None]:
    """Run the jobs, at most one per GPU at a time (CUDA_VISIBLE_DEVICES): each free GPU takes
    the first pending job that can start. Returns {job name: exit code}; None for jobs that could
    not start (time left, or never ready)."""
    log_dir.mkdir(parents=True, exist_ok=True)
    pending, running, codes = list(jobs), {}, {}

    def can_start(job: Job) -> bool:
        busy_groups = {j.group for j, *_ in running.values() if j.group}
        return ((job.group is None or job.group not in busy_groups)
                and hours_left() >= (job.min_hours if job.min_hours is not None else min_hours)
                and (job.ready is None or job.ready()))

    while pending or running:
        for gpu in gpus:
            if gpu in running:
                continue
            job = next((j for j in pending if can_start(j)), None)
            if job is None:
                continue
            pending.remove(job)
            cmd = [c.replace("{hours}", f"{hours_left():.3f}") for c in (job.cmd() if callable(job.cmd) else job.cmd)]
            log = open(log_dir / f"{job.name}.log", "a")
            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                    env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu, "PYTHONUNBUFFERED": "1"})
            running[gpu] = (job, proc, log, log.tell())  # echo only what this run writes
            echo(f"[gpu {gpu}] start {job.name}: {' '.join(cmd)}")
        if not running:  # nothing can start any more: no time left, or waiting on jobs that failed
            for job in pending:
                codes[job.name] = None
                echo(f"not started: {job.name} (not enough time left in this session, or not ready)")
            break
        time.sleep(poll)
        for gpu, (job, proc, log, offset) in list(running.items()):
            code = proc.poll()  # before reading the log, so the last lines of a finished job are read
            data = (log_dir / f"{job.name}.log").read_bytes()
            for line in data[offset:].decode(errors="replace").replace("\r", "\n").splitlines():
                if line.strip().startswith(PROGRESS):
                    echo(f"[gpu {gpu}] {job.name}: {line.strip()}")
            running[gpu] = (job, proc, log, len(data))
            if code is None:
                continue
            log.close()
            del running[gpu]
            codes[job.name] = code
            echo(f"[gpu {gpu}] {job.name} ended with exit code {code}")
            if code == NONFINITE_EXIT and job.fallback is not None:
                echo(f"{job.name}: not finite, queued {job.fallback.name}")
                pending.insert(0, job.fallback)
    return codes
