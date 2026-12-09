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
DATA_FILES = ("engine_features.parquet",
              *(f"{mode}/{split}.parquet" for mode in ("truncate", "drop") for split in ("train", "val", "test")))
OUTPUT_PARTS = {"runs", "results", "logs", "last", "last.old"}  # folders of this notebook's own outputs


def _from_notebook_output(path: Path, input_root: Path) -> bool:
    """True if the path is inside a notebook-output folder of the input tree."""
    return bool(OUTPUT_PARTS & set(path.relative_to(input_root).parts[:-1]))


def find_data_files(input_root: Path) -> dict[str, Path]:
    """Where each processed data file (path under data/processed) is among the inputs, found by
    searching (Kaggle may unpack an uploaded archive in its own layout): engine_features.parquet
    by name, <mode>/<split>.parquet by name and parent folder. Raises if one is missing."""
    found, missing = {}, []
    for rel in DATA_FILES:
        name, parent = Path(rel).name, Path(rel).parent.name
        hits = sorted(p for p in input_root.rglob(name)
                      if (not parent or p.parent.name == parent) and not _from_notebook_output(p, input_root))
        if hits:
            found[rel] = hits[0]
        else:
            missing.append(rel)
    if missing:
        raise FileNotFoundError(f"not found under {input_root}: {missing}")
    return found


def find_archive(input_root: Path) -> Path | None:
    """The data archive colab_data.tar.gz, if it was uploaded without being unpacked."""
    return next(iter(sorted(input_root.rglob("colab_data.tar.gz"))), None)


def find_checkpoint(input_root: Path, model_type: str = "t5", d_model: int = 768) -> Path | None:
    """An uploaded model folder (model.safetensors + config.json), found by its model config:
    by default a T5 with d_model 768 = flan-t5-base (the final Flan-T5, sweep run 1). Folders of
    this notebook's own outputs (runs/, which hold flan-t5-base ablations too) are skipped."""
    for weights in sorted(input_root.rglob("model.safetensors")):
        folder = weights.parent
        if _from_notebook_output(weights, input_root) or not (folder / "config.json").exists():
            continue
        cfg = json.loads((folder / "config.json").read_text())
        if cfg.get("model_type") == model_type and cfg.get("d_model") == d_model:
            return folder
    return None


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
    `runs_dir`. Models uploaded as datasets (not in a `runs/` folder) are left to `find_checkpoint`. When several inputs hold the same run, the most advanced copy wins.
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


@dataclass
class Job:
    """One command of the queue (or a function giving it, called at launch: for arguments known
    only then; it may return None to skip the job). "{hours}" in the command is replaced, at
    launch, by the time left in the session. `fallback` runs instead when the command stops on
    non-finite numbers. `ready`: the job waits until it returns True (e.g. its models are
    trained). `after`: names of jobs it waits for, whatever their exit code (also their
    fallbacks), so a failed job never blocks it. Jobs of the same `group` never run at the same
    time (evaluations share caches). `min_hours`: the session time a job needs to start
    (default: the queue's)."""
    name: str
    cmd: list[str] | Callable[[], list[str] | None]
    fallback: "Job | None" = None
    ready: Callable[[], bool] | None = None
    after: tuple[str, ...] = ()
    group: str | None = None
    min_hours: float | None = None


def run_queue(jobs: list[Job], gpus: list[str], log_dir: Path, hours_left: Callable[[], float],
              min_hours: float = 0.5, poll: float = 30.0, echo: Callable[[str], None] = print) -> dict[str, int | None]:
    """Run the jobs, at most one per GPU at a time (CUDA_VISIBLE_DEVICES): each free GPU takes
    the first pending job that can start. A failed job only stops itself. Every job gets
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True (less fragmentation: fewer out-of-memory
    errors with "reserved but unallocated" memory). Returns {job name: exit code}; None for jobs
    that could not start (time left, never ready, or a command function that gave None)."""
    log_dir.mkdir(parents=True, exist_ok=True)
    pending, running, codes = list(jobs), {}, {}

    def can_start(job: Job) -> bool:
        """A job can start: its group is free, the jobs it waits for are done, enough session time is left and it is ready."""
        busy_groups = {j.group for j, *_ in running.values() if j.group}
        unfinished = {j.name for j in pending} | {j.name for j, *_ in running.values()}
        return ((job.group is None or job.group not in busy_groups)
                and not unfinished & set(job.after)
                and hours_left() >= (job.min_hours if job.min_hours is not None else min_hours)
                and (job.ready is None or job.ready()))

    while pending or running:
        for gpu in gpus:
            if gpu in running:
                continue
            while (job := next((j for j in pending if can_start(j)), None)) is not None:
                pending.remove(job)
                cmd = job.cmd() if callable(job.cmd) else job.cmd
                if cmd is not None:
                    break
                codes[job.name] = None
                echo(f"skipped: {job.name} (nothing to do)")
            if job is None:
                continue
            cmd = [c.replace("{hours}", f"{hours_left():.3f}") for c in cmd]
            log = open(log_dir / f"{job.name}.log", "a")
            env = {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", **os.environ,
                   "CUDA_VISIBLE_DEVICES": gpu, "PYTHONUNBUFFERED": "1"}
            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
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
