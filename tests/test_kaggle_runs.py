"""Tests for the Kaggle helpers (restoring runs from a previous notebook version)."""

import json

import pytest

from src.kaggle_runs import find_data, restore_runs, run_progress


def make_run(folder, steps=(), done=False, last=False):
    folder.mkdir(parents=True)
    (folder / "config.json").write_text("{}")
    if steps:
        (folder / "log.jsonl").write_text("".join(json.dumps({"step": s}) + "\n" for s in steps))
    if done:
        (folder / "done.json").write_text("{}")
    if last:
        (folder / "last").mkdir()
        (folder / "last" / "config.json").write_text("{}")  # a model config, not a run
        (folder / "last" / "state.pt").write_text("x")
    return folder


def test_progress_and_most_advanced_copy_wins(tmp_path):
    inputs, work = tmp_path / "input", tmp_path / "working" / "runs"
    work.mkdir(parents=True)
    make_run(inputs / "v1" / "runs" / "qwen", steps=[50, 500], last=True)
    make_run(inputs / "v2" / "runs" / "qwen", steps=[50, 500, 1000], last=True)
    make_run(inputs / "v2" / "runs" / "ablation-1ep_full", steps=[3386], done=True)
    make_run(inputs / "v2" / "runs" / "ablation-1ep_no_engine", last=True)  # cut before its first log line
    assert run_progress(inputs / "v2" / "runs" / "ablation-1ep_full") == float("inf")
    assert run_progress(inputs / "v2" / "runs" / "ablation-1ep_no_engine") == 0

    restored = restore_runs(inputs, work)
    assert restored == {"ablation-1ep_full": inputs / "v2" / "runs" / "ablation-1ep_full",
                        "ablation-1ep_no_engine": inputs / "v2" / "runs" / "ablation-1ep_no_engine",
                        "qwen": inputs / "v2" / "runs" / "qwen"}
    assert (work / "qwen" / "last" / "state.pt").exists() and "1000" in (work / "qwen" / "log.jsonl").read_text()
    assert not (work / "last").exists()  # last/ inside a run is not taken for a run
    assert restore_runs(inputs, work) == {}  # runs already in working are left alone


def test_find_data_archive_or_unpacked_folder(tmp_path):
    with pytest.raises(FileNotFoundError):
        find_data(tmp_path)
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "colab_data.tar.gz").write_text("x")
    assert find_data(tmp_path) == tmp_path / "a" / "colab_data.tar.gz"
    unpacked = tmp_path / "b" / "data"
    for f in ("engine_features.parquet", "truncate/train.parquet", "drop/val.parquet"):
        (unpacked / f).parent.mkdir(parents=True, exist_ok=True)
        (unpacked / f).write_text("x")
    assert find_data(tmp_path) == unpacked  # the unpacked folder is preferred


def test_queue_uses_each_gpu_once_at_a_time_and_falls_back(tmp_path):
    import sys

    from src.kaggle_runs import Job, run_queue

    def job(name, code, seconds=0.3):
        script = (f"import os, time; print('run', '{name}', 'gpu', os.environ['CUDA_VISIBLE_DEVICES'], 'hours', '{{hours}}');"
                  f"time.sleep({seconds}); print('done'); raise SystemExit({code})")
        return Job(name, [sys.executable, "-c", script])

    qwen = job("qwen", 3)
    qwen.fallback = job("qwen_fp32", 0)
    lines = []
    codes = run_queue([qwen, job("a", 0), job("b", 1), job("c", 0)], ["0", "1"], tmp_path, lambda: 5.0,
                      poll=0.1, echo=lines.append)
    assert codes == {"qwen": 3, "a": 0, "qwen_fp32": 0, "b": 1, "c": 0}
    assert "hours 5.000" in (tmp_path / "a.log").read_text()  # the time left replaced {hours}
    starts = [line for line in lines if " start " in line]
    assert starts[0].startswith("[gpu 0] start qwen") and starts[1].startswith("[gpu 1] start a")
    assert any("qwen_fp32: run qwen_fp32 gpu" in line for line in lines)  # progress lines are echoed


def test_queue_does_not_start_jobs_without_time_left(tmp_path):
    import sys

    from src.kaggle_runs import Job, run_queue

    codes = run_queue([Job("x", [sys.executable, "-c", "pass"])], ["0"], tmp_path, lambda: 0.2, poll=0.05,
                      echo=lambda _: None)
    assert codes == {"x": None} and not (tmp_path / "x.log").exists()


def test_find_run_by_name_or_by_config(tmp_path):
    from src.kaggle_runs import find_run

    for folder, model, lr in (("flan-t5-base_lr3e-05", "google/flan-t5-base", 3e-5), ("renamed", "google/flan-t5-base", 3e-5),
                              ("other", "google/flan-t5-small", 3e-4)):
        run = tmp_path / "input" / folder / "x"
        (run / "best").mkdir(parents=True)
        (run / "best" / "config.json").write_text("{}")
        (run / "config.json").write_text(json.dumps({"model": model, "learning_rate": lr}))
    (tmp_path / "input" / "flan-t5-base_lr3e-05" / "x").rename(tmp_path / "input" / "flan-t5-base_lr3e-05" / "flan-t5-base_lr3e-05")
    assert find_run(tmp_path / "input", "flan-t5-base_lr3e-05").name == "flan-t5-base_lr3e-05"
    import shutil
    shutil.rmtree(tmp_path / "input" / "flan-t5-base_lr3e-05")
    assert find_run(tmp_path / "input", "flan-t5-base_lr3e-05") == tmp_path / "input" / "renamed" / "x"
    assert find_run(tmp_path / "input", "flan-t5-large_lr3e-05") is None
