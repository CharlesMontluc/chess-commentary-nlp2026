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
