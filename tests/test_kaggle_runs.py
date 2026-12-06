"""Tests for the Kaggle helpers (restoring runs from a previous notebook version)."""

import json

import pytest

from src.kaggle_runs import DATA_FILES, find_archive, find_checkpoint, find_data_files, restore_runs, run_progress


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
    uploaded = make_run(tmp_path / "input" / "flan-run1" / "flan-t5-base_lr3e-05", steps=[10158], done=True)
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
    assert not (work / uploaded.name).exists()  # an uploaded run (not in a runs/ folder) is not restored


def test_find_data_files_wherever_kaggle_unpacked_them(tmp_path):
    root = tmp_path / "input"
    with pytest.raises(FileNotFoundError):
        find_data_files(root)
    data = root / "chess-commentary-data"
    for rel in DATA_FILES:  # engine features at the top, the parquet files one level deeper
        f = data / rel if "/" not in rel else data / "colab_data" / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("x")
    (root / "kaggle-train" / "results" / "predictions").mkdir(parents=True)
    (root / "kaggle-train" / "results" / "predictions" / "engine_features.parquet").write_text("output")
    found = find_data_files(root)
    assert set(found) == set(DATA_FILES) and len(DATA_FILES) == 7
    assert found["engine_features.parquet"] == data / "engine_features.parquet"  # not the output copy
    assert found["drop/val.parquet"] == data / "colab_data" / "drop" / "val.parquet"
    (data / "colab_data" / "truncate" / "test.parquet").unlink()
    with pytest.raises(FileNotFoundError, match="truncate/test.parquet"):
        find_data_files(root)
    assert find_archive(root) is None
    (root / "colab_data.tar.gz").write_text("x")
    assert find_archive(root) == root / "colab_data.tar.gz"


def test_find_checkpoint_by_model_config(tmp_path):
    root = tmp_path / "input"

    def model(folder, d_model):
        folder.mkdir(parents=True)
        (folder / "model.safetensors").write_text("x")
        (folder / "config.json").write_text(json.dumps({"model_type": "t5", "d_model": d_model}))

    model(root / "kaggle-train" / "runs" / "base-1ep-15k_full" / "best", 768)  # our own output: skipped
    model(root / "other" / "small", 512)                                       # flan-t5-small: not base
    assert find_checkpoint(root) is None
    model(root / "chess-flan-t5-run1", 768)                                    # best/ files at the top
    assert find_checkpoint(root) == root / "chess-flan-t5-run1"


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


def test_queue_waits_for_ready_jobs_and_keeps_a_group_serial(tmp_path):
    import sys

    from src.kaggle_runs import Job, run_queue

    flag = tmp_path / "trained"
    train = Job("train", [sys.executable, "-c", f"import time; time.sleep(0.4); open({str(flag)!r}, 'w')"])
    e1 = Job("eval_after_train", lambda: [sys.executable, "-c", f"print('done', {flag.exists()})"], ready=flag.exists,
             group="eval")  # command built at launch, when the training has finished
    e2 = Job("eval_now", [sys.executable, "-c", "import time; time.sleep(0.4)"], group="eval")
    late = Job("needs_hours", [sys.executable, "-c", "pass"], min_hours=10)
    never = Job("never_ready", [sys.executable, "-c", "pass"], ready=lambda: False)
    lines = []
    codes = run_queue([e1, train, e2, late, never], ["0", "1", "2"], tmp_path, lambda: 5.0, poll=0.1,
                      echo=lines.append)
    assert codes == {"train": 0, "eval_now": 0, "eval_after_train": 0, "needs_hours": None, "never_ready": None}
    starts = [line.split(" start ")[1].split(":")[0] for line in lines if " start " in line]
    assert starts == ["train", "eval_now", "eval_after_train"]  # eval_now first: e1 waits for training
    assert "done True" in (tmp_path / "eval_after_train.log").read_text()


def test_a_failed_job_never_blocks_the_jobs_after_it(tmp_path):
    import sys

    from src.kaggle_runs import Job, run_queue

    def script(code, text=""):
        return [sys.executable, "-c", f"import os; print({text!r}, os.environ.get('PYTORCH_CUDA_ALLOC_CONF')); raise SystemExit({code})"]

    oom = Job("qwen_fp16", script(1, "CUDA out of memory"), fallback=Job("qwen_fp32", script(0)))
    nan = Job("qwen2_fp16", script(3), fallback=Job("qwen2_fp32", script(1)))  # fallback fails too
    eval_all = Job("eval_final", lambda: script(0, "evaluating"), after=("qwen_fp16", "qwen_fp32", "qwen2_fp16", "qwen2_fp32"))
    skipped = Job("eval_nothing", lambda: None)
    lines = []
    codes = run_queue([eval_all, skipped, oom, nan, Job("ablation", script(0))], ["0"], tmp_path, lambda: 5.0,
                      poll=0.05, echo=lines.append)
    assert codes == {"eval_nothing": None, "qwen_fp16": 1, "qwen2_fp16": 3, "qwen2_fp32": 1, "ablation": 0,
                     "eval_final": 0}  # qwen_fp32 runs only after non-finite numbers (exit 3), not after an OOM
    starts = [line.split(" start ")[1].split(":")[0] for line in lines if " start " in line]
    assert starts.index("eval_final") > max(starts.index(n) for n in ("qwen_fp16", "qwen2_fp16", "qwen2_fp32"))
    ended = [line for line in lines if "ended with" in line]
    assert ended.index(next(l for l in ended if "qwen2_fp32" in l)) < ended.index(next(l for l in ended if "eval_final" in l))
    assert "expandable_segments:True" in (tmp_path / "ablation.log").read_text()
