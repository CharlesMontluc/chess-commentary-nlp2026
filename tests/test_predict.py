"""Tests for the test-set predictions of trained checkpoints."""

import json
from pathlib import Path

from src.predict import run_settings, system_name

CONFIG = {"training": {"inputs": {"engine_features": True, "concepts": True}, "max_source_tokens": 256,
                       "batch_size": 16, "generation": {"num_beams": 1, "max_new_tokens": 128}}}


def test_system_name_is_the_run_folder():
    assert system_name(Path("/drive/models/flan-t5-base_lr0.0001/best")) == "flan-t5-base_lr0.0001"
    assert system_name(Path("/somewhere/my-model")) == "my-model"


def test_run_settings_use_the_run_inputs_and_the_current_decoding(tmp_path):
    run = tmp_path / "no-engine"
    (run / "best").mkdir(parents=True)
    trained = {**CONFIG["training"], "inputs": {"engine_features": False, "concepts": True},
               "generation": {"num_beams": 4, "max_new_tokens": 64}}
    (run / "config.json").write_text(json.dumps(trained))
    settings = run_settings(run / "best", CONFIG)
    assert settings["inputs"] == {"engine_features": False, "concepts": True}  # as trained
    assert settings["generation"] == CONFIG["training"]["generation"]  # the same for every model


def test_run_settings_fall_back_to_the_current_config(tmp_path):
    (tmp_path / "best").mkdir()
    assert run_settings(tmp_path / "best", CONFIG)["inputs"] == CONFIG["training"]["inputs"]


def test_test_subset_is_fixed_and_in_test_order():
    import pandas as pd

    from src.evaluate import test_subset

    test = pd.DataFrame({"i": range(100)})
    a, b = test_subset(test, 30, 42), test_subset(test, 30, 42)
    assert a.equals(b) and len(a) == 30 and a["i"].is_monotonic_increasing and a["i"].is_unique
    assert not a.equals(test_subset(test, 30, 43))
    assert len(test_subset(test, 500, 42)) == 100


def test_run_settings_take_another_decoding(tmp_path):
    import json

    from src.predict import run_settings
    from src.utils import load_config

    config = load_config()
    (tmp_path / "config.json").write_text(json.dumps({"inputs": {"engine_features": True}, "precision": "fp16"}))
    beam = config["evaluation"]["decodings"]["beam4"]
    settings = run_settings(tmp_path / "best", config, beam)
    assert settings["generation"] == beam and settings["precision"] == "fp16"
    assert run_settings(tmp_path / "best", config)["generation"] == config["training"]["generation"]
    assert config["evaluation"]["decodings"]["greedy"] == config["training"]["generation"]
