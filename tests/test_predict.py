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
