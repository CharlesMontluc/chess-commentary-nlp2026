"""The labelling sheet must come back byte for byte, except the labels that were set."""

import shutil

import pandas as pd
import pytest

from src.label_sheet import first_unlabelled, load_sheet, n_labelled, save_sheet, set_label
from src.utils import REPO_ROOT, load_config

TRICKY = pd.DataFrame({
    "system": ["human", "retrieval", "human"], "row": [12, 7, 3],
    "claim_text": ["Nf3", "wins the queen", "?!"],
    "checker_says_correct": [True, False, True],
    "comment": ['He said "good move", then\nplayed on', "a,b;c", "Ünïcödé — 29... Nc2!?"],
    "engine": ["class=good cp_loss=5 mate_after=nan lost=['pawn']", "", "eval -654->-726"],
    "your_label": ["", "", "correct"], "notes": ["", "", "checked on lichess"],
})


@pytest.fixture
def sheet_file(tmp_path):
    path = tmp_path / "sheet.csv"
    TRICKY.to_csv(path, index=False)  # written like src.evaluate writes the real sheet
    return path


def test_load_and_save_without_changes_is_identical(sheet_file):
    original = sheet_file.read_bytes()
    save_sheet(sheet_file, load_sheet(sheet_file))
    assert sheet_file.read_bytes() == original
    assert not list(sheet_file.parent.glob("*.tmp"))


def test_real_sheet_round_trip(tmp_path):
    real = REPO_ROOT / load_config()["annotations"]["sample"]
    if not real.exists():
        pytest.skip("no labelling sheet (made by python -m src.evaluate)")
    copy = tmp_path / "copy.csv"
    shutil.copy(real, copy)
    save_sheet(copy, load_sheet(copy))
    assert copy.read_bytes() == real.read_bytes()


def test_set_label_changes_only_label_and_notes(sheet_file):
    sheet = load_sheet(sheet_file)
    set_label(sheet, 1, label="incorrect", notes="the queen is not won")
    save_sheet(sheet_file, sheet)
    after = pd.read_csv(sheet_file, keep_default_na=False, dtype=str)
    before = TRICKY.astype(str).replace("nan", "")
    assert after.loc[1, "your_label"] == "incorrect" and after.loc[1, "notes"] == "the queen is not won"
    after.loc[1, ["your_label", "notes"]] = ["", ""]
    assert after.equals(before)
    assert list(after.columns) == list(TRICKY.columns)


def test_progress_and_validation(sheet_file):
    sheet = load_sheet(sheet_file)
    assert n_labelled(sheet) == 1 and first_unlabelled(sheet) == 0
    with pytest.raises(ValueError):
        set_label(sheet, 0, label="maybe")
