"""Tests for the error analysis (src/error_analysis.py) and its labelling tool (tools/error_app.py)."""

import shutil

import numpy as np
import pandas as pd
import pytest

from src.error_analysis import (CATEGORIES, LABEL_COLUMNS, SHEET_COLUMNS, draw_sample, export_labels, first_unlabelled,
                                n_labelled, set_labels, summary)
from src.label_sheet import load_sheet, save_sheet
from src.utils import REPO_ROOT, load_config

CONFIG = load_config()
REAL_SHEET = REPO_ROOT / CONFIG["error_analysis"]["sample"]
PREDICTIONS = REPO_ROOT / CONFIG["error_analysis"]["predictions_dir"]

TRICKY = pd.DataFrame({
    "half": ["flagged", "random", "random"], "game_id": ["game_1", "game_2", "game_3"],
    "move_number": ["12", "7", "30"], "mover": ["white", "black", "white"], "system": ["flan"] * 3,
    "comment": ['He said "good move", then\nplayed on', "a,b;c", "Ünïcödé — 29... Nc2!?"],
    "compare_system": ["qwen"] * 3, "compare_comment": ["", "x, \"y\"", "z"],
    "primary": ["", "repetition_loop", ""], "secondary": ["", "", ""], "note": ["", "loops", ""],
})[SHEET_COLUMNS]


def test_sample_halves_are_fixed_and_the_random_half_does_not_depend_on_the_model():
    rng = np.random.default_rng(0)
    flags_a, flags_b = rng.random(500) < 0.1, rng.random(500) < 0.1  # two "models"
    a, b = draw_sample(flags_a, 6, 6, seed=42), draw_sample(flags_b, 6, 6, seed=42)
    assert len(a) == 12 and a["row"].is_unique and (a["half"] == "flagged").sum() == 6
    assert flags_a[a.loc[a["half"] == "flagged", "row"]].all()
    assert set(a.loc[a["half"] == "random", "row"]) == set(b.loc[b["half"] == "random", "row"])
    assert a.equals(draw_sample(flags_a, 6, 6, seed=42))  # fixed seed
    assert list(a["half"]) != ["flagged"] * 6 + ["random"] * 6  # shuffled: the half is not visible in the order
    with pytest.raises(SystemExit, match="flagged rows"):
        draw_sample(np.zeros(50, dtype=bool), 1, 5, seed=42)


def test_sheet_round_trip_and_labels_change_only_label_columns(tmp_path):
    path = tmp_path / "sheet.csv"
    TRICKY.to_csv(path, index=False)
    original = path.read_bytes()
    save_sheet(path, load_sheet(path))
    assert path.read_bytes() == original
    sheet = load_sheet(path)
    assert n_labelled(sheet) == 1 and first_unlabelled(sheet) == 0
    set_labels(sheet, 2, primary="invented_tactic", secondary="repetition_loop", note="no fork here")
    set_labels(sheet, 1, secondary="")  # clear: allowed
    with pytest.raises(ValueError):
        set_labels(sheet, 0, primary="bad_label")
    save_sheet(path, sheet)
    after = pd.read_csv(path, keep_default_na=False, dtype=str)
    assert after.loc[2, LABEL_COLUMNS].tolist() == ["invented_tactic", "repetition_loop", "no fork here"]
    others = [c for c in SHEET_COLUMNS if c not in LABEL_COLUMNS]
    assert after[others].equals(TRICKY[others]) and list(after.columns) == SHEET_COLUMNS
    assert "comment" not in export_labels(after).columns and "compare_comment" not in export_labels(after).columns


def test_summary_counts_groups_and_figure(tmp_path):
    test = pd.DataFrame({"game_id": ["g1", "g2", "g3", "g4"], "move_number": [5, 20, 31, 8],
                         "mover": ["white", "black", "white", "black"],
                         "move_class": ["best", "blunder", "good", "best"], "early": [True, False, False, True]})
    sheet = pd.DataFrame({"half": ["flagged", "flagged", "random", "random"], "game_id": ["g1", "g2", "g3", "g4"],
                          "move_number": ["5", "20", "31", "8"], "mover": ["white", "black", "white", "black"],
                          "system": ["flan"] * 4, "primary": ["invented_tactic", "invented_tactic", "correct_and_useful", ""],
                          "secondary": ["repetition_loop", "", "", ""], "note": [""] * 4})
    md = summary(sheet, test, tmp_path / "error_analysis.md", tmp_path / "figures" / "error_categories.png")
    assert "Labelled: 3 of 4" in md
    assert "| invented_tactic | 2 | 66.7 |" in md and "| correct_and_useful | 1 | 33.3 |" in md
    assert "flagged (n=2)" in md and "random (n=1)" in md and "blunder (n=1)" in md and "opening (move <= 10) (n=1)" in md
    assert "- invented_tactic: g1 / 5 / white; g2 / 20 / black" in md
    assert (tmp_path / "figures" / "error_categories.png").stat().st_size > 1000
    assert all(f"`{c}`" in md for c in CATEGORIES)  # the definitions are in the report


def test_export_and_rebuild_give_back_the_real_sheet(tmp_path):
    if not REAL_SHEET.exists() or not PREDICTIONS.exists():
        pytest.skip("no error sample or no cached predictions")
    from src.data import load_test_set
    from src.error_analysis import rebuild_sheet

    sheet = pd.read_csv(REAL_SHEET, keep_default_na=False, dtype=str)
    labels = export_labels(sheet)
    labels.to_csv(tmp_path / "labels.csv", index=False)
    rebuilt = rebuild_sheet(pd.read_csv(tmp_path / "labels.csv", keep_default_na=False, dtype=str),
                            load_test_set(CONFIG), PREDICTIONS)
    rebuilt.to_csv(tmp_path / "rebuilt.csv", index=False)
    assert (tmp_path / "rebuilt.csv").read_bytes() == REAL_SHEET.read_bytes()


def test_app_saves_every_change_and_nothing_else(tmp_path, monkeypatch):
    if not REAL_SHEET.exists():
        pytest.skip("no error sample (python -m src.error_analysis sample)")
    from streamlit.testing.v1 import AppTest

    copy = tmp_path / "sheet.csv"
    shutil.copy(REAL_SHEET, copy)
    unlabelled = pd.read_csv(copy, keep_default_na=False, dtype=str)
    unlabelled.loc[1, LABEL_COLUMNS] = ""  # in the copy only: "Next unlabelled" needs an unlabelled row
    unlabelled.to_csv(copy, index=False)
    before = pd.read_csv(copy, keep_default_na=False, dtype=str)
    monkeypatch.setenv("ERROR_SHEET", str(copy))
    app = AppTest.from_file(str(REPO_ROOT / "tools" / "error_app.py"), default_timeout=120).run()
    assert not app.exception
    assert app.markdown[1].value.startswith("### Comment 1 /")  # starts at row 1
    app.radio(key="primary_0").set_value("generic_no_content").run()
    assert pd.read_csv(copy, keep_default_na=False, dtype=str).loc[0, "primary"] == "generic_no_content"
    app.selectbox(key="secondary_0").set_value("recites_engine").run()
    app.text_input(key="note_0").set_value("says nothing about the pin").run()
    after = pd.read_csv(copy, keep_default_na=False, dtype=str)
    assert after.loc[0, LABEL_COLUMNS].tolist() == ["generic_no_content", "recites_engine", "says nothing about the pin"]
    after.loc[0, LABEL_COLUMNS] = before.loc[0, LABEL_COLUMNS]
    assert after.equals(before)  # nothing else changed
    next_unlabelled = next(b for b in app.button if b.label == "Next unlabelled ▶")
    next_unlabelled.click().run()
    assert app.session_state.i == 1 and not app.exception


def test_summary_note_terms_exclaimed_bad_moves_and_move_class_table(tmp_path):
    test = pd.DataFrame({"game_id": ["g1", "g2", "g3", "g4", "g5"], "move_number": [5, 20, 31, 8, 40],
                         "mover": ["white", "black", "white", "black", "white"],
                         "move_class": ["blunder", "mistake", "best", "inaccuracy", "blunder"],
                         "early": [True, False, False, True, False]})
    sheet = pd.DataFrame({
        "half": ["flagged"] * 3 + ["random"] * 2, "game_id": ["g1", "g2", "g3", "g4", "g5"],
        "move_number": ["5", "20", "31", "8", "40"], "mover": ["white", "black", "white", "black", "white"],
        "system": ["flan"] * 5,
        "comment": ["! secret words", "  ! more secret", "! fine on a best move", "?? no bang", "!? also a bang"],
        "primary": ["wrong_move_judgement", "repetition_loop", "wrong_move_judgement", "wrong_move_judgement", "other"],
        "secondary": ["", "wrong_move_judgement", "", "", ""],
        "note": ["Self-Contradiction here; engine best named", "incoherent", "engine best", "", "engine bestish"]})
    md = summary(sheet, test, tmp_path / "e.md", tmp_path / "e.png")
    assert "| self-contradiction or incoherent | 2 | 50.0 |" in md  # 4 notes, case-insensitive
    assert "| - self-contradiction | 1 | 25.0 |" in md and "| - incoherent | 1 | 25.0 |" in md
    assert "| engine best (the comment names the engine's best move) | 3 | 75.0 |" in md  # substring: "bestish" too
    # g1 primary on a blunder, g2 secondary on a mistake; g3 is a best move, g4 has no "!", g5 is "other"
    # columns: flagged primary/secondary/either, random primary/secondary/either (g1, g2 flagged)
    assert "| blunder | 1 | 0 | 1 | 0 | 0 | 0 |" in md and "| mistake | 0 | 1 | 1 | 0 | 0 | 0 |" in md
    assert "| total | 1 | 1 | 2 | 0 | 0 | 0 |" in md
    assert "| wrong_move_judgement | 1 | 1 | 0 | 1 | 3 |" in md  # columns: best, inaccuracy, mistake, blunder, total
    assert "secret" not in md and "no bang" not in md  # no comment text in the report


def test_wilson_interval_and_random_half_tables(tmp_path):
    from src.error_analysis import wilson

    low, high = wilson(6, 60)  # reference values of the Wilson score interval
    assert round(low, 4) == 0.0466 and round(high, 4) == 0.2015
    assert wilson(0, 60)[0] == pytest.approx(0.0) and wilson(60, 60)[1] == pytest.approx(1.0) and wilson(0, 0) == (0.0, 1.0)
    test = pd.DataFrame({"game_id": ["g1", "g2", "g3", "g4"], "move_number": [5, 20, 31, 8],
                         "mover": ["white"] * 4, "move_class": ["best", "blunder", "good", "best"],
                         "early": [True, False, False, True]})
    sheet = pd.DataFrame({"half": ["flagged", "random", "random", "random"], "game_id": ["g1", "g2", "g3", "g4"],
                          "move_number": ["5", "20", "31", "8"], "mover": ["white"] * 4, "system": ["flan"] * 4,
                          "primary": ["invented_tactic", "invented_tactic", "repetition_loop", "other"],
                          "secondary": ["", "", "invented_tactic", "invented_tactic"], "note": [""] * 4})
    md = summary(sheet, test, tmp_path / "e.md", tmp_path / "e.png")
    assert md.index("random half") < md.index("## Primary category, all")  # the reading note is at the top
    low, high = wilson(1, 3)
    assert f"1 (33% [{100 * low:.0f}, {100 * high:.0f}])" in md  # random column of the half table
    low, high = wilson(3, 3)  # invented_tactic: primary once + secondary twice in the random half
    assert f"| invented_tactic | 3 | 100.0 | [{100 * low:.1f}, {100 * high:.1f}] |" in md
