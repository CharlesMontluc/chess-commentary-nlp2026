"""Unit tests for src/preprocessing.py."""

import chess
import pandas as pd

from src.preprocessing import add_move_columns, parse_concepts, replay_move

START = chess.STARTING_FEN
AFTER_E4 = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1"


# ---------------------------------------------------------------- legality


def test_replay_legal_move_gives_expected_fen() -> None:
    assert replay_move(START, "e4") == (AFTER_E4, "e2e4")


def test_replay_illegal_move_returns_none() -> None:
    assert replay_move(START, "e5") is None  # white pawn cannot jump three squares
    assert replay_move(START, "Nxf7") is None  # nothing to capture
    assert replay_move(START, "not-a-move") is None


def test_add_move_columns_flags_illegal_and_mismatching_rows() -> None:
    df = pd.DataFrame(
        {
            "previous_fen": [START, START, START],
            "move_san": ["e4", "e5", "d4"],
            "fen": [AFTER_E4, AFTER_E4, AFTER_E4],  # third row: d4 does not give this fen
        }
    )
    out = add_move_columns(df)
    assert out["illegal_move"].tolist() == [False, True, True]
    assert out["move_uci"].isna().tolist() == [False, True, False]  # pandas stores None as NaN
    assert out.loc[0, "move_uci"] == "e2e4"
    assert out["mover"].tolist() == ["white"] * 3  # white moves from the start position


# ---------------------------------------------------------------- concepts

VALID = "[{'name': 'pin', 'temporal': 'actual'}, {'name': 'fork', 'temporal': 'past'}]"
# Same content written like a numpy array repr (newline instead of comma).
NUMPY_STYLE = "[{'name': 'pin', 'temporal': 'actual'}\n {'name': 'fork', 'temporal': 'past'}]"


def test_parse_concepts_valid_and_empty() -> None:
    assert parse_concepts(VALID) == (["pin", "fork"], False)
    assert parse_concepts("[]") == ([], False)


def test_parse_concepts_malformed_becomes_empty_with_flag() -> None:
    assert parse_concepts(NUMPY_STYLE) == ([], True)
    assert parse_concepts("[{'name': 'pin'") == ([], True)  # truncated
    assert parse_concepts("__import__('os')") == ([], True)  # never executed


def test_parse_concepts_repair_keeps_flag() -> None:
    assert parse_concepts(NUMPY_STYLE, repair=True) == (["pin", "fork"], True)
