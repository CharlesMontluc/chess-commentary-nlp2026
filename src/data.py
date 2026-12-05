"""Loading examples = processed comments joined with their Stockfish features."""

import chess
import pandas as pd

from src.engine_features import KEY
from src.preprocessing import load_split
from src.utils import REPO_ROOT, load_config


def load_features(config: dict | None = None) -> pd.DataFrame:
    """The engine features of every move (written by `python -m src.engine_features`)."""
    config = config or load_config()
    return pd.read_parquet(REPO_ROOT / config["engine"]["output"])


def load_examples(split: str, clean: bool = True, mode: str | None = None,
                  config: dict | None = None, features: pd.DataFrame | None = None) -> pd.DataFrame:
    """Rows of a split (see `load_split`) with their engine features as extra columns."""
    config = config or load_config()
    features = load_features(config) if features is None else features
    rows = load_split(split, clean=clean, mode=mode, config=config)
    merged = rows.merge(features, on=KEY, how="left", validate="one_to_one")
    assert merged["move_class"].notna().all(), "engine features missing for some rows"
    return merged


def position_key(previous_fen: pd.Series, move_san: pd.Series) -> pd.Series:
    """(position, move) key: the first 4 FEN fields (board, side to move, castling, en
    passant) plus the move. The two move counters are ignored on purpose."""
    return previous_fen.str.split().str[:4].str.join(" ") + "|" + move_san


def own_move_number(previous_fen: pd.Series) -> pd.Series:
    """Full-move number of the move itself (the dataset's move_number is one too high for black)."""
    return previous_fen.str.split().str[5].astype(int)


def load_test_set(config: dict | None = None) -> pd.DataFrame:
    """The single test set of every model: the drop-mode clean test split (NOTES.md).

    Adds the two breakdown columns:
      * seen: the (position, move) also appears in the train split (all train rows);
      * early: the move's own full-move number is <= 10.
    """
    config = config or load_config()
    features = load_features(config)
    test = load_examples("test", clean=True, mode="drop", config=config, features=features)
    train_all = load_split("train", clean=False, mode="drop", config=config)
    test["seen"] = position_key(test["previous_fen"], test["move_san"]).isin(
        set(position_key(train_all["previous_fen"], train_all["move_san"])))
    test["early"] = own_move_number(test["previous_fen"]) <= 10
    return test


# Helpers on one example (a row with engine features, as a dict)


def mate_after(row: dict) -> int | None:
    """Signed distance to mate after the move (mover's view), None if no forced mate.
    Parquet stores missing integers as NaN, hence the NaN test (NaN != NaN)."""
    value = row["mate_after"]
    return None if value is None or value != value else int(value)


def reply_san(row: dict) -> str | None:
    """The engine's best reply in SAN, e.g. "Bxg4" (None if there is no reply)."""
    if not isinstance(row["reply_uci"], str):  # missing values are NaN after parquet
        return None
    board = chess.Board(row["previous_fen"])
    board.push_uci(row["move_uci"])
    return board.san(chess.Move.from_uci(row["reply_uci"]))
