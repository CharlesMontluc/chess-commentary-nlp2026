"""Preprocessing pipeline: raw CSVs -> validated, cleaned, flagged, game-split parquet files.

Steps (each one is a small function so it can be unit-tested):
  1. load_raw            merge the two official CSVs (their split leaks games, we re-split)
  2. add_move_columns    replay every move with python-chess to check legality
  3. parse_concepts      turn the concepts string into a list of names, flag malformed ones

Run the whole pipeline with:  python -m src.preprocessing
"""

import ast
import re
from pathlib import Path

import chess
import pandas as pd

# ---------------------------------------------------------------------------
# 1. Loading
# ---------------------------------------------------------------------------


def load_raw(raw_dir: str | Path, files: list[str]) -> pd.DataFrame:
    """Read and concatenate the raw CSV files.

    A `source_file` column ("train" / "test") records which official split each row
    came from. We keep it only for analysis: the official split is discarded because
    ~9,300 games appear in both files.
    """
    frames = []
    for name in files:
        frame = pd.read_csv(Path(raw_dir) / name)
        frame["source_file"] = Path(name).stem.removeprefix("chess_")
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# 2. Move legality
# ---------------------------------------------------------------------------


def replay_move(previous_fen: str, move_san: str) -> tuple[str, str] | None:
    """Play `move_san` on the position `previous_fen`.

    Returns:
        (resulting FEN, move in UCI notation, e.g. "g1f3"), or None if the move is
        illegal or cannot be parsed in this position.
    """
    board = chess.Board(previous_fen)
    try:
        move = board.parse_san(move_san)  # raises ValueError for illegal/ambiguous moves
    except ValueError:
        return None
    board.push(move)
    return board.fen(), move.uci()


def add_move_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Replay every move and add `move_uci`, `mover` and the `illegal_move` flag.

    A row is flagged illegal if the move cannot be played on `previous_fen`, or if
    playing it does not give exactly `fen`.

    `mover` is the side that played the move. The dataset's `side_to_move` column is
    the side to play AFTER the move, i.e. the opponent of the mover; we add `mover`
    explicitly so later code does not have to remember this.
    """
    df = df.copy()
    replays = [replay_move(p, m) for p, m in zip(df["previous_fen"], df["move_san"])]
    df["move_uci"] = [r[1] if r else None for r in replays]
    df["illegal_move"] = [r is None or r[0] != fen for r, fen in zip(replays, df["fen"])]
    # In a FEN, the second field is the side to move: "w" or "b".
    df["mover"] = df["previous_fen"].str.split().str[1].map({"w": "white", "b": "black"})
    return df


# ---------------------------------------------------------------------------
# 3. Concepts
# ---------------------------------------------------------------------------

# Malformed strings are numpy-array reprs: dicts separated by a newline instead of
# a comma ("[{...}\n {...}]"). This pattern finds those separators.
_NUMPY_SEPARATOR = re.compile(r"\}\s*\n\s*\{")


def parse_concepts(raw: str, repair: bool = False) -> tuple[list[str], bool]:
    """Parse the `concepts` column into a list of concept names.

    The raw value is a Python-literal list of dicts such as
    "[{'name': 'pin', 'validated_by': 'llm', 'temporal': 'actual', 'reasoning': '...'}]".
    We keep only the names; the LLM reasoning text is not needed.

    Args:
        raw: The raw string from the CSV.
        repair: If True, try to fix numpy-style separators before giving up.

    Returns:
        (names, malformed). Malformed rows get an empty list unless `repair`
        succeeds; `malformed` is True whenever the raw string was not valid, so the
        flag still records the problem after a repair.
    """
    names = _literal_concept_names(raw)
    if names is not None:
        return names, False
    if repair:
        names = _literal_concept_names(_NUMPY_SEPARATOR.sub("}, {", raw))
        if names is not None:
            return names, True
    return [], True


def _literal_concept_names(raw: str) -> list[str] | None:
    """Return the concept names in `raw`, or None if it is not a valid list of dicts."""
    try:
        value = ast.literal_eval(raw)  # safe: only evaluates Python literals, never code
    except (ValueError, SyntaxError):
        return None
    if not isinstance(value, list) or not all(isinstance(d, dict) and "name" in d for d in value):
        return None
    return [d["name"] for d in value]


def add_concept_columns(df: pd.DataFrame, repair: bool = False) -> pd.DataFrame:
    """Replace the raw `concepts` string by a list of names plus a `concepts_malformed` flag."""
    df = df.copy()
    parsed = [parse_concepts(raw, repair) for raw in df["concepts"]]
    df["concepts"] = [names for names, _ in parsed]
    df["concepts_malformed"] = [malformed for _, malformed in parsed]
    return df
