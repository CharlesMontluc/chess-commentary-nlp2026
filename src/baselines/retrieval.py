"""Nearest-position retrieval baseline: answer with the comment of the most similar
training move.

1. Exact match: if the same (position, move) is in the training data, return its comment
   (the first one in game order when there are several).
2. Otherwise, among training moves of the same kind - same "signature" (move class,
   piece moved, capture, check) - return the comment of the most similar board after
   the move (cosine similarity of one-hot piece encodings). If no training move has
   that signature, coarser signatures are tried.

Boards are encoded from the mover's point of view (mirrored when Black moved), so "my
knight on f3" matches "my knight on f6" for Black.
"""

import chess
import numpy as np
import pandas as pd

from src.data import position_key

# From the most specific signature to "any move".
SIGNATURE_LEVELS = [["move_class", "moved_piece", "is_capture", "gives_check"],
                    ["move_class", "moved_piece"], ["move_class"], []]


def encode_board(fen: str, mover_is_white: bool) -> np.ndarray:
    """768 binary features: for each of 12 (side, piece type) planes, the 64 squares.
    Planes 0-5 are the mover's pieces, 6-11 the opponent's."""
    board = chess.Board(fen)
    if not mover_is_white:
        board = board.mirror()  # flips the board and swaps colours: the mover becomes White
    vector = np.zeros(768, dtype=np.float32)
    for square, piece in board.piece_map().items():
        plane = (piece.piece_type - 1) + (0 if piece.color == chess.WHITE else 6)
        vector[plane * 64 + square] = 1.0
    return vector


def _encode_all(df: pd.DataFrame) -> np.ndarray:
    """Unit-length board vectors of the positions after the moves, from the mover's side (dot product = cosine)."""
    vectors = np.stack([encode_board(f, m == "white") for f, m in zip(df["fen"], df["mover"])])
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)  # unit length: dot = cosine


def _signature(df: pd.DataFrame, columns: list[str]) -> pd.Series:
    """One string key per row joining the given columns (empty keys when no column is given)."""
    return df[columns].astype(str).agg("|".join, axis=1) if columns else pd.Series("", index=df.index)


class RetrievalBaseline:
    """Fit on training examples (with engine features), then predict test comments."""

    def fit(self, train: pd.DataFrame) -> "RetrievalBaseline":
        """Index the training rows: exact (position, move) keys, board vectors and the row groups of each signature level. Returns self."""
        train = train.sort_values(["game_id", "move_number", "mover"]).reset_index(drop=True)
        self.comments = train["comment"].tolist()
        keys = position_key(train["previous_fen"], train["move_san"])
        self.exact = {k: i for i, k in reversed(list(enumerate(keys)))}  # first occurrence wins
        self.vectors = _encode_all(train)
        self.groups = [_signature(train, cols).groupby(_signature(train, cols)).indices
                       for cols in SIGNATURE_LEVELS]
        return self

    def predict(self, test: pd.DataFrame, batch_size: int = 2048) -> tuple[list[str], list[str]]:
        """Comments for every test row, and how each was found ("exact" or "level<k>")."""
        test = test.reset_index(drop=True)
        keys = position_key(test["previous_fen"], test["move_san"])
        found = np.array([self.exact.get(k, -1) for k in keys])
        source = np.where(found >= 0, "exact", "").astype(object)
        vectors = _encode_all(test)

        todo = np.flatnonzero(found < 0)
        for level, cols in enumerate(SIGNATURE_LEVELS):
            if len(todo) == 0:
                break
            signatures = _signature(test.iloc[todo], cols)
            remaining = []
            for sig, rows in signatures.groupby(signatures).indices.items():
                rows = todo[rows]
                candidates = self.groups[level].get(sig)
                if candidates is None:
                    remaining.extend(rows)
                    continue
                for start in range(0, len(rows), batch_size):
                    batch = rows[start : start + batch_size]
                    similarity = vectors[batch] @ self.vectors[candidates].T
                    found[batch] = candidates[similarity.argmax(axis=1)]  # ties: first in game order
                    source[batch] = f"level{level}"
            todo = np.array(sorted(remaining), dtype=int)
        return [self.comments[i] for i in found], source.tolist()
