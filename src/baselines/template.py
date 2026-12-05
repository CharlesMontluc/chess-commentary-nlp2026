"""Template baseline: one short comment written by rules over the Stockfish features.

It is factual by construction (every statement comes from the engine) but has no style
or variety: it shows how far a purely engine-grounded comment gets on text metrics.
Rules are tried in order; the first one that applies writes the comment.
"""

import chess

PIECE_ORDER = ["queen", "rook", "bishop", "knight", "pawn"]  # most valuable first
BAD_MOVE_LABELS = {"blunder": "Blunder", "mistake": "A mistake", "inaccuracy": "An inaccuracy"}


def _most_valuable(pieces: list[str]) -> str:
    return min(pieces, key=PIECE_ORDER.index)


def _mate(row: dict) -> int | None:
    """Signed distance to mate after the move (mover's view), None if no forced mate.
    Parquet stores missing integers as NaN, hence the NaN test (NaN != NaN)."""
    value = row["mate_after"]
    return None if value is None or value != value else int(value)


def _reply_san(row: dict) -> str | None:
    """The engine's best reply in SAN, e.g. "Bxg4" (None if there is no reply)."""
    if not isinstance(row["reply_uci"], str):  # missing values are NaN after parquet
        return None
    board = chess.Board(row["previous_fen"])
    board.push_uci(row["move_uci"])
    return board.san(chess.Move.from_uci(row["reply_uci"]))


def _bad_move(label: str, row: dict) -> str:
    """Comment for an inaccuracy / mistake / blunder: why it is bad, or what was better."""
    mate, lost, reply = _mate(row), list(row["pieces_lost_line"]), _reply_san(row)
    if mate is not None and mate < 0:
        return f"{label}: allows mate in {-mate}."
    if row["material_after_line"] < row["material_before"] and lost and reply:
        return f"{label}: drops the {_most_valuable(lost)} after {reply}."
    return f"{label}, {row['best_move_san']} was better."


def generate(row: dict) -> str:
    """Write the template comment for one example (a row with engine features)."""
    if row["is_checkmate"]:
        return "Checkmate."
    if row["move_class"] in BAD_MOVE_LABELS:
        return _bad_move(BAD_MOVE_LABELS[row["move_class"]], row)

    mate, won, forked = _mate(row), list(row["pieces_won_line"]), list(row["fork_targets"])
    own_move_number = int(row["previous_fen"].split()[5])
    if forked:
        return f"Forks the {forked[0]} and the {forked[1]}."  # forking the king implies check
    if mate is not None and mate > 0:
        text = f"Now there is a forced mate in {mate}."
    elif row["is_capture"] and row["material_after_line"] > row["material_before"] and won:
        text = f"Wins the {_most_valuable(won)}."
    elif row["is_capture"]:
        text = f"Takes the {row['captured_piece']}."
    elif row["pins_by_mover_after"] > 0 and row["pins_after"] > row["pins_before"]:
        text = "Pins a piece."
    elif row["is_castling"]:
        text = "Castles, bringing the king to safety."
    elif row["is_promotion"]:
        text = "Promotes the pawn."
    elif own_move_number <= 10 and row["moved_piece"] in ("knight", "bishop"):
        text = f"Develops the {row['moved_piece']}."
    elif row["move_class"] == "best":
        text = "The best move."
    else:
        text = "A solid move."
    if row["gives_check"]:
        text = text.rstrip(".") + ", with check."
    return text
