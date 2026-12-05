"""The model input: one example (position, move, engine features, concepts) as text.

One line with " | " between fields. T5's tokenizer turns newlines into spaces, so a
visible separator is clearer than line breaks. Every model (Flan-T5, Qwen) uses this text.

Example (black's 29th move, with engine features and concepts):
  comment on this chess move | position: 6k1/p1r2pp1/... b - - 1 29 | move: 29... Nc2
  (black knight) | engine: mistake, loss 105 cp, eval 536 -> 431 for the mover, best Nb3,
  reply Qc1 | line: wins bishop | fork: queen, rook | concepts: fork

The two blocks the ablations remove:
  * engine features: everything from "engine:" to "pins:" (Stockfish only);
  * concepts: the dataset's concept tags.
"""

import numpy as np

from src.data import mate_after, reply_san

TASK = "comment on this chess move"


def _names(values: object) -> list[str]:
    """A list column (numpy array after parquet) as a plain list of strings."""
    return [str(v) for v in (values if isinstance(values, (list, np.ndarray)) else [])]


def move_text(row: dict) -> str:
    """The move with its number and what it does on the board, e.g. "29... Nc2 (black knight)"."""
    number, side = int(row["previous_fen"].split()[5]), row["previous_fen"].split()[1]
    text = f"{number}. {row['move_san']}" if side == "w" else f"{number}... {row['move_san']}"
    facts = [f"{'white' if side == 'w' else 'black'} {row['moved_piece']}"]
    if isinstance(row["captured_piece"], str):  # missing values are NaN after parquet
        facts.append(f"takes {row['captured_piece']}")
    facts += [name for name, flag in (("castling", row["is_castling"]), ("promotion", row["is_promotion"]),
                                      ("checkmate", row["is_checkmate"]),
                                      ("check", row["gives_check"] and not row["is_checkmate"])) if flag]
    return f"{text} ({', '.join(facts)})"


def engine_text(row: dict) -> list[str]:
    """The Stockfish fields (all from the mover's point of view)."""
    engine = (f"engine: {row['move_class']}, loss {int(row['cp_loss'])} cp, "
              f"eval {int(row['eval_before'])} -> {int(row['eval_after'])} for the mover")
    if isinstance(row["best_move_san"], str):
        engine += f", best {row['best_move_san']}"
    reply = reply_san(row)
    if reply:
        engine += f", reply {reply}"
    mate = mate_after(row)
    if mate is not None and mate > 0:
        engine += f", mover mates in {mate}"
    elif mate is not None and mate < 0:
        engine += f", mover gets mated in {-mate}"
    fields = [engine]
    won, lost = _names(row["pieces_won_line"]), _names(row["pieces_lost_line"])
    if won or lost:
        fields.append("line: " + "; ".join(part for part in (
            "wins " + ", ".join(won) if won else "", "loses " + ", ".join(lost) if lost else "") if part))
    forked = _names(row["fork_targets"])
    if forked:
        fields.append("fork: " + ", ".join(forked))
    if row["pins_by_mover_after"] > 0:
        fields.append(f"pins: {int(row['pins_by_mover_after'])} by the mover")
    return fields


def build_source(row: dict, engine_features: bool = True, concepts: bool = True) -> str:
    """The input text of one example; the two flags are the input ablations."""
    fields = [TASK, f"position: {row['previous_fen']}", f"move: {move_text(row)}"]
    if engine_features:
        fields += engine_text(row)
    if concepts:
        tags = _names(row["concepts"])
        fields.append("concepts: " + (", ".join(tags) if tags else "none"))
    return " | ".join(fields)
