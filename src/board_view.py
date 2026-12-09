"""Display helpers for a chess move and its engine data (the labelling tools).

The same helpers as in tools/label_app.py (kept there unchanged), shared here for
tools/error_app.py.
"""

import chess


def missing(value) -> bool:
    """True for None and NaN (missing values after a parquet round trip)."""
    return value is None or value != value  # NaN after parquet


def move_number_text(board: chess.Board, san: str) -> str:
    """29... Nc2 / 29. Nc2"""
    return f"{board.fullmove_number}{'.' if board.turn == chess.WHITE else '...'} {san}"


def lichess(fen: str) -> str:
    """Lichess analysis-board URL of a FEN."""
    return "https://lichess.org/analysis/standard/" + fen.replace(" ", "_")


def score_text(cp, mate) -> str:
    """An evaluation from the mover's point of view, e.g. +0.35 or mate in 3."""
    if not missing(mate):
        mate = int(mate)
        return "mate delivered" if mate == 0 else f"mover mates in {mate}" if mate > 0 else f"mover gets mated in {-mate}"
    return f"{int(cp) / 100:+.2f}"


def line_san(board: chess.Board, ucis) -> str:
    """An engine line (UCI moves from `board`) in numbered SAN."""
    moves = []
    for uci in list(ucis) if ucis is not None else []:
        try:
            moves.append(chess.Move.from_uci(uci))
        except ValueError:
            break
    try:
        return board.variation_san(moves) if moves else "-"
    except (ValueError, AssertionError):
        return " ".join(m.uci() for m in moves)


def names(values) -> str:
    """A comma-separated list of the values, or "none"."""
    values = [str(v) for v in (values if values is not None else [])]
    return ", ".join(values) if values else "none"


def engine_table(row: dict, after: chess.Board) -> str:
    """Markdown table of the engine data of a row."""
    best = "yes (engine's first choice)" if row["is_best"] else "no"
    items = [
        ("Move class", f"**{row['move_class']}** (centipawn loss {int(row['cp_loss'])}; best move played: {best})"),
        ("Eval before -> after (mover's view)",
         f"{score_text(row['eval_before'], row['mate_before'])} -> {score_text(row['eval_after'], row['mate_after'])}"),
        ("Engine's best move", row["best_move_san"] if isinstance(row["best_move_san"], str) else "-"),
        ("Engine line after the move", line_san(after, row["pv_after"])),
        ("Capture", row["captured_piece"] if isinstance(row["captured_piece"], str) else "no"),
        ("Check / checkmate", f"{'yes' if row['gives_check'] else 'no'} / {'yes' if row['is_checkmate'] else 'no'}"),
        ("Material (mover - opponent)", f"before {row['material_before']}, after the move {row['material_after_move']}, "
                                        f"after the engine line {row['material_after_line']}"),
        ("Won / lost along the line", f"won: {names(row['pieces_won_line'])}; lost: {names(row['pieces_lost_line'])}"),
        ("Fork by the moved piece", names(row["fork_targets"])),
        ("Pins on the board", f"before {row['pins_before']}, after {row['pins_after']} "
                              f"({row['pins_by_mover_after']} by the mover)"),
    ]
    return "| | |\n|---|---|\n" + "\n".join(f"| {k} | {v} |" for k, v in items)
