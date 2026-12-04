"""Unit tests for the template and retrieval baselines."""

import chess
import numpy as np
import pandas as pd

from src.baselines.retrieval import RetrievalBaseline, encode_board
from src.baselines.template import generate
from src.engine_features import Analysis, move_features

CFG = {"mate_cp": 1000, "pv_plies": 4, "thresholds": {"inaccuracy": 50, "mistake": 100, "blunder": 300}}


def example(fen: str, uci: str, before: Analysis, after: Analysis) -> dict:
    return {"previous_fen": fen, "move_uci": uci, **move_features(fen, uci, before, after, CFG)}


def test_template_blunder_names_lost_piece_and_refutation() -> None:
    fen = "rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"  # 2.Qg4?? Bxg4
    row = example(fen, "d1g4", Analysis(30, None, ["e4d5"]), Analysis(850, None, ["c8g4"]))
    assert generate(row) == "Blunder: drops the queen after Bxg4."


def test_template_checkmate_and_development() -> None:
    mate_fen = "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4"
    assert generate(example(mate_fen, "h5f7", Analysis(1000, 1, ["h5f7"]), Analysis(-1000, 0, []))) == "Checkmate."
    start = chess.STARTING_FEN
    assert generate(example(start, "g1f3", Analysis(20, None, ["e2e4"]), Analysis(-15, None, ["d7d5"]))) == \
        "Develops the knight."


def test_encode_board_is_from_the_movers_point_of_view() -> None:
    after_nf3 = "rnbqkbnr/pppppppp/8/8/8/5N2/PPPPPPPP/RNBQKB1R b KQkq - 1 1"
    after_nf6 = "rnbqkb1r/pppppppp/5n2/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 1 1"  # Black's mirror image
    assert np.array_equal(encode_board(after_nf3, True), encode_board(after_nf6, False))


def _rows(entries: list[tuple[str, str, str, str]]) -> pd.DataFrame:
    """Build rows from (game_id, fen_before, san, comment)."""
    rows = []
    for game, fen, san, comment in entries:
        board = chess.Board(fen)
        move = board.parse_san(san)
        capture, mover = board.is_capture(move), "white" if board.turn else "black"
        piece = chess.piece_name(board.piece_at(move.from_square).piece_type)
        board.push(move)
        rows.append({"game_id": game, "move_number": 1, "mover": mover, "previous_fen": fen, "move_san": san,
                     "fen": board.fen(), "comment": comment, "move_class": "good", "moved_piece": piece,
                     "is_capture": capture, "gives_check": board.is_check()})
    return pd.DataFrame(rows)


def test_retrieval_exact_match_then_same_kind_of_move() -> None:
    start = chess.STARTING_FEN
    after_e4_e5 = "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"
    exd = "rnbqkbnr/ppp2ppp/8/3pp3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 3"
    train = _rows([("g1", start, "Nf3", "Knight out."), ("g2", start, "e4", "King's pawn."),
                   ("g3", exd, "exd5", "Takes in the centre.")])
    model = RetrievalBaseline().fit(train)
    test = _rows([("t1", start, "e4", "?"), ("t2", after_e4_e5, "Nf3", "?"),
                  ("t3", "rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2", "exd5", "?")])
    comments, source = model.predict(test)
    assert comments[0] == "King's pawn." and source[0] == "exact"
    assert comments[1] == "Knight out." and source[1] == "level0"  # same signature: quiet knight move
    assert comments[2] == "Takes in the centre." and source[2] == "level0"  # a pawn capture matches a capture
