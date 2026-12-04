"""Unit tests for src/engine_features.py (no Stockfish needed: analyses are given by hand)."""

import chess

from src.engine_features import Analysis, analyse_fen, find_pins, fork_targets, material_balance, move_class, move_features

ENGINE_CFG = {"mate_cp": 1000, "pv_plies": 4, "thresholds": {"inaccuracy": 50, "mistake": 100, "blunder": 300}}


def test_material_balance() -> None:
    assert material_balance(chess.Board(), chess.WHITE) == 0
    board = chess.Board("4k3/8/8/8/8/8/8/R3K3 w - - 0 1")  # white has an extra rook
    assert material_balance(board, chess.WHITE) == 5
    assert material_balance(board, chess.BLACK) == -5


def test_find_pins_absolute_and_relative() -> None:
    absolute = chess.Board("4k3/8/2n5/1B6/8/8/8/4K3 b - - 0 1")  # Bb5 pins Nc6 to the king
    assert find_pins(absolute) == [{"by": "white", "pinned": "knight", "to": "king"}]
    relative = chess.Board("4q2k/8/8/4n3/8/8/8/4R1K1 b - - 0 1")  # Re1 pins Ne5 to the queen
    assert find_pins(relative) == [{"by": "white", "pinned": "knight", "to": "queen"}]


def test_skewer_is_not_a_pin() -> None:
    # Bb5 attacks a rook with a (less valuable) knight behind it: a skewer, not a pin.
    assert find_pins(chess.Board("7k/3n4/2r5/1B6/8/8/8/K7 b - - 0 1")) == []


def test_pawn_in_front_of_a_minor_piece_is_not_a_pin() -> None:
    # After 1.e4 d5 2.Qg4 the queen looks at g7 with the g8 knight behind: not a pin.
    board = chess.Board("rnbqkbnr/ppp1pppp/8/3p4/4P1Q1/8/PPPP1PPP/RNB1KBNR b KQkq - 1 2")
    assert find_pins(board) == []


def test_fork_targets() -> None:
    board = chess.Board("r3k3/2N5/8/8/8/8/8/4K3 b - - 0 1")  # Nc7 forks king and rook
    assert fork_targets(board, chess.C7) == ["king", "rook"]
    assert fork_targets(board, chess.E1) == []  # a single target is not a fork


def test_move_class_thresholds() -> None:
    t = ENGINE_CFG["thresholds"]
    assert move_class(0, True, t) == "best"
    assert move_class(10, False, t) == "good"
    assert [move_class(cp, False, t) for cp in (50, 100, 300)] == ["inaccuracy", "mistake", "blunder"]


def test_checkmate_needs_no_engine() -> None:
    mated = "r1bqkb1r/pppp1Qpp/2n2n2/4p3/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 0 4"
    assert analyse_fen(mated) == Analysis(cp=-1000, mate=0, pv=[])


def test_move_features_mating_move() -> None:
    before = "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4"
    f = move_features(before, "h5f7", Analysis(1000, 1, ["h5f7"]), Analysis(-1000, 0, []), ENGINE_CFG)
    assert f["is_checkmate"] and f["gives_check"] and f["is_capture"]
    assert f["captured_piece"] == "pawn" and f["moved_piece"] == "queen"
    assert (f["eval_before"], f["eval_after"], f["cp_loss"]) == (1000, 1000, 0)
    assert f["mate_after"] == 0 and f["move_class"] == "best"


def test_move_features_queen_blunder() -> None:
    # 1.e4 d5 2.Qg4?? Bxg4: the engine reply line takes the queen.
    before = "rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"
    f = move_features(before, "d1g4", Analysis(30, None, ["e4d5"]), Analysis(850, None, ["c8g4"]), ENGINE_CFG)
    assert (f["eval_before"], f["eval_after"], f["cp_loss"]) == (30, -850, 880)
    assert f["move_class"] == "blunder" and not f["is_best"]
    assert f["best_move_san"] == "exd5"
    assert f["pieces_lost_line"] == ["queen"] and f["material_after_line"] == -9
