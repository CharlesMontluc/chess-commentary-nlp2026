"""Unit tests for src/factuality.py (features built from hand-written engine analyses)."""

from src.engine_features import Analysis, move_features
from src.factuality import claim_counts, extract_claims

CFG = {"mate_cp": 1000, "pv_plies": 4, "thresholds": {"inaccuracy": 50, "mistake": 100, "blunder": 300}}
THRESHOLDS = CFG["thresholds"]

# 1.e4 d5 2.Qg4?? (the engine reply Bxg4 wins the queen)
BLUNDER_FEN = "rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"
BLUNDER = move_features(BLUNDER_FEN, "d1g4", Analysis(30, None, ["e4d5"]), Analysis(850, None, ["c8g4"]), CFG)
# Scholar's mate: 4.Qxf7#
MATE_FEN = "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4"
MATE = move_features(MATE_FEN, "h5f7", Analysis(1000, 1, ["h5f7"]), Analysis(-1000, 0, []), CFG)


def verdicts(comment: str, fen: str, move: str, features: dict) -> dict[tuple[str, str], bool]:
    return {(c.kind, c.label): c.correct for c in extract_claims(comment, fen, move, features, THRESHOLDS)}


def test_true_claims_about_a_blunder() -> None:
    v = verdicts("Blunder: drops the queen after Bxg4.", BLUNDER_FEN, "d1g4", BLUNDER)
    assert v == {("move_quality", "blunder"): True, ("material", "loses"): True, ("notation", "move"): True}


def test_false_claims_about_a_blunder() -> None:
    v = verdicts("Good move, wins a pawn. Then Qxf7 is coming.", BLUNDER_FEN, "d1g4", BLUNDER)
    assert v == {("move_quality", "good"): False, ("material", "wins"): False, ("notation", "move"): False}


def test_claims_about_a_mating_capture() -> None:
    v = verdicts("Takes the pawn with check, and it is checkmate!", MATE_FEN, "h5f7", MATE)
    assert v == {("check", "gives_check"): True, ("mate", "mate"): True, ("material", "takes"): True}


def test_subject_white_or_black_changes_who_gains() -> None:
    # White (the mover) loses the queen after 2.Qg4??: "Black wins the queen" is true.
    assert verdicts("Black wins the queen.", BLUNDER_FEN, "d1g4", BLUNDER) == {("material", "wins"): True}
    assert verdicts("White wins the queen.", BLUNDER_FEN, "d1g4", BLUNDER) == {("material", "wins"): False}


def test_question_marks_in_prose_are_not_quality_claims() -> None:
    assert verdicts("Why not Nf3?", BLUNDER_FEN, "d1g4", BLUNDER) == {("notation", "move"): True}
    assert verdicts("?? Terrible.", BLUNDER_FEN, "d1g4", BLUNDER) == {("move_quality", "blunder"): True}
    assert verdicts("Qg4?? loses at once", BLUNDER_FEN, "d1g4", BLUNDER)[("move_quality", "blunder")]


def test_mate_and_pin_claims_without_any_mate_or_pin() -> None:
    v = verdicts("Threatens mate and pins the knight.", BLUNDER_FEN, "d1g4", BLUNDER)
    assert v == {("mate", "mate"): False, ("pin", "pin"): False}
    assert verdicts("Avoids stalemate.", BLUNDER_FEN, "d1g4", BLUNDER) == {}


def test_claim_counts() -> None:
    claims = extract_claims("Good move, wins a pawn. A pin.", BLUNDER_FEN, "d1g4", BLUNDER, THRESHOLDS)
    counts = claim_counts(claims)
    assert (counts["n_main"], counts["ok_main"]) == (1, 0)  # "Good move": the main metric (move quality, notation)
    assert (counts["n_material"], counts["ok_material"], counts["ok_verified"]) == (1, 0, 0)  # not main: only verified
    assert (counts["n_pin"], counts["ok_pin"]) == (1, 0)
    true_material = claim_counts(extract_claims("Black wins the queen.", BLUNDER_FEN, "d1g4", BLUNDER, THRESHOLDS))
    assert (true_material["n_main"], true_material["ok_verified"]) == (0, 1)


def test_missing_values_as_nan_like_after_parquet() -> None:
    # pandas turns None into NaN: a missing reply or capture must still count as missing.
    quiet = {**BLUNDER, "reply_uci": float("nan"), "captured_piece": float("nan")}
    v = verdicts("Takes material, then Bxg4.", BLUNDER_FEN, "d1g4", quiet)
    assert v[("material", "takes")] is False  # NaN capture must not count as a capture
    assert v[("notation", "move")] is True  # Bxg4 is still legal right after 2.Qg4 (no reply needed)


def test_engine_best_move_is_never_an_error() -> None:
    # Search noise: the engine's own move measured at 74 cp loss is still a "good" move.
    noisy_best = {**BLUNDER, "is_best": True, "cp_loss": 74}
    assert verdicts("The best move.", BLUNDER_FEN, "d1g4", noisy_best) == {("move_quality", "good"): True}
    assert verdicts("A mistake.", BLUNDER_FEN, "d1g4", noisy_best) == {("move_quality", "mistake"): False}
