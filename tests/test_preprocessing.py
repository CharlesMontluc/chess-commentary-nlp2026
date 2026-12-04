"""Unit tests for src/preprocessing.py."""

import chess
import pandas as pd
import pytest

from src.preprocessing import (
    add_comment_columns,
    add_move_columns,
    assign_splits,
    clean_comment,
    fix_glued_words,
    flag_duplicates,
    has_chess_vocab,
    is_chatty,
    is_engine_output,
    looks_english,
    normalise_whitespace,
    parse_concepts,
    replay_move,
    split_sentences,
    truncate_comment,
)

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


# ---------------------------------------------------------------- cleaning


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("mate inabout three moves", "mate in about three moves"),
        ("wait amoment for thethreat", "wait a moment for the threat"),
        ("ofthe inthe", "of the in the"),  # frequent web typos are in wordfreq, still fixed
        ("WhenBlack plays", "When Black plays"),  # capital letters are kept
        ("(thebishop!)", "(the bishop!)"),  # surrounding punctuation is kept
        ("pawnson thekingside", "pawns on the kingside"),
    ],
)
def test_fix_glued_words_splits_glued_words(raw: str, expected: str) -> None:
    assert fix_glued_words(raw) == expected


@pytest.mark.parametrize(
    "text",
    [
        "Nxf7 O-O 0-0-0 O-O-O e4 exd5+ e8=Q Qxf7# Nf3!? 12...Bb4",  # chess notation
        "forking counterplay kingside zwischenzug fianchettoed",  # chess words
        "Najdorf Anand Morozevich Gameknot",  # names: never split into "An and"
        "thereby annotator onto",  # real words found to be split wrongly before
        "affraid abscence",  # typos: split pieces would not be real words
        "GM NN USA",  # all-caps acronyms
    ],
)
def test_fix_glued_words_leaves_correct_text_untouched(text: str) -> None:
    assert fix_glued_words(text) == text


CLEANING_CFG = {
    "fix_glued_words": True,
    "glued": {"min_token_len": 4, "unknown_zipf": 1.0, "piece_zipf": 3.0},
    "min_words": 3,
    "max_words": 40,
    "long_comments": "truncate",
    "truncate": {"max_sentences": 2, "max_words": 80},
}


def test_clean_comment_skips_non_english_comments() -> None:
    portuguese = "Obviamente, se as brancas tivessem jogado Qd2, perderiam a torre de a1."
    assert not looks_english(portuguese)
    assert clean_comment(portuguese, CLEANING_CFG) == portuguese  # not "bran cas", "jog a do"
    assert looks_english("Mate in 1. The rook is pinned.")  # chess words are shared, no vote
    assert clean_comment("  thethreat  is  real ", CLEANING_CFG) == "the threat is real"


# ---------------------------------------------------------------- long comments


def test_split_sentences_ignores_move_numbers_and_abbreviations() -> None:
    text = "21. Rd2 was bad. Better was 21... Nf6, e.g. Black keeps control. White then plays 8. ... Ke8 here."
    assert split_sentences(text) == [
        "21. Rd2 was bad.",
        "Better was 21... Nf6, e.g. Black keeps control.",
        "White then plays 8. ... Ke8 here.",
    ]


def test_split_sentences_merges_annotation_glyphs() -> None:
    assert split_sentences("! The pin hurts. Black is lost.") == ["! The pin hurts.", "Black is lost."]


def test_truncate_comment_keeps_first_sentences() -> None:
    assert truncate_comment("One idea. Two ideas! Three? Four.", 2) == "One idea. Two ideas!"
    assert truncate_comment("Only one sentence here", 2) == "Only one sentence here"


def _comment_frame(comments: list[str]) -> pd.DataFrame:
    n = len(comments)
    return pd.DataFrame(
        {"comment": comments, "game_id": [f"g{i}" for i in range(n)], "move_number": [1] * n, "mover": ["white"] * n}
    )


LONG_TWO_PARTS = "The knight is pinned to the queen. " * 3 + "White should break the pin with h3 now."  # 4 sentences, 29 words


def test_long_comment_modes() -> None:
    long_comment = LONG_TWO_PARTS + " Then the bishop retreats to g4 or h5 and the attack slows."  # 5 sentences, 41 words
    one_long_sentence = "This " + "very " * 90 + "long move is bad."  # 1 sentence, > 80 words

    truncate = add_comment_columns(_comment_frame([long_comment, one_long_sentence]), CLEANING_CFG)
    assert truncate.loc[0, "comment"] == "The knight is pinned to the queen. The knight is pinned to the queen."
    assert truncate["truncated"].tolist() == [True, False]
    assert truncate["too_long"].tolist() == [False, True]  # cannot be cut, still > 80 words
    assert truncate.loc[0, "comment_raw"] == long_comment  # raw text kept

    drop = add_comment_columns(_comment_frame([long_comment]), {**CLEANING_CFG, "long_comments": "drop"})
    assert drop.loc[0, "comment"] == long_comment
    assert drop["truncated"].tolist() == [False]
    assert drop["too_long"].tolist() == [True]

    with pytest.raises(ValueError):
        add_comment_columns(_comment_frame([long_comment]), {**CLEANING_CFG, "long_comments": "keep"})


def test_normalise_whitespace() -> None:
    assert normalise_whitespace("  a\n\tb   c ") == "a b c"
    assert normalise_whitespace("Black\u2019s move") == "Black's move"


def test_has_chess_vocab() -> None:
    assert has_chess_vocab("Blunder: drops the knight after Qxf7")
    assert has_chess_vocab("He castles O-O")
    assert has_chess_vocab("e4 is best")
    assert not has_chess_vocab("Thanks for reading!")
    assert not has_chess_vocab("I had pineapple for lunch")  # "pin" must not match "pineapple"


def test_is_chatty() -> None:
    assert is_chatty("Thanks for reading. Please R&C!")
    assert is_chatty("Time: 32m")
    assert not is_chatty("The pawn is weak thanks to the pin on c6")
    assert not is_chatty("Black takes the knight on f6")
    assert is_chatty("I hope you enjoyed the game")
    assert not is_chatty("Black enjoys a healthy space advantage")


def test_is_engine_output() -> None:
    assert is_engine_output("Alternative variation: 31. Nxf6 Qxf7 32. Qxc2 gxf6 $16")
    assert is_engine_output("Mistake: +0.61 » 10. Nc3 Kc7 Best: +3.20 » 10. Nxe5")
    assert is_engine_output("Computer Analysis: Mate in 5")
    assert is_engine_output("(-2.82)")
    assert not is_engine_output("Blunder: drops the knight after Qxf7")  # human style
    assert not is_engine_output("The computer analysis views this move as an inaccuracy")
    assert not is_engine_output("Fritz likes this move.")


def test_flag_duplicates_keeps_one_and_ignores_row_order() -> None:
    df = pd.DataFrame(
        {
            "game_id": ["g2", "g1", "g1", "g3"],
            "move_number": [1, 5, 2, 1],
            "mover": ["white"] * 4,
            "comment": ["I take back.", "i take back.", "I take back.", "Something else"],
        }
    )
    flags = flag_duplicates(df)
    # Canonical occurrence = first in (game_id, move_number) order: g1, move 2 (row 2).
    assert flags.tolist() == [True, True, False, False]
    shuffled = df.sample(frac=1, random_state=0)
    assert flag_duplicates(shuffled).sort_index().tolist() == flags.tolist()


# ---------------------------------------------------------------- split

RATIOS = {"train": 0.7, "val": 0.1, "test": 0.2}


def _toy_rows(n_games: int = 200) -> pd.DataFrame:
    """Several rows per game, like the real data (1 to 5 comments per game)."""
    rows = [(f"game_{g}", m) for g in range(n_games) for m in range(1 + g % 5)]
    return pd.DataFrame(rows, columns=["game_id", "move_number"])


def test_split_has_zero_game_overlap_and_expected_sizes() -> None:
    df = _toy_rows()
    df["split"] = assign_splits(df["game_id"], RATIOS, seed=42)
    games = {name: set(df.loc[df["split"] == name, "game_id"]) for name in RATIOS}
    assert not games["train"] & games["val"]
    assert not games["train"] & games["test"]
    assert not games["val"] & games["test"]
    assert {name: len(g) for name, g in games.items()} == {"train": 140, "val": 20, "test": 40}


def test_split_is_identical_after_shuffling_rows() -> None:
    df = _toy_rows()
    expected = assign_splits(df["game_id"], RATIOS, seed=42)
    shuffled = df.sample(frac=1, random_state=123)
    result = assign_splits(shuffled["game_id"], RATIOS, seed=42)
    pd.testing.assert_series_equal(result.sort_index(), expected)


def test_split_depends_on_seed() -> None:
    df = _toy_rows()
    assert not assign_splits(df["game_id"], RATIOS, 1).equals(assign_splits(df["game_id"], RATIOS, 2))


def test_split_rejects_bad_ratios() -> None:
    with pytest.raises(ValueError):
        assign_splits(_toy_rows()["game_id"], {"train": 0.7, "val": 0.2, "test": 0.2}, seed=0)
