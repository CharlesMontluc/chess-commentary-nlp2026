"""Tests for the negation count (src/negation_check.py)."""

from src.factuality import Claim
from src.negation_check import is_negated, negated_spans, report


def test_negations_close_to_the_quality_word_are_found():
    assert [("not a good move"[s:e]) for s, e in negated_spans("not a good move")] == ["good move"]
    for text in ["It wasn't a blunder.", "No mistake here", "This is not the best move", "Never a good move"]:
        assert negated_spans(text), text
    for text in ["A good move.", "I'm not sure if it was a mistake", "Blunder, not a draw"]:
        assert not negated_spans(text), text  # no negation, a hedge further away, or a negation after the word


def test_only_the_scored_occurrence_counts():
    claim = Claim("move_quality", "good", "good move", True)
    assert not is_negated(claim, "h6 is a good move, but it is not a good move.")  # the first one is scored
    assert is_negated(claim, "Not a good move.")
    assert not is_negated(Claim("move_quality", "good", "!", True), "! not a good move")  # a glyph claim
    assert not is_negated(Claim("notation", "san", "Nf3", True), "not Nf3")


def test_report_has_counts_only():
    counts = {"comments": 10, "comments with a negated quality phrase": 2, "comments with a negated quality claim": 1,
              "negated claims": 1, "scored true": 1, "scored false": 0, "false-claim rate %": 10.0,
              "false-claim rate without negated claims %": 0.0}
    text = report({"human": counts}, {"labelled claims": 105, "move-quality claims": 15, "negated": 0})
    assert "| human | 10 | 2 | 1 | 1 | 1 | 0 | 10.00 | 0.00 |" in text and "0 of the 15" in text
