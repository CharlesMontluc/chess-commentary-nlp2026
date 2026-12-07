"""Tests for the decoding choice rule (src/decoding_choice.py)."""

from src.decoding_choice import choose_decoding

M = "flan"


def results(**systems: tuple[float, float]) -> dict:
    """systems: decoding -> (distinct_2, false_claim_rate)."""
    return {"scores": {f"{M}[{d}]": {"all": {"distinct_2": [d2, 0, 1], "false_claim_rate": [f, 0, 1]}}
                       for d, (d2, f) in systems.items()}}


def test_lowest_false_claim_rate_among_diverse_enough_decodings():
    r = results(greedy=(0.07, 0.08), a=(0.25, 0.12), b=(0.22, 0.10), c=(0.30, 0.02))
    chosen, report = choose_decoding(r, M, ["a", "b", "c"], 3.0)
    assert chosen == "c" and abs(report["distinct_2_floor"] - 0.21) < 1e-9
    r = results(greedy=(0.07, 0.08), a=(0.25, 0.12), b=(0.22, 0.10), c=(0.20, 0.02))  # c is below 3 x 0.07
    assert choose_decoding(r, M, ["a", "b", "c"], 3.0)[0] == "b"


def test_greedy_when_no_decoding_is_diverse_enough():
    r = results(greedy=(0.07, 0.08), a=(0.10, 0.01), b=(0.20, 0.05))
    chosen, report = choose_decoding(r, M, ["a", "b"], 3.0)
    assert chosen == "greedy" and not any(row["qualifies"] for d, row in report["decodings"].items() if d != "greedy")
