"""Tests for the claim ids of the hand-labelling files."""

import pytest

from src.annotations import claim_index
from src.factuality import Claim


def test_claim_index_finds_first_match_and_rejects_unknown_claims():
    claims = [Claim("notation", "san", "Nf3", True), Claim("check", "gives_check", "check", False),
              Claim("notation", "san", "Nf3", True)]
    assert claim_index(claims, "check", "check") == 1
    assert claim_index(claims, "notation", "Nf3") == 0
    with pytest.raises(ValueError):
        claim_index(claims, "pin", "pins")


def test_checker_accuracy_separates_extraction_and_verification_errors():
    import pandas as pd

    from src.annotations import checker_accuracy

    sheet = pd.DataFrame({
        "kind": ["check", "check", "check", "check", "check", "pin"],
        "checker_says_correct": ["True", "True", "False", "False", "True", "True"],
        "your_label": ["correct", "incorrect", "incorrect", "not_a_claim", "unsure", ""],
    })
    row = checker_accuracy(sheet).set_index("kind").loc["check"]
    assert row["labelled"] == 5 and row["unsure"] == 1 and row["not a claim"] == 1
    assert row["extraction error %"] == 25.0           # 1 of the 4 decided labels
    assert row["real claims"] == 3                     # correct / incorrect only
    assert row["checker accuracy %"] == round(100 * 2 / 3, 1)  # agrees on rows 1 and 3
    assert row["right when it says correct %"] == 50.0
    assert row["right when it says incorrect %"] == 100.0
    assert checker_accuracy(sheet).set_index("kind").loc["pin", "labelled"] == 0  # empty label = not labelled
