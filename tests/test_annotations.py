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
