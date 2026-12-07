"""Tests for src/compare_cached.py (paired test from cached predictions)."""

import pandas as pd

from src.compare_cached import has_cached_bertscore


def test_cached_bertscore_must_match_the_predictions(tmp_path):
    pd.DataFrame({"comment": ["a", "b"], "prediction": ["x", "y"], "bertscore": [0.1, 0.2]}).to_parquet(
        tmp_path / "sys.parquet")
    assert has_cached_bertscore(tmp_path, "sys", ["x", "y"])
    assert not has_cached_bertscore(tmp_path, "sys", ["x", "z"])  # other predictions: the cache does not apply
    assert not has_cached_bertscore(tmp_path, "other", ["x", "y"])  # no cache at all
    pd.DataFrame({"comment": ["a"], "prediction": ["x"]}).to_parquet(tmp_path / "nobert.parquet")
    assert not has_cached_bertscore(tmp_path, "nobert", ["x"])
