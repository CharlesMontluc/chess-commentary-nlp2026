"""Unit tests for src/metrics.py."""

import math

import numpy as np
import sacrebleu

from src.metrics import (
    bleu_fn,
    bootstrap_ci,
    chrf_fn,
    distinct_fn,
    mean_fn,
    paired_bootstrap,
    ratio_fn,
    rouge_l,
)

REFS = ["The knight is pinned to the queen.", "Blunder: drops the rook after Qxf7.", "White castles.",
        "A strong central pawn move.", "Black resigns here."]
HYPS = ["The knight is pinned.", "Blunder: drops the knight after Qxf7.", "White castles kingside.",
        "A weak pawn move.", "Black resigns."]
ALL = np.arange(len(REFS))


def test_bleu_and_chrf_match_sacrebleu_corpus_scores() -> None:
    assert math.isclose(bleu_fn(HYPS, REFS)(ALL), sacrebleu.corpus_bleu(HYPS, [REFS]).score)
    assert math.isclose(chrf_fn(HYPS, REFS)(ALL), sacrebleu.corpus_chrf(HYPS, [REFS]).score)


def test_rouge_l_identical_and_disjoint() -> None:
    scores = rouge_l(["white castles", "white castles"], ["white castles", "black resigns"])
    assert scores.tolist() == [1.0, 0.0]


def test_distinct_n() -> None:
    assert math.isclose(distinct_fn(["good move", "good move", "good move"], 1)(np.arange(3)), 2 / 6)
    assert distinct_fn(["a b", "c d"], 2)(np.arange(2)) == 1.0


def test_distinct_n_bootstrap_interval_contains_point() -> None:
    # Regression: with a plain bootstrap, repeated rows pushed the interval below the point.
    # Word frequencies follow a Zipf law, like real text (5,000 word types).
    rng = np.random.default_rng(0)
    ranks = np.minimum(rng.zipf(1.3, size=(2000, 10)), 5000)
    hyps = [" ".join(f"w{r}" for r in row) for row in ranks]
    point, low, high = bootstrap_ci(distinct_fn(hyps, 1, sample_size=200), 2000, n_boot=200)
    assert low <= point <= high


def test_mean_and_ratio() -> None:
    assert mean_fn([1, 2, 3])(np.array([0, 2])) == 2.0
    precision = ratio_fn([1, 0, 2], [1, 1, 2])  # correct claims / claims
    assert precision(np.arange(3)) == 3 / 4
    assert math.isnan(ratio_fn([0], [0])(np.array([0])))  # no claim at all


def test_bootstrap_ci_is_reproducible_and_contains_point() -> None:
    values = np.random.default_rng(0).normal(size=200)
    point, low, high = bootstrap_ci(mean_fn(values), 200, n_boot=500, seed=1)
    assert low <= point <= high
    assert bootstrap_ci(mean_fn(values), 200, n_boot=500, seed=1) == (point, low, high)


def test_paired_bootstrap() -> None:
    a = np.random.default_rng(0).uniform(size=300)
    same = paired_bootstrap(mean_fn(a), mean_fn(a), 300, n_boot=500)
    assert same["delta"] == 0 and same["p_value"] == 1.0
    better = paired_bootstrap(mean_fn(a + 0.2), mean_fn(a), 300, n_boot=500)
    assert better["delta"] > 0 and better["p_value"] < 0.01 and better["low"] > 0
