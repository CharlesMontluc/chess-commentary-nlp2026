"""Unit tests for src/metrics.py."""

import math

import numpy as np
import sacrebleu

from src.metrics import (
    bleu_fn,
    bootstrap_ci,
    chrf_fn,
    copy_flags,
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
    # 10 rows -> 6 rows sampled (60%): 2 distinct words out of 12
    assert math.isclose(distinct_fn(["good move"] * 10, 1)(np.arange(10)), 2 / 12)
    # 6 of the 10 rows, one bigram each; both bigrams always drawn (6 > 5 copies of each)
    assert math.isclose(distinct_fn(["a b", "c d"] * 5, 2)(np.arange(10)), 2 / 6)


def test_distinct_n_bootstrap_interval_contains_point() -> None:
    # Regression: with a plain bootstrap, repeated rows pushed the interval below the point.
    # Word frequencies follow a Zipf law, like real text (5,000 word types).
    rng = np.random.default_rng(0)
    ranks = np.minimum(rng.zipf(1.3, size=(2000, 10)), 5000)
    hyps = [" ".join(f"w{r}" for r in row) for row in ranks]
    point, low, high = bootstrap_ci(distinct_fn(hyps, 1, sample_size=200), 2000, n_boot=200)
    assert low <= point <= high


def test_distinct_n_small_subset_interval_contains_point() -> None:
    # Regression: on 300 rows, the point used 300 distinct rows but a resample only has ~190.
    rng = np.random.default_rng(1)
    ranks = np.minimum(rng.zipf(1.3, size=(300, 10)), 5000)
    hyps = [" ".join(f"w{r}" for r in row) for row in ranks]
    point, low, high = bootstrap_ci(distinct_fn(hyps, 1), 300, n_boot=200)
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


def test_copy_flags() -> None:
    source = ("comment on this chess move | move: 29. Qh4 (white queen) | engine: blunder, loss 497 cp, "
              "eval -150 -> -647 for the mover, best Qxf7, reply Qg6")
    hyps = ["A blunder, loss 497 cp, eval -150 -> -647 for the mover",  # 7 of its 8 4-grams copied
            "Qh4 is a blunder: the queen is lost after Qg6",            # words from the input, new order
            "Blunder, loss 497"]                                          # fewer than 4 words
    assert copy_flags(hyps, [source] * 3).tolist() == [1.0, 0.0, 0.0]
    # half of the 4-grams copied counts as copied, less does not
    assert copy_flags(["blunder loss 497 cp what a pity"], [source]).tolist() == [0.0]  # 1 of 4
    assert copy_flags(["loss 497 cp eval nice"], [source]).tolist() == [1.0]            # 1 of 2


def test_empty_pairs_flags_blank_hypotheses_or_references():
    from src.metrics import empty_pairs

    assert empty_pairs(["a", "", "  ", "b"], ["x", "y", "z", " "]).tolist() == [False, True, True, True]


def test_main_metric_verified_true_and_empty_rate():
    import numpy as np
    import pandas as pd

    from src.evaluate import score_functions
    from src.factuality import ALL_KINDS

    zeros = {f"{p}_{k}": 0 for k in ALL_KINDS for p in ("n", "ok")}
    claims = pd.DataFrame([
        {**zeros, "n_main": 2, "ok_main": 1, "ok_verified": 0},  # a false main claim
        {**zeros, "n_main": 0, "ok_main": 0, "ok_verified": 1, "n_check": 1, "ok_check": 1},  # a verified check
        {**zeros, "n_main": 0, "ok_main": 0, "ok_verified": 0},  # empty comment
    ])
    fns = score_functions(["Good move, Nf3.", "Check!", " "], None, claims, None)
    rows = np.arange(3)
    assert fns["claim_precision"](rows) == 0.5 and fns["false_claim_rate"](rows) == 1 / 3
    assert fns["claim_coverage"](rows) == 1 / 3 and fns["verified_true"](rows) == 1 / 3
    assert fns["verified_check"](rows) == 1 / 3 and fns["empty_rate"](rows) == 1 / 3
