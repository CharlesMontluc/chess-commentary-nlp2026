"""Text metrics, bootstrap confidence intervals and paired bootstrap tests.

Every metric is turned into a function `score(indices) -> float` that computes the
metric on a subset of test rows given by their indices. The bootstrap then only has
to draw indices with replacement:
  * bootstrap_ci: 95% interval of one system's score;
  * paired_bootstrap: difference between two systems on the SAME resampled rows,
    with a two-sided p-value.

Corpus-level metrics (BLEU, chrF, distinct-n) are recomputed on each resample from
per-row statistics, so the interval is for the corpus score itself, not for an
average of sentence scores.
"""

import re
from collections.abc import Callable, Sequence

import numpy as np
from rouge_score import rouge_scorer
from sacrebleu.metrics import BLEU, CHRF

ScoreFn = Callable[[np.ndarray], float]


# ---------------------------------------------------------------------------
# Metrics as functions of row indices
# ---------------------------------------------------------------------------


def _corpus_metric(metric: BLEU | CHRF, hyps: Sequence[str], refs: Sequence[str]) -> ScoreFn:
    """Wrap a sacrebleu corpus metric. Per-row sufficient statistics are computed once;
    a subset's score is computed from the sum of its rows' statistics.

    `_extract_corpus_statistics` / `_compute_score_from_stats` are sacrebleu's own
    internals for this (it uses them for its significance tests, sacrebleu 2.x).
    """
    stats = np.array(metric._extract_corpus_statistics(list(hyps), [list(refs)]), dtype=np.int64)
    return lambda idx: metric._compute_score_from_stats(stats[idx].sum(axis=0).tolist()).score


def bleu_fn(hyps: Sequence[str], refs: Sequence[str]) -> ScoreFn:
    """Corpus BLEU (sacrebleu defaults: 13a tokenizer, up to 4-grams), 0-100."""
    return _corpus_metric(BLEU(), hyps, refs)


def chrf_fn(hyps: Sequence[str], refs: Sequence[str]) -> ScoreFn:
    """Corpus chrF (character n-grams, more forgiving than BLEU for short texts), 0-100."""
    return _corpus_metric(CHRF(), hyps, refs)


def mean_fn(values: Sequence[float]) -> ScoreFn:
    """Mean of a per-row value (ROUGE-L, BERTScore, length, ...)."""
    values = np.asarray(values, dtype=float)
    return lambda idx: float(values[idx].mean())


def ratio_fn(numerators: Sequence[float], denominators: Sequence[float]) -> ScoreFn:
    """Ratio of sums, e.g. claim precision = correct claims / all claims (NaN if no claim)."""
    num, den = np.asarray(numerators, dtype=float), np.asarray(denominators, dtype=float)

    def score(idx: np.ndarray) -> float:
        """Ratio of the sums of numerators and denominators over the resampled rows (NaN if the denominator is 0)."""
        total = den[idx].sum()
        return float(num[idx].sum() / total) if total > 0 else float("nan")

    return score


def rouge_l(hyps: Sequence[str], refs: Sequence[str]) -> np.ndarray:
    """Sentence-level ROUGE-L F1 for every row (0-1)."""
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    return np.array([scorer.score(r, h)["rougeL"].fmeasure for h, r in zip(hyps, refs)])


def distinct_fn(hyps: Sequence[str], n: int, sample_size: int = 500, n_draws: int = 10,
                max_share: float = 0.6) -> ScoreFn:
    """Distinct-n: unique n-grams / all n-grams in a set of outputs (diversity, 0-1).
    A system that always says "Good move." scores close to 0.

    The ratio shrinks as the set grows, and a bootstrap resample repeats rows, which
    lowers it further: a plain bootstrap of distinct-n is biased (the interval did not
    even contain the point estimate). So it is measured on `sample_size` *different*
    rows drawn without replacement, averaged over `n_draws` draws.

    On a small subset of n rows, a resample only contains about 63% of them, so the
    sample is min(sample_size, max_share * n) rows, for the point estimate and for every
    resample alike (max_share = 0.6 stays below the 63%). The size therefore depends on
    the subset: compare distinct-n between systems within the same subset only.
    """
    ids: dict[tuple[str, ...], int] = {}
    per_row = []
    for h in hyps:
        tokens = h.lower().split()
        per_row.append(np.array([ids.setdefault(tuple(tokens[i : i + n]), len(ids))
                                 for i in range(len(tokens) - n + 1)], dtype=np.int64))

    def ratio(rows: np.ndarray) -> float:
        """Distinct n-grams over all n-grams of the given rows."""
        grams = np.concatenate([per_row[i] for i in rows])
        return float(len(np.unique(grams)) / len(grams)) if len(grams) else 0.0

    def score(idx: np.ndarray) -> float:
        """Mean distinct-n ratio of a few random draws of rows from the resample (deterministic per resample)."""
        rows = np.unique(idx)
        rng = np.random.default_rng(int(idx.sum()) % 2**32)  # deterministic for a given resample
        size = min(sample_size, int(max_share * len(idx)), len(rows))  # len(idx) = subset size
        return float(np.mean([ratio(rng.choice(rows, size, replace=False)) for _ in range(n_draws)]))

    return score


WORD = re.compile(r"\w+")


def word_ngrams(text: str, n: int) -> list[tuple[str, ...]]:
    """Lowercased word n-grams (words = runs of letters/digits, punctuation dropped)."""
    words = WORD.findall(text.lower())
    return [tuple(words[i:i + n]) for i in range(len(words) - n + 1)]


def copy_flags(hyps: Sequence[str], sources: Sequence[str], n: int = 4, threshold: float = 0.5) -> np.ndarray:
    """1 for a comment copied from its input: at least `threshold` of its word n-grams also
    occur in the input text of the same row. Comments with fewer than n words: 0.

    4-grams: shorter n-grams also match ordinary prose ("the white queen"), 4 words in a
    row in the same order almost only match copied text. The mean over rows is the copy rate.
    """
    flags = []
    for hyp, source in zip(hyps, sources):
        grams, seen = word_ngrams(hyp, n), set(word_ngrams(source, n))
        flags.append(bool(grams) and sum(g in seen for g in grams) / len(grams) >= threshold)
    return np.array(flags, dtype=float)


def empty_pairs(hyps: Sequence[str], refs: Sequence[str]) -> np.ndarray:
    """Rows where the hypothesis or the reference is empty (only whitespace)."""
    return np.array([not h.strip() or not r.strip() for h, r in zip(hyps, refs)], dtype=bool)


def bertscore_f1(hyps: Sequence[str], refs: Sequence[str], model_type: str, batch_size: int = 64) -> np.ndarray:
    """Sentence-level BERTScore F1 (rescaled with the baseline, so ~0 = unrelated text).

    An empty text (e.g. a sampled comment that ends at once) scores 0, i.e. like unrelated text
    (decision; bert_score's own rule, raw 0, would give (0 - b) / (1 - b) = -4.9 after rescaling,
    and its code path for empty texts fails with transformers 5). The number of empty comments
    is reported (empty_rate). The other rows are scored as before."""
    import torch
    from bert_score import BERTScorer

    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    scorer = BERTScorer(model_type=model_type, lang="en", rescale_with_baseline=True, batch_size=batch_size,
                        device=device)
    hyps, refs = list(hyps), list(refs)
    empty = empty_pairs(hyps, refs)
    f1 = np.zeros(len(hyps))
    keep = np.flatnonzero(~empty)
    if len(keep):
        f1[keep] = scorer.score([hyps[i] for i in keep], [refs[i] for i in keep])[2].numpy()
    return f1


# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------


def _resamples(n_rows: int, n_boot: int, seed: int) -> np.ndarray:
    """`n_boot` index arrays drawn with replacement (same seed -> same resamples)."""
    return np.random.default_rng(seed).integers(0, n_rows, size=(n_boot, n_rows))


def bootstrap_ci(score: ScoreFn, n_rows: int, n_boot: int = 1000, seed: int = 42,
                 alpha: float = 0.05) -> tuple[float, float, float]:
    """Point estimate and percentile (1 - alpha) bootstrap interval of a score."""
    point = score(np.arange(n_rows))
    samples = np.array([score(idx) for idx in _resamples(n_rows, n_boot, seed)])
    low, high = np.nanpercentile(samples, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return point, float(low), float(high)


def paired_bootstrap(score_a: ScoreFn, score_b: ScoreFn, n_rows: int, n_boot: int = 1000,
                     seed: int = 42) -> dict[str, float]:
    """Paired bootstrap test of system A vs system B on the same test rows.

    Both systems are scored on the same resampled rows, so row difficulty cancels out.
    Returns the observed difference (A - B), its 95% interval, and a two-sided p-value:
    twice the share of resamples where the difference has the opposite sign (or is 0),
    capped at 1.
    """
    all_rows = np.arange(n_rows)
    delta = score_a(all_rows) - score_b(all_rows)
    deltas = np.array([score_a(idx) - score_b(idx) for idx in _resamples(n_rows, n_boot, seed)])
    deltas = deltas[~np.isnan(deltas)]
    opposite = (deltas <= 0).mean() if delta > 0 else (deltas >= 0).mean()
    low, high = np.percentile(deltas, [2.5, 97.5])
    return {"delta": float(delta), "low": float(low), "high": float(high), "p_value": float(min(1.0, 2 * opposite))}
