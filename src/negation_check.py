"""How often the factuality checker scores a negated move-quality claim.

The checker (src/factuality.py) finds move-quality words ("mistake", "good move", ...) without
looking at what precedes them, so "not a good move" is scored as a claim that the move is good.
This script measures how often that happens in the cached Flan-T5 greedy test predictions and in
the human comments, how the checker scored those claims, how much the false-claim rate would move
if they were left out, and whether any of the 105 hand-labelled validation claims is negated.

    python -m src.negation_check        # -> results/negation_check.md (counts only, no comment text)
"""

import re
from pathlib import Path

import pandas as pd

from src.data import load_test_set
from src.evaluate import HUMAN
from src.factuality import MAIN_KINDS, QUALITY_WORDS, Claim, extract_claims
from src.utils import REPO_ROOT, load_config

PREDICTIONS = Path("results/kaggle_v5/predictions/flan-t5-base_lr3e-05.generations.parquet")
LABEL_SAMPLE = Path("data/annotations/factuality_sample.csv")
OUT = Path("results/negation_check.md")
KEY = ["game_id", "move_number", "mover"]

# A negation word at most two words before the quality word: "not a mistake", "wasn't the best
# move", "no blunder", "never a good move". Longer gaps ("not sure if it was a mistake") are hedges,
# not negations of the judgement, and are left out.
NEGATION_BEFORE = re.compile(r"(?:\b(?:not|no|never|hardly)|n't)\W+(?:\w+\W+){0,2}$", re.IGNORECASE)


def negated_spans(text: str) -> list[tuple[int, int]]:
    """Character spans of the move-quality words of `text` that are negated."""
    spans = []
    for _, pattern in QUALITY_WORDS:
        for match in pattern.finditer(text):
            if NEGATION_BEFORE.search(text[:match.start()]):
                spans.append(match.span())
    return spans


def is_negated(claim: Claim, text: str) -> bool:
    """Is this move-quality claim's word negated? The checker scores the first occurrence of each
    quality label (pattern.search), so that is the occurrence looked at here. Glyphs ("?", "!")
    cannot be negated."""
    if claim.kind != "move_quality":
        return False
    pattern = dict(QUALITY_WORDS).get(claim.label)
    match = pattern.search(text) if pattern else None
    if match is None or match.group(0) != claim.text:
        return False  # the claim came from a glyph
    return NEGATION_BEFORE.search(text[:match.start()]) is not None


def system_counts(texts: list[str], test: pd.DataFrame, thresholds: dict) -> dict:
    """Negated move-quality claims of one system and the false-claim rate with and without them."""
    n_comments = n_with_phrase = n_negated_comments = n_negated = n_negated_true = 0
    false_all = false_without = 0
    for text, (_, row) in zip(texts, test.iterrows()):
        claims = extract_claims(text, row["previous_fen"], row["move_uci"], row, thresholds)
        main = [c for c in claims if c.kind in MAIN_KINDS]
        negated = [c for c in main if is_negated(c, text)]
        kept = [c for c in main if c not in negated]
        n_comments += 1
        n_with_phrase += bool(negated_spans(text))
        n_negated_comments += bool(negated)
        n_negated += len(negated)
        n_negated_true += sum(c.correct for c in negated)
        false_all += any(not c.correct for c in main)
        false_without += any(not c.correct for c in kept)
    return {"comments": n_comments, "comments with a negated quality phrase": n_with_phrase,
            "comments with a negated quality claim": n_negated_comments,
            "negated claims": n_negated, "scored true": n_negated_true, "scored false": n_negated - n_negated_true,
            "false-claim rate %": 100 * false_all / n_comments,
            "false-claim rate without negated claims %": 100 * false_without / n_comments}


def label_sample_counts(sample: pd.DataFrame) -> dict:
    """Negated claims among the hand-labelled move-quality claims (by claim words in the comment)."""
    quality = sample[sample["kind"] == "move_quality"]
    negated = [bool(NEGATION_BEFORE.search(str(r["comment"])[:max(str(r["comment"]).find(str(r["claim_text"])), 0)]))
               and str(r["comment"]).find(str(r["claim_text"])) > 0 for _, r in quality.iterrows()]
    return {"labelled claims": len(sample), "move-quality claims": len(quality), "negated": sum(negated)}


def report(systems: dict[str, dict], labels: dict | None) -> str:
    """The Markdown report (counts only)."""
    lines = ["# Negated move-quality claims", "",
             "The checker ignores negation: \"not a good move\" is scored as a claim that the move is good. "
             "Negated = a negation word (not, no, never, hardly, n't) at most two words before the quality word. "
             "Drop-mode clean test split; Flan-T5 = cached greedy predictions (results/kaggle_v5). "
             "The reported results are unchanged; the last column shows what leaving these claims out would give.", "",
             "A comment can contain a negated quality phrase that the checker does not score: it scores only the "
             "first occurrence of each quality label (\"a good move, but not a good move\" is scored on the first).", "",
             "| system | comments | with a negated quality phrase | with a scored negated claim | negated claims "
             "| scored true | scored false | false-claim rate % | without negated claims % |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, c in systems.items():
        lines.append(f"| {name} | {c['comments']:,} | {c['comments with a negated quality phrase']:,} | "
                     f"{c['comments with a negated quality claim']:,} | "
                     f"{c['negated claims']:,} | {c['scored true']:,} | {c['scored false']:,} | "
                     f"{c['false-claim rate %']:.2f} | {c['false-claim rate without negated claims %']:.2f} |")
    lines.append("")
    if labels:
        lines.append(f"Validation labels: {labels['negated']} of the {labels['move-quality claims']} hand-labelled "
                     f"move-quality claims ({labels['labelled claims']} claims in all) are negated.")
    else:
        lines.append(f"Validation labels: {LABEL_SAMPLE} not found (git-ignored); not checked.")
    return "\n".join(lines) + "\n"


def main() -> None:
    """Count negated claims for Flan-T5 and the human comments; write results/negation_check.md."""
    config = load_config()
    thresholds = config["engine"]["thresholds"]
    test = load_test_set(config)
    predictions = pd.read_parquet(REPO_ROOT / PREDICTIONS)
    if not predictions[KEY].astype(str).equals(test[KEY].astype(str)):
        raise SystemExit("cached predictions are not aligned with the test set")
    systems = {"Flan-T5-base (greedy)": system_counts(predictions["prediction"].tolist(), test, thresholds),
               HUMAN: system_counts(test["comment"].tolist(), test, thresholds)}
    sample_path = REPO_ROOT / LABEL_SAMPLE
    labels = label_sample_counts(pd.read_csv(sample_path)) if sample_path.exists() else None
    text = report(systems, labels)
    (REPO_ROOT / OUT).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
