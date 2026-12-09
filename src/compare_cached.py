"""Paired comparison of two systems from their cached test predictions, with no generation.

Used for run B: the chosen decoding was evaluated on the full test split against the
baselines only, while greedy's full-test predictions came from version 5. Both are cached
(with their per-row BERTScore) in the downloaded Kaggle outputs, so the paired test is
recomputed here on CPU with the same scoring code (src.evaluate.evaluate) and bootstrap seed.

    python -m src.compare_cached "flan-t5-base_lr3e-05[beam4_nr3]" flan-t5-base_lr3e-05 \
        --predictions-dir results/kaggle_b/predictions --out results/kaggle_b/beam4_nr3_vs_greedy
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from src.data import load_test_set
from src.error_analysis import load_predictions, predictions_file
from src.evaluate import evaluate, markdown_report
from src.utils import DEFAULT_CONFIG, REPO_ROOT, load_config


def has_cached_bertscore(directory: Path, system: str, texts: list[str]) -> bool:
    """Is the per-row BERTScore of these exact predictions saved (so nothing heavy runs)?"""
    path = directory / f"{system}.parquet"
    if not path.exists():
        return False
    saved = pd.read_parquet(path)
    return "bertscore" in saved and saved["prediction"].tolist() == list(texts)


def compare(a: str, b: str, directory: Path, config: dict) -> tuple[dict, str]:
    """Scores and the paired test a vs b on the full test split, from the cache in `directory`."""
    test = load_test_set(config)
    predictions = {s: load_predictions(directory, s, test) for s in (a, b)}
    for system, texts in predictions.items():
        if not has_cached_bertscore(directory, system, texts):
            raise SystemExit(f"no cached BERTScore for {system!r} in {directory}: refusing to compute it here")
    directory = directory.resolve()
    config["evaluation"]["results_dir"] = str(directory.parent)  # src.evaluate reads the BERTScore cache from here
    config["evaluation"]["predictions_subdir"] = directory.name
    results, _ = evaluate(predictions, test, config, comparisons=[(a, b)])
    results["test_rows"] = len(test)
    results["sources"] = {s: str(predictions_file(directory, s).relative_to(REPO_ROOT)) for s in (a, b)}
    extra = (f"\nTest rows: {len(test):,}. Recomputed on CPU from the cached predictions "
             f"(python -m src.compare_cached); same scoring code and bootstrap seed as src.evaluate.\n")
    return results, markdown_report(results, [a, b], extra)


def main() -> None:
    """Command line: paired test of systems A and B from cached predictions; writes the .md and .json report."""
    parser = argparse.ArgumentParser(description="Paired test of two systems from cached test predictions.")
    parser.add_argument("a", help="system A (difference A - B)")
    parser.add_argument("b", help="system B (the reference)")
    parser.add_argument("--predictions-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="report path without extension (.md and .json)")
    parser.add_argument("--config", default=DEFAULT_CONFIG, type=Path)
    args = parser.parse_args()
    results, md = compare(args.a, args.b, args.predictions_dir, load_config(args.config))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix(".json").write_text(json.dumps(results, indent=1, default=float))
    args.out.with_suffix(".md").write_text(md)
    print(f"wrote {args.out}.md")


if __name__ == "__main__":
    main()
