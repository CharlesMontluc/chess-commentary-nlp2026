"""Evaluate systems on the single test set (drop-mode clean test, 12,561 rows).

For every system: text metrics against the human comment (BLEU, chrF, ROUGE-L,
BERTScore), output length and diversity, and factuality (claims checked with Stockfish).
Every metric gets a bootstrap 95% CI, on all rows and on the breakdowns
(seen/unseen, move <= 10 / > 10). Every claimed comparison gets a paired bootstrap test.
The human references are also run through the factuality checker, as a reference point.

Run with:  python -m src.evaluate            (evaluates the two baselines)
           python -m src.evaluate --checkpoints runs/flan-t5-base_lr0.0001/best [more ...]
                                         (baselines + trained models, in one report)
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.baselines.retrieval import RetrievalBaseline
from src.baselines.template import generate as template_generate
from src.data import load_examples, load_features, load_test_set
from src.inputs import build_source
from src.factuality import ALL_KINDS, MAIN_KINDS, SEPARATE_KINDS, VERIFIED_KINDS, claim_counts, extract_claims
from src.metrics import (
    ScoreFn,
    bertscore_f1,
    copy_flags,
    bleu_fn,
    bootstrap_ci,
    chrf_fn,
    distinct_fn,
    mean_fn,
    paired_bootstrap,
    ratio_fn,
    rouge_l,
)
from src.utils import DEFAULT_CONFIG, REPO_ROOT, load_config

HUMAN = "human"  # the reference comments, evaluated for factuality only
TEXT_METRICS = ["bleu", "chrf", "rouge_l", "bertscore"]
FACT_METRICS = ["claim_precision", "false_claim_rate", "claim_coverage", "verified_true", "copy_rate"]
OTHER_METRICS = ["length", "empty_rate", "distinct_1", "distinct_2"]


# ---------------------------------------------------------------------------
# Predictions
# ---------------------------------------------------------------------------


def predict_baselines(test: pd.DataFrame, config: dict) -> tuple[dict[str, list[str]], pd.Series]:
    """Template and retrieval outputs for the test rows (and how retrieval found each)."""
    template = [template_generate(row) for row in test.to_dict("records")]
    train = load_examples("train", clean=True, config=config, features=load_features(config))
    retrieval, source = RetrievalBaseline().fit(train).predict(test)
    return {"template": template, "retrieval": retrieval}, pd.Series(source, index=test.index)


# ---------------------------------------------------------------------------
# Per-row statistics and score functions
# ---------------------------------------------------------------------------


def claims_table(texts: list[str], test: pd.DataFrame, thresholds: dict) -> tuple[pd.DataFrame, list]:
    """Per-row claim counts (n_<kind>, ok_<kind>) and the claims themselves."""
    all_claims = [extract_claims(t, r["previous_fen"], r["move_uci"], r, thresholds)
                  for t, r in zip(texts, test.to_dict("records"))]
    return pd.DataFrame([claim_counts(c) for c in all_claims]), all_claims


def score_functions(texts: list[str], refs: list[str], claims: pd.DataFrame,
                    bertscore: np.ndarray | None, sources: list[str] | None = None) -> dict[str, ScoreFn]:
    """Every metric of one system as a function of row indices. `sources`: the input text
    of each row, for the copy rate (left out when not given).

    Main metric (claim precision, false-claim rate, coverage) on MAIN_KINDS; verified_true =
    share of comments with at least one check / mate / material claim verified true."""
    false = (claims["n_main"] - claims["ok_main"]) > 0
    fns: dict[str, ScoreFn] = {
        "claim_precision": ratio_fn(claims["ok_main"], claims["n_main"]),
        "false_claim_rate": mean_fn(false),
        "claim_coverage": mean_fn(claims["n_main"] > 0),
        "verified_true": mean_fn(claims["ok_verified"] > 0),
        "length": mean_fn([len(t.split()) for t in texts]),
        "empty_rate": mean_fn([not t.strip() for t in texts]),
        "distinct_1": distinct_fn(texts, 1),
        "distinct_2": distinct_fn(texts, 2),
    }
    if sources is not None:
        fns["copy_rate"] = mean_fn(copy_flags(texts, sources))
    for kind in ALL_KINDS:
        fns[f"precision_{kind}"] = ratio_fn(claims[f"ok_{kind}"], claims[f"n_{kind}"])
        fns[f"coverage_{kind}"] = mean_fn(claims[f"n_{kind}"] > 0)
        fns[f"verified_{kind}"] = mean_fn(claims[f"ok_{kind}"] > 0)
    if refs is not None:  # text metrics need a reference (not for the human comments themselves)
        fns["bleu"] = bleu_fn(texts, refs)
        fns["chrf"] = chrf_fn(texts, refs)
        fns["rouge_l"] = mean_fn(rouge_l(texts, refs))
        if bertscore is not None:  # optional: the slow metric (left out on the val sample)
            fns["bertscore"] = mean_fn(bertscore)
    return fns


def subsets(test: pd.DataFrame) -> dict[str, np.ndarray]:
    """Row indices of each breakdown."""
    seen, early = test["seen"].to_numpy(), test["early"].to_numpy()
    return {"all": np.arange(len(test)), "seen": np.flatnonzero(seen), "unseen": np.flatnonzero(~seen),
            "move<=10": np.flatnonzero(early), "move>10": np.flatnonzero(~early)}


def _on_subset(fn: ScoreFn, rows: np.ndarray) -> ScoreFn:
    """Restrict a score function to a subset: bootstrap indices refer to the subset."""
    return lambda idx: fn(rows[idx])


# ---------------------------------------------------------------------------
# Hand-labelling sample for the factuality checker
# ---------------------------------------------------------------------------


def labelling_sample(claims_by_system: dict[str, list], texts_by_system: dict[str, list[str]],
                     test: pd.DataFrame, per_kind: int, seed: int) -> pd.DataFrame:
    """A sample of claims to label by hand: per claim kind, about half with checker verdict
    "correct" and half "incorrect", so the accuracy of both verdicts can be measured.

    Only human-written text is sampled (the references and the retrieved comments): the
    template is correct by construction, and the learned models imitate human comments.
    """
    pool = []
    for system, claims in claims_by_system.items():
        if system not in (HUMAN, "retrieval"):
            continue
        for i, row_claims in enumerate(claims):
            for c in row_claims:
                pool.append({"system": system, "row": i, "kind": c.kind, "label": c.label,
                             "claim_text": c.text, "checker_says_correct": c.correct})
    pool = pd.DataFrame(pool)
    rng = np.random.default_rng(seed)
    picked = []
    for kind in ALL_KINDS:
        for verdict, n in ((True, per_kind - per_kind // 2), (False, per_kind // 2)):
            candidates = pool[(pool.kind == kind) & (pool.checker_says_correct == verdict)]
            if len(candidates):
                picked.append(candidates.iloc[rng.choice(len(candidates), min(n, len(candidates)), replace=False)])
    sample = pd.concat(picked, ignore_index=True)
    return add_claim_context(sample, test, texts_by_system)


def add_claim_context(sample: pd.DataFrame, test: pd.DataFrame, texts_by_system: dict[str, list[str]]) -> pd.DataFrame:
    """Add what a labeller needs to the sampled claims (one per row, with columns system, row,
    kind, label, claim_text, checker_says_correct): the move, the comment, the engine's view
    and a Lichess link, plus empty your_label / notes columns."""
    sample = sample.copy()
    rows = test.iloc[sample["row"]].reset_index(drop=True)
    for column in ("game_id", "move_number", "mover", "move_san"):  # keys to find the row again
        sample[column] = rows[column].to_numpy()
    sample["comment"] = [texts_by_system[s][r] for s, r in zip(sample["system"], sample["row"])]
    sample["engine"] = [f"class={r.move_class} cp_loss={r.cp_loss} eval {r.eval_before}->{r.eval_after} "
                        f"best={r.best_move_san} mate_after={r.mate_after} lost={list(r.pieces_lost_line)} "
                        f"won={list(r.pieces_won_line)}" for r in rows.itertuples()]
    sample["lichess"] = ["https://lichess.org/analysis/" + f.replace(" ", "_") for f in rows["previous_fen"]]
    sample["your_label"] = ""  # fill in: correct / incorrect / not_a_claim
    sample["notes"] = ""
    return sample


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def test_subset(test: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """A fixed random subset of n test rows (in test order), the same for every run with this seed."""
    rows = np.sort(np.random.default_rng(seed).choice(len(test), min(n, len(test)), replace=False))
    return test.iloc[rows].reset_index(drop=True)


def predictions_dir(config: dict) -> Path:
    """Where predictions and per-row BERTScore are cached (git-ignored)."""
    return REPO_ROOT / config["evaluation"]["results_dir"] / config["evaluation"].get("predictions_subdir", "predictions")


def cached_bertscore(system: str, texts: list[str], refs: list[str], config: dict) -> np.ndarray:
    """BERTScore is the slow metric: reuse the per-row values saved next to the predictions
    when the predictions and references are unchanged."""
    path = predictions_dir(config) / f"{system}.parquet"
    if path.exists():
        saved = pd.read_parquet(path)
        if ("bertscore" in saved and saved["prediction"].tolist() == list(texts)
                and saved["comment"].tolist() == list(refs)):
            return saved["bertscore"].to_numpy()
    scores = bertscore_f1(texts, refs, config["evaluation"]["bertscore_model"])
    pd.DataFrame({"comment": refs, "prediction": texts, "bertscore": scores}).to_parquet(path)
    return scores


def evaluate(predictions: dict[str, list[str]], test: pd.DataFrame, config: dict,
             comparisons: list[tuple[str, str]]) -> tuple[dict, dict[str, list]]:
    """Scores with CIs per system and subset, and paired tests for the given comparisons."""
    ev, seed = config["evaluation"], config["seed"]
    thresholds = config["engine"]["thresholds"]
    refs = test["comment"].tolist()
    sources = [build_source(r) for r in test.to_dict("records")]  # full input (both blocks) for every system
    fns, claims_by_system = {}, {}
    for system, texts in {HUMAN: refs, **predictions}.items():
        print(f"scoring {system} ...")
        claims, claim_lists = claims_table(texts, test, thresholds)
        claims_by_system[system] = claim_lists
        bert = None if system == HUMAN else cached_bertscore(system, texts, refs, config)
        fns[system] = score_functions(texts, None if system == HUMAN else refs, claims, bert, sources)

    results: dict = {"scores": {}, "paired": {}, "subset_sizes": {}}
    for subset, rows in subsets(test).items():
        results["subset_sizes"][subset] = int(len(rows))
        for system, metrics in fns.items():
            for metric, fn in metrics.items():
                ci = bootstrap_ci(_on_subset(fn, rows), len(rows), ev["n_bootstrap"], seed)
                results["scores"].setdefault(system, {}).setdefault(subset, {})[metric] = ci
        for a, b in comparisons:
            for metric in TEXT_METRICS + FACT_METRICS + OTHER_METRICS:
                test_result = paired_bootstrap(_on_subset(fns[a][metric], rows), _on_subset(fns[b][metric], rows),
                                               len(rows), ev["n_bootstrap"], seed)
                results["paired"].setdefault(f"{a} vs {b}", {}).setdefault(subset, {})[metric] = test_result
    return results, claims_by_system


def _fmt(ci: list | tuple, scale: float = 1.0) -> str:
    """"point [low, high]" of a (point, low, high) triple, scaled; "n/a" if undefined."""
    point, low, high = (v * scale for v in ci)
    return "n/a" if np.isnan(point) else f"{point:.1f} [{low:.1f}, {high:.1f}]"


def markdown_report(results: dict, systems: list[str], extra: str = "") -> str:
    """Human-readable tables (percentages for 0-1 metrics)."""
    pct = {"rouge_l", "bertscore", "claim_precision", "false_claim_rate", "claim_coverage", "verified_true",
           "copy_rate", "empty_rate", "distinct_1", "distinct_2"}
    scale = lambda m: 100.0 if m in pct or m.startswith(("precision_", "coverage_", "verified_")) else 1.0
    s = results["scores"]
    lines = ["# Results", "", f"Test set: drop-mode clean test, {results['subset_sizes']['all']:,} rows. "
             "Values: point estimate [95% bootstrap CI]. 0-1 metrics shown as %.", ""]

    def table(title: str, metrics: list[str], subset: str, rows: list[str]) -> None:
        """Append one Markdown table of the given metrics and subset, one row per system."""
        lines.extend([f"## {title}", "", "| system | " + " | ".join(metrics) + " |",
                      "|---|" + "---:|" * len(metrics)])
        for system in rows:
            cells = [_fmt(s[system][subset][m], scale(m)) if m in s[system][subset] else "-" for m in metrics]
            lines.append(f"| {system} | " + " | ".join(cells) + " |")
        lines.append("")

    table("Main results (all test rows)", TEXT_METRICS + FACT_METRICS + OTHER_METRICS, "all", [HUMAN] + systems)
    for metric in ["chrf", "bertscore", "claim_precision", "false_claim_rate"]:
        lines.extend([f"## Breakdown: {metric}", "", "| system | " + " | ".join(
            f"{k} (n={v:,})" for k, v in results["subset_sizes"].items()) + " |",
            "|---|" + "---:|" * len(results["subset_sizes"])])
        for system in ([HUMAN] if metric not in TEXT_METRICS else []) + systems:
            lines.append(f"| {system} | " + " | ".join(
                _fmt(s[system][k][metric], scale(metric)) for k in results["subset_sizes"]) + " |")
        lines.append("")
    table("Main factuality kinds: precision (% of claims correct) and coverage (% of comments with such a claim)",
          [f"{m}_{k}" for k in MAIN_KINDS for m in ("precision", "coverage")], "all", [HUMAN] + systems)
    table("Claims verified true (% of comments with at least one claim of the kind the checker verified as true)",
          [f"verified_{k}" for k in VERIFIED_KINDS] + ["verified_true"], "all", [HUMAN] + systems)
    table("Fork and pin (reported separately): precision and coverage",
          [f"{m}_{k}" for k in SEPARATE_KINDS for m in ("precision", "coverage")], "all", [HUMAN] + systems)
    lines.extend([
        "Main metric (claim precision, false-claim rate, claim coverage): " + ", ".join(MAIN_KINDS) + " claims. "
        "Check, mate and material claims count only when verified true: on 105 hand-labelled claims the "
        "checker's 'correct' verdicts were always right, but most of its 'incorrect' verdicts on these kinds "
        "were words that are not claims about the move (hypotheticals, variations, negations). Fork and pin are "
        "reported separately. Hand-label sample: 15 claims per kind (results/checker_accuracy.md).",
        "", "empty_rate: share of empty comments (their BERTScore is set to 0).", ""])
    for name, by_subset in results["paired"].items():
        lines.extend([f"## Paired bootstrap: {name} (difference A - B [95% CI], p-value)", "",
                      "| metric | " + " | ".join(by_subset) + " |", "|---|" + "---:|" * len(by_subset)])
        for metric in next(iter(by_subset.values())):
            cells = []
            for subset in by_subset:
                r = by_subset[subset][metric]
                k = scale(metric)
                cells.append("n/a" if np.isnan(r["delta"]) else
                             f"{r['delta'] * k:+.1f} [{r['low'] * k:+.1f}, {r['high'] * k:+.1f}], p={r['p_value']:.3f}")
            lines.append(f"| {metric} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines) + extra


def main() -> None:
    """Evaluate the baselines (and trained checkpoints, if given) on the test set.

    Baselines only: results/baselines.{json,md} and the labelling sample.
    With checkpoints: results/test_results.{json,md}, baselines and models in the same
    tables, with paired tests of every model against each baseline.
    --limit-test N keeps the first N test rows (quick checks only): its results and caches
    get a _firstN suffix so they never mix with the real ones.
    """
    parser = argparse.ArgumentParser(description="Evaluate the baselines and trained models on the test set.")
    parser.add_argument("--config", default=DEFAULT_CONFIG, type=Path)
    parser.add_argument("--checkpoints", nargs="*", default=[], type=Path, help="best/ folders of training runs")
    parser.add_argument("--name", help="report name (default: baselines, or test_results with checkpoints)")
    parser.add_argument("--limit-test", type=int, help="only the first N test rows (quick check)")
    parser.add_argument("--test-subset", type=int, nargs="?", const=-1,
                        help="a fixed random subset of N test rows (default N: evaluation.test_subset), for ablations")
    parser.add_argument("--decodings", nargs="+", help="decoding ablation: names in evaluation.decodings; "
                                                         "every checkpoint is run with each, as <run>[<name>]")
    parser.add_argument("--reference", help="paired tests of every model against this system "
                                            "(default: every model against each baseline)")
    args = parser.parse_args()
    from src.predict import predict_checkpoint, system_name  # here: src.predict imports src.train, which imports this module

    config = load_config(args.config)
    name = args.name or ("test_results" if args.checkpoints else "baselines")
    test = load_test_set(config)
    if args.limit_test:
        test = test.iloc[:args.limit_test].reset_index(drop=True)
        name += f"_first{args.limit_test}"
        config["evaluation"]["predictions_subdir"] = f"predictions_first{args.limit_test}"
    if args.test_subset:
        n = config["evaluation"]["test_subset"] if args.test_subset == -1 else args.test_subset
        test = test_subset(test, n, config["seed"])
        name += f"_subset{n}"
        config["evaluation"]["predictions_subdir"] = f"predictions_subset{n}"
    out = REPO_ROOT / config["evaluation"]["results_dir"]
    predictions_dir(config).mkdir(parents=True, exist_ok=True)
    print(f"test rows: {len(test):,} (seen {test.seen.sum():,}, move<=10 {test.early.sum():,})")

    predictions, source = predict_baselines(test, config)
    models = []
    decodings = {d: config["evaluation"]["decodings"][d] for d in args.decodings or []}
    for checkpoint in args.checkpoints:
        for decoding, generation in (decodings or {None: None}).items():
            system = system_name(checkpoint) + (f"[{decoding}]" if decoding else "")
            if system in predictions or system == HUMAN:
                raise SystemExit(f"two systems named {system!r}")
            predictions[system] = predict_checkpoint(checkpoint, test, config, predictions_dir(config),
                                                     generation, system)
            models.append(system)
    if args.reference:
        if args.reference not in predictions:
            raise SystemExit(f"--reference {args.reference!r} is not one of {list(predictions)}")
        comparisons = [(m, args.reference) for m in models if m != args.reference]
    else:
        comparisons = [("retrieval", "template")] + [(m, b) for m in models for b in ("template", "retrieval")]

    results, claims_by_system = evaluate(predictions, test, config, comparisons=comparisons)
    results["checkpoints"] = {system_name(c): str(c) for c in args.checkpoints}
    results["decodings"] = decodings
    results["test_rows"] = len(test)
    results["retrieval_source"] = source.value_counts().to_dict()
    results["retrieval_source_seen"] = source[test["seen"]].value_counts().to_dict()
    (out / f"{name}.json").write_text(json.dumps(results, indent=1, default=float))

    extra = ("\n## Retrieval: how the comment was found\n\n" + "\n".join(
        f"- {k}: {v:,} rows" for k, v in results["retrieval_source"].items()) + "\n")
    if models:
        extra += "\n## Checkpoints\n\n" + "\n".join(f"- {s}: `{c}`" for s, c in results["checkpoints"].items()) + "\n"
    if decodings:
        extra += "\n## Decodings\n\n" + "\n".join(f"- [{d}]: `{g}`" for d, g in decodings.items()) + "\n"
    extra += f"\nTest rows: {len(test):,}" + (" (fixed random subset, global seed)" if args.test_subset else "") + "\n"
    (out / f"{name}.md").write_text(markdown_report(results, list(predictions), extra))
    if models or args.limit_test or args.test_subset:  # the labelling sample is drawn from the full baseline run only
        print(f"wrote {out / name}.md")
        return

    texts = {HUMAN: test["comment"].tolist(), **predictions}
    sample = labelling_sample(claims_by_system, texts, test, config["evaluation"]["labels_per_kind"], config["seed"])
    sample_path = REPO_ROOT / config["annotations"]["sample"]
    if sample_path.exists():  # never overwrite a sheet that may already hold hand labels
        print(f"wrote {out / 'baselines.md'}; kept the existing labelling sheet {sample_path}")
    else:
        sample_path.parent.mkdir(parents=True, exist_ok=True)
        sample.to_csv(sample_path, index=False)
        print(f"wrote {out / 'baselines.md'} and {len(sample)} claims to label in {sample_path}")


if __name__ == "__main__":
    main()
