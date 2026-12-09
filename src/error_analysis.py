"""Error analysis of the final Flan-T5: a sample of its test comments, labelled by hand with one
error category each (tools/error_app.py), and the summary of the labels.

Files (config `error_analysis`):
  * the sheet (`sample`, git-ignored): one row per sampled test row, with the comments (dataset
    text and model output) and the label columns;
  * the labels file (`labels`, committed): ids and labels only.

Sample: `n_random` test rows drawn at random (fixed seed, independent of the model, so the same
rows are drawn for any decoding), then `n_flagged` rows among the others where the checker finds
at least one false claim of the main metric (move quality, notation: the false-claim rate's
definition). The random half estimates how often each error occurs; the flagged half adds cases
of the errors the checker sees, the random half also shows those it cannot see. The rows are
shuffled (fixed seed), so the half is not visible in the order. Qwen's comment on the same row is
kept for comparison (not labelled).

    python -m src.error_analysis sample    # predictions -> sheet (refuses to overwrite one)
    python -m src.error_analysis export    # sheet -> labels file (no dataset text)
    python -m src.error_analysis rebuild   # labels file + predictions -> sheet
    python -m src.error_analysis summary   # labels -> results/error_analysis.md + figure

After run B, to label the chosen decoding instead of greedy (before labelling starts):
    python -m src.error_analysis sample --model "flan-t5-base_lr3e-05[<decoding>]" \\
        --predictions-dir results/kaggle_b/predictions --force
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import load_test_set
from src.engine_features import KEY
from src.factuality import claim_counts, extract_claims
from src.label_sheet import Sheet
from src.utils import DEFAULT_CONFIG, REPO_ROOT, load_config

# Primary category: what is most wrong with the comment (or nothing). Short definitions are shown
# in the labelling tool; the order is the order of the report.
CATEGORIES = {
    "correct_and_useful": "true, and says something worth saying about this move",
    "repetition_loop": "repeats words or phrases (a degenerate loop)",
    "generic_no_content": "true but empty: fits almost any move (\"a good move\", \"develops\")",
    "recites_engine": "restates the engine data (eval, best move) without explaining it",
    "invented_tactic": "describes a tactic, threat or plan that is not on the board",
    "wrong_move_judgement": "praises a bad move or criticises a good one",
    "wrong_piece_square_or_side": "wrong piece, square, move or colour (e.g. White for Black)",
    "misses_main_point": "true but misses what matters (a blunder, a mate, a hanging piece)",
    "other": "another problem (say which in the note)",
}
LABEL_COLUMNS = ["primary", "secondary", "note"]
ID_COLUMNS = ["half", *KEY, "system"]
SHEET_COLUMNS = ID_COLUMNS + ["comment", "compare_system", "compare_comment"] + LABEL_COLUMNS


def predictions_file(directory: Path, system: str) -> Path:
    """Path of a system's cached generations in a predictions folder."""
    return directory / f"{system}.generations.parquet"


def load_predictions(directory: Path, system: str, test: pd.DataFrame) -> list[str]:
    """A system's cached test predictions (src/predict.py), in test-row order."""
    path = predictions_file(directory, system)
    if not path.exists():
        raise SystemExit(f"no predictions for {system!r}: {path} not found")
    cached = pd.read_parquet(path)
    by_key = dict(zip(cached[KEY].astype(str).itertuples(index=False, name=None), cached["prediction"]))
    keys = test[KEY].astype(str).itertuples(index=False, name=None)
    try:
        return [by_key[k] for k in keys]
    except KeyError as missing:
        raise SystemExit(f"{path} has no prediction for test row {missing}") from None


def has_false_main_claim(comments: list[str], test: pd.DataFrame, thresholds: dict) -> np.ndarray:
    """Per row: does the checker find a false move-quality or notation claim (the false-claim rate)?"""
    flags = []
    for comment, row in zip(comments, test.to_dict("records")):
        counts = claim_counts(extract_claims(comment, row["previous_fen"], row["move_uci"], row, thresholds))
        flags.append(counts["n_main"] > counts["ok_main"])
    return np.array(flags, dtype=bool)


def draw_sample(flagged: np.ndarray, n_flagged: int, n_random: int, seed: int) -> pd.DataFrame:
    """Row indices and half of the sample, shuffled. The random half does not depend on `flagged`."""
    rng = np.random.default_rng(seed)
    random_rows = rng.choice(len(flagged), size=n_random, replace=False)
    candidates = np.setdiff1d(np.flatnonzero(flagged), random_rows)
    if len(candidates) < n_flagged:
        raise SystemExit(f"only {len(candidates)} flagged rows outside the random half (need {n_flagged})")
    flagged_rows = rng.choice(candidates, size=n_flagged, replace=False)
    sample = pd.DataFrame({"row": np.concatenate([flagged_rows, random_rows]),
                           "half": ["flagged"] * n_flagged + ["random"] * n_random})
    return sample.sample(frac=1, random_state=seed).reset_index(drop=True)


def build_sheet(sample: pd.DataFrame, test: pd.DataFrame, system: str, comments: list[str],
                compare_system: str, compare_comments: list[str]) -> pd.DataFrame:
    """The labelling sheet for the sampled rows (label columns empty)."""
    rows = sample["row"].to_numpy()
    sheet = test.iloc[rows][KEY].reset_index(drop=True)
    sheet.insert(0, "half", sample["half"].to_numpy())
    sheet["system"] = system
    sheet["comment"] = [comments[r] for r in rows]
    sheet["compare_system"] = compare_system
    sheet["compare_comment"] = [compare_comments[r] for r in rows]
    for column in LABEL_COLUMNS:
        sheet[column] = ""
    return sheet[SHEET_COLUMNS]


def export_labels(sheet: pd.DataFrame) -> pd.DataFrame:
    """The committed file: ids and labels, no comment text."""
    return sheet[ID_COLUMNS + ["compare_system"] + LABEL_COLUMNS]


def rebuild_sheet(labels: pd.DataFrame, test: pd.DataFrame, directory: Path) -> pd.DataFrame:
    """The sheet (with comments) from the labels file and the cached predictions."""
    row_of = {k: i for i, k in enumerate(test[KEY].astype(str).itertuples(index=False, name=None))}
    rows = [row_of[k] for k in labels[KEY].astype(str).itertuples(index=False, name=None)]
    system, compare = labels["system"].iloc[0], labels["compare_system"].iloc[0]
    sheet = build_sheet(pd.DataFrame({"row": rows, "half": labels["half"]}), test, system,
                        load_predictions(directory, system, test), compare, load_predictions(directory, compare, test))
    sheet[LABEL_COLUMNS] = labels[LABEL_COLUMNS].to_numpy()
    return sheet


# ---------------------------------------------------------------------------
# Labels in the sheet (the tool edits the sheet through these only)
# ---------------------------------------------------------------------------


def set_labels(sheet: Sheet, i: int, primary: str | None = None, secondary: str | None = None,
               note: str | None = None) -> None:
    """Change the labels of row i (None = keep; "" clears the secondary category)."""
    if primary is not None:
        if primary not in CATEGORIES:
            raise ValueError(f"unknown category {primary!r}")
        sheet.rows[i]["primary"] = primary
    if secondary is not None:
        if secondary and secondary not in CATEGORIES:
            raise ValueError(f"unknown category {secondary!r}")
        sheet.rows[i]["secondary"] = secondary
    if note is not None:
        sheet.rows[i]["note"] = note


def n_labelled(sheet: Sheet) -> int:
    """Number of sheet rows with a primary category."""
    return sum(bool(r["primary"].strip()) for r in sheet.rows)


def first_unlabelled(sheet: Sheet) -> int | None:
    """Index of the first row without a primary category, or None if all are labelled."""
    return next((i for i, r in enumerate(sheet.rows) if not r["primary"].strip()), None)


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------


def _counts(labels: pd.Series) -> pd.Series:
    """Count of each category, in the fixed category order (0 for absent ones)."""
    return labels.value_counts().reindex(list(CATEGORIES), fill_value=0)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score 95% interval of a proportion k / n (as fractions; (0, 1) when n is 0)."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def _with_ci(k: int, n: int) -> str:
    """"k (p% [low, high])": a count with its share and Wilson 95% interval."""
    low, high = wilson(k, n)
    return f"{k} ({100 * k / n:.0f}% [{100 * low:.0f}, {100 * high:.0f}])"


def either_random(labelled: pd.DataFrame) -> pd.DataFrame:
    """Random half only: per category, the comments where it is the primary or the secondary
    label, with % and Wilson 95% interval."""
    random = labelled[labelled["half"] == "random"]
    n = len(random)
    rows = []
    for category in CATEGORIES:
        k = int(((random["primary"] == category) | (random["secondary"] == category)).sum())
        low, high = wilson(k, n)
        rows.append({"n": k, "%": round(100 * k / max(n, 1), 1), "95% CI (Wilson)": f"[{100 * low:.1f}, {100 * high:.1f}]"})
    return pd.DataFrame(rows, index=list(CATEGORIES))


def summary_tables(labelled: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Counts and % of the primary category, overall and by group (columns of `labelled`:
    primary, secondary, half, move_class, phase)."""
    tables = {}
    overall = _counts(labelled["primary"])
    tables["overall"] = pd.DataFrame({"n": overall, "%": (100 * overall / max(len(labelled), 1)).round(1)})
    for group in ("half", "move_class", "phase"):
        columns = {}
        for value, part in labelled.groupby(group, sort=True):
            counts = _counts(part["primary"])
            if group == "half" and value == "random":  # the unbiased estimates: with Wilson 95% intervals
                columns[f"{value} (n={len(part)}), % [95% CI]"] = [_with_ci(int(c), len(part)) for c in counts]
            else:
                columns[f"{value} (n={len(part)})"] = [f"{c} ({100 * c / len(part):.0f}%)" for c in counts]
        tables[group] = pd.DataFrame(columns, index=list(CATEGORIES))
    secondary = labelled["secondary"][labelled["secondary"].str.strip() != ""]
    tables["secondary"] = pd.DataFrame({"n": _counts(secondary)})
    return tables


def examples(labelled: pd.DataFrame, per_category: int = 2) -> dict[str, list[str]]:
    """A few row ids per primary category (game_id / move_number / mover), in sheet order."""
    out = {}
    for category in CATEGORIES:
        part = labelled[labelled["primary"] == category].head(per_category)
        out[category] = [f"{g} / {m} / {s}" for g, m, s in part[KEY].itertuples(index=False, name=None)]
    return out


NOTE_TERMS = {"self-contradiction or incoherent": ("self-contradiction", "incoherent"),
              "engine best (the comment names the engine's best move)": ("engine best",)}
BAD_MOVES = ("inaccuracy", "mistake", "blunder")


def note_counts(labelled: pd.DataFrame) -> pd.DataFrame:
    """How many notes contain each term (case-insensitive); a note counts once per row."""
    notes = labelled["note"].str.lower()
    rows = {}
    for name, terms in NOTE_TERMS.items():
        rows[name] = int(notes.apply(lambda n: any(t in n for t in terms)).sum())
        if len(terms) > 1:
            for term in terms:
                rows[f"- {term}"] = int(notes.str.contains(term, regex=False).sum())
    with_note = int((labelled["note"].str.strip() != "").sum())
    return pd.DataFrame({"notes": list(rows.values()),
                         "% of notes": [round(100 * v / max(with_note, 1), 1) for v in rows.values()]},
                        index=list(rows))


def exclaimed_bad_moves(labelled: pd.DataFrame) -> pd.DataFrame | None:
    """wrong_move_judgement (primary or secondary) on an inaccuracy, mistake or blunder whose
    comment starts with "!": counts only (None without the comments)."""
    if "comment" not in labelled:
        return None
    bad = labelled["move_class"].isin(BAD_MOVES) & labelled["comment"].str.lstrip().str.startswith("!")
    primary = bad & (labelled["primary"] == "wrong_move_judgement")
    secondary = bad & (labelled["secondary"] == "wrong_move_judgement")
    columns = {}
    for half in ("flagged", "random"):
        for name, rows in (("primary", primary), ("secondary", secondary), ("either", primary | secondary)):
            in_half = rows & (labelled["half"] == half)
            columns[f"{half}: {name}"] = [int(in_half[labelled["move_class"] == c].sum()) for c in BAD_MOVES]
    table = pd.DataFrame(columns, index=list(BAD_MOVES))
    table.loc["total"] = table.sum()
    return table


def primary_by_move_class(labelled: pd.DataFrame) -> pd.DataFrame:
    """Counts of primary category x engine move class, with totals."""
    order = [c for c in ("best", "good", *BAD_MOVES) if c in set(labelled["move_class"])]
    order += sorted(set(labelled["move_class"]) - set(order))
    table = pd.crosstab(pd.Categorical(labelled["primary"], categories=list(CATEGORIES)),
                        labelled["move_class"], dropna=False).reindex(columns=order, fill_value=0)
    table.index, table.columns = list(CATEGORIES), [f"{c} (n={(labelled['move_class'] == c).sum()})" for c in order]
    table["total"] = table.sum(axis=1)
    return table


def markdown(table: pd.DataFrame, first: str = "category") -> str:
    """A DataFrame as a Markdown table, the index as the first column."""
    head = "| " + first + " | " + " | ".join(map(str, table.columns)) + " |"
    lines = [head, "|---|" + "---:|" * len(table.columns)]
    return "\n".join(lines + [f"| {i} | " + " | ".join(map(str, r)) + " |" for i, r in zip(table.index, table.astype(object).to_numpy())])


def bar_chart(overall: pd.DataFrame, n: int, path: Path) -> None:
    """Horizontal bars of the primary categories (share of the labelled rows), largest on top."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = overall.sort_values("n")
    ink, muted, grid = "#1f1f1f", "#5f5f5f", "#e7e7e7"
    fig, ax = plt.subplots(figsize=(7.5, 0.42 * len(data) + 1.3), dpi=150)
    bars = ax.barh(data.index, data["%"], height=0.55, color="#257de0")
    for bar, (count, pct) in zip(bars, data[["n", "%"]].to_numpy()):
        ax.text(bar.get_width() + 0.8, bar.get_y() + bar.get_height() / 2, f"{pct:.0f}% ({count:.0f})",
                va="center", fontsize=9, color=muted)
    ax.set_xlabel("% of labelled comments (primary category)", color=muted, fontsize=9)
    ax.set_xlim(0, max(10.0, data["%"].max() * 1.25))
    ax.xaxis.grid(True, color=grid, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(grid)
    ax.tick_params(colors=muted, labelsize=9, length=0)
    ax.tick_params(axis="y", colors=ink)
    ax.set_title(f"Error categories of the final Flan-T5 (n = {n} hand-labelled test comments)",
                 loc="left", fontsize=10, color=ink)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def summary(sheet: pd.DataFrame, test: pd.DataFrame, out_md: Path, out_png: Path) -> str:
    """The report (markdown) and the figure, from the labelled rows of the sheet."""
    labelled = sheet[sheet["primary"].str.strip() != ""].copy()
    info = test.set_index(test[KEY].astype(str).apply(tuple, axis=1))
    keys = list(labelled[KEY].astype(str).itertuples(index=False, name=None))
    labelled["move_class"] = info.loc[keys, "move_class"].to_numpy()
    labelled["phase"] = np.where(info.loc[keys, "early"].to_numpy(), "opening (move <= 10)", "later (move > 10)")
    tables = summary_tables(labelled)
    system = sheet["system"].iloc[0] if len(sheet) else "-"
    n_random = int((labelled["half"] == "random").sum())
    lines = [
        "# Error analysis of the final Flan-T5", "",
        f"**Read the headline percentages from the random half ({n_random} comments drawn uniformly from "
        "the test split), with their Wilson 95% intervals.** The flagged half was drawn among comments "
        "with a false claim, so tables over all labelled comments overstate those errors.", "",
        f"System: `{system}`. Labelled: {len(labelled)} of {len(sheet)} sampled test comments "
        f"(half flagged by the checker: at least one false move-quality or notation claim; half random). "
        "One primary category per comment (hand label, `tools/error_app.py`); ids and labels in "
        "`data/annotations/error_labels.csv`. Percentages of the labelled comments.", "",
        "The random half estimates how often each category occurs among all test comments; the "
        "flagged half over-represents the errors the checker can see.", "",
        "## Primary category, all labelled comments", "", markdown(tables["overall"]), "",
        f"![Error categories]({out_png.relative_to(out_md.parent).as_posix()})", "",
        "## By sample half", "", "Random half: count (% [Wilson 95% CI]).", "", markdown(tables["half"]), "",
        "## Primary or secondary, random half only", "",
        f"Comments of the random half (n={n_random}) where the category is the primary or the secondary "
        "label (a comment can count for two categories).", "", markdown(either_random(labelled)), "",
        "## By move class (engine)", "", markdown(tables["move_class"]), "",
        "## Opening vs later", "", markdown(tables["phase"]), "",
        "## Primary category x move class (counts)", "", markdown(primary_by_move_class(labelled)), "",
        "## Secondary category (optional label)", "", markdown(tables["secondary"]), "",
        "## From the notes", "",
        f"Free-text notes of the labeller ({(labelled['note'].str.strip() != '').sum()} of {len(labelled)} "
        "labelled comments have one), searched case-insensitively. Counts only: no comment text.", "",
        markdown(note_counts(labelled), first="note contains"), "",
        "## Wrong move judgement on a bad move, comment starting with \"!\"", "",
        "Labelled comments with `wrong_move_judgement` as primary or secondary category, on a move the "
        "engine classes as an inaccuracy, mistake or blunder, whose comment starts with \"!\" "
        "(praise for a bad move), by sample half.", "",
        *([markdown(bang, first="move class"), ""] if (bang := exclaimed_bad_moves(labelled)) is not None
          else ["n/a: needs the comments (the sheet, or the cached predictions to rebuild it).", ""]),
        "## Example rows (game_id / move_number / mover)", "",
        *[f"- {c}: " + ("; ".join(ids) if ids else "-") for c, ids in examples(labelled).items()], "",
        "## Categories", "", *[f"- `{c}`: {d}" for c, d in CATEGORIES.items()], "",
    ]
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines))
    bar_chart(tables["overall"], len(labelled), out_png)
    return "\n".join(lines)


def labels_for_summary(sheet_path: Path, labels_path: Path, test: pd.DataFrame, directory: Path) -> pd.DataFrame:
    """The labels file (the committed record), with the comments rebuilt from the cached
    predictions when they are available; else the sheet. Refuses a sheet with unexported labels."""
    if not labels_path.exists():
        return pd.read_csv(sheet_path, keep_default_na=False, dtype=str)
    labels = pd.read_csv(labels_path, keep_default_na=False, dtype=str)
    if sheet_path.exists():
        sheet = pd.read_csv(sheet_path, keep_default_na=False, dtype=str)
        if not export_labels(sheet).equals(labels):
            raise SystemExit(f"the labels in {sheet_path} differ from {labels_path}: run export first")
        return sheet
    return rebuild_sheet(labels, test, directory) if directory.exists() else labels


def main() -> None:
    """Command line: sample, export, rebuild or summary of the error analysis."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["sample", "export", "rebuild", "summary"])
    parser.add_argument("--config", default=DEFAULT_CONFIG, type=Path)
    parser.add_argument("--model", help="system name of the labelled model (default: config)")
    parser.add_argument("--predictions-dir", type=Path, help="folder of the cached predictions (default: config)")
    parser.add_argument("--out", type=Path, help="output path (default: the path in the config)")
    parser.add_argument("--force", action="store_true", help="overwrite an existing sheet or labels file")
    args = parser.parse_args()
    config = load_config(args.config)
    cfg = config["error_analysis"]
    sheet_path, labels_path = REPO_ROOT / cfg["sample"], REPO_ROOT / cfg["labels"]
    directory = args.predictions_dir or REPO_ROOT / cfg["predictions_dir"]
    test = load_test_set(config)

    if args.command == "summary":
        sheet = labels_for_summary(sheet_path, labels_path, test, directory)
        out = args.out or REPO_ROOT / config["evaluation"]["results_dir"] / "error_analysis.md"
        summary(sheet, test, out, REPO_ROOT / cfg["figure"])
        print(f"wrote {out} and {cfg['figure']}")
        return
    out = args.out or (labels_path if args.command == "export" else sheet_path)
    if out.exists() and not args.force:  # protects a sheet being labelled
        raise SystemExit(f"{out} exists; use --force to overwrite or --out for another path")
    if args.command == "sample":
        model = args.model or cfg["model"]
        comments = load_predictions(directory, model, test)
        flagged = has_false_main_claim(comments, test, config["engine"]["thresholds"])
        sample = draw_sample(flagged, cfg["n_flagged"], cfg["n_random"], config["seed"])
        result = build_sheet(sample, test, model, comments, cfg["compare"], load_predictions(directory, cfg["compare"], test))
        print(f"{flagged.sum():,} of {len(test):,} test comments of {model} have a false main claim")
    elif args.command == "export":
        result = export_labels(pd.read_csv(sheet_path, keep_default_na=False, dtype=str))
    else:
        result = rebuild_sheet(pd.read_csv(labels_path, keep_default_na=False, dtype=str), test, directory)
    result.to_csv(out, index=False)
    print(f"wrote {len(result)} rows to {out}")


if __name__ == "__main__":
    main()
