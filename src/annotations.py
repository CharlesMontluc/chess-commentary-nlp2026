"""Hand labels of the factuality checker, stored without any dataset text.

The labelling sheet (config annotations.sample) contains the comments, which come from
the dataset, so it is git-ignored. What is committed (config annotations.labels) holds
only identifiers and the hand labels:
  * row id:   game_id, move_number, mover (the dataset key of the move);
  * claim id: system (human / retrieval) and claim_index, the position of the claim in
              extract_claims(comment) for that row;
  * labels:   your_label (correct / incorrect / not_a_claim) and notes.

Both directions are deterministic, because the comments, the retrieval output and the
claim extraction are:
  python -m src.annotations export    # sheet -> labels file (run after labelling)
  python -m src.annotations rebuild   # labels file + downloaded data -> sheet
  python -m src.annotations accuracy  # accuracy of the checker per claim kind -> results/checker_accuracy.md

Labels: correct / incorrect (the claim is true / false: verification), not_a_claim (the
checker extracted something that is not a claim: extraction error), unsure (left out).
"""

import argparse
from pathlib import Path

import pandas as pd

from src.engine_features import KEY
from src.evaluate import HUMAN, add_claim_context, predict_baselines
from src.factuality import ALL_KINDS, MAIN_KINDS, SEPARATE_KINDS, VERIFIED_KINDS, Claim, extract_claims
from src.data import load_test_set
from src.utils import DEFAULT_CONFIG, REPO_ROOT, load_config

ID_COLUMNS = ["system", *KEY, "claim_index"]
LABEL_COLUMNS = ["your_label", "notes"]


def texts_by_system(test: pd.DataFrame, config: dict) -> dict[str, list[str]]:
    """The labelled texts of every test row: human comments and retrieval output."""
    predictions, _ = predict_baselines(test, config)
    return {HUMAN: test["comment"].tolist(), "retrieval": predictions["retrieval"]}


def row_claims(text: str, row: dict, config: dict) -> list[Claim]:
    """The claims of one text, in extraction order (claim_index indexes this list)."""
    return extract_claims(text, row["previous_fen"], row["move_uci"], row, config["engine"]["thresholds"])


def claim_index(claims: list[Claim], kind: str, text: str) -> int:
    """Index of the first claim with this kind and matched text (identical duplicates
    in one comment are the same statement, so the first one stands for them)."""
    for i, c in enumerate(claims):
        if c.kind == kind and c.text == text:
            return i
    raise ValueError(f"claim {kind!r} {text!r} not found")


def export_labels(sheet: pd.DataFrame, test: pd.DataFrame, config: dict) -> pd.DataFrame:
    """The committed file: ids and labels of every row of the labelling sheet."""
    records = test.to_dict("records")
    texts = {HUMAN: test["comment"].tolist()}  # retrieval text is read from the sheet itself
    out = sheet.copy()
    out["claim_index"] = [
        claim_index(row_claims(texts[HUMAN][r] if s == HUMAN else comment, records[r], config), kind, text)
        for s, r, comment, kind, text in zip(sheet["system"], sheet["row"], sheet["comment"],
                                             sheet["kind"], sheet["claim_text"])]
    return out[ID_COLUMNS + LABEL_COLUMNS]


def rebuild_sheet(labels: pd.DataFrame, test: pd.DataFrame, texts: dict[str, list[str]],
                  config: dict) -> pd.DataFrame:
    """The full labelling sheet (with comments) from the committed ids and labels."""
    row_of = {key: i for i, key in enumerate(test[KEY].itertuples(index=False, name=None))}
    records = test.to_dict("records")
    sample = []
    for lab in labels.itertuples(index=False):
        r = row_of[(lab.game_id, lab.move_number, lab.mover)]
        c = row_claims(texts[lab.system][r], records[r], config)[lab.claim_index]
        sample.append({"system": lab.system, "row": r, "kind": c.kind, "label": c.label,
                       "claim_text": c.text, "checker_says_correct": c.correct})
    sheet = add_claim_context(pd.DataFrame(sample), test, texts)
    sheet[LABEL_COLUMNS] = labels[LABEL_COLUMNS].to_numpy()
    return sheet


def markdown_table(table: pd.DataFrame) -> str:
    """A small DataFrame as a markdown table (NaN shown as -)."""
    cells = table.astype(object).where(table.notna(), "-")
    lines = ["| " + " | ".join(table.columns) + " |", "|---|" + "---:|" * (len(table.columns) - 1)]
    return "\n".join(lines + ["| " + " | ".join(map(str, row)) + " |" for row in cells.itertuples(index=False)])


def checker_accuracy(sheet: pd.DataFrame) -> pd.DataFrame:
    """Accuracy of the checker on the hand-labelled claims, per kind (and core / all).

    Two kinds of error are kept apart:
      * extraction errors: labelled not_a_claim, as a share of the decided labels (all but
        unsure and empty);
      * verification errors: on the real claims (labelled correct / incorrect), how often the
        checker's verdict agrees, also split by the verdict (when it says correct / incorrect).
    The sample has about half "correct" and half "incorrect" verdicts per kind (by design), so
    the overall agreement describes this sample, not the population of claims.
    """
    sheet = sheet[sheet["your_label"].str.strip() != ""].copy()
    says_correct = sheet["checker_says_correct"].astype(str).str.lower() == "true"
    groups = {kind: sheet["kind"] == kind for kind in ALL_KINDS}
    groups["main (move_quality, notation)"] = sheet["kind"].isin(MAIN_KINDS)
    groups["verified (check, mate, material)"] = sheet["kind"].isin(VERIFIED_KINDS)
    groups["separate (fork, pin)"] = sheet["kind"].isin(SEPARATE_KINDS)
    groups["all"] = sheet["kind"].notna()
    rate = lambda a, b: round(100 * a / b, 1) if b else float("nan")
    table = []
    for name, rows in groups.items():
        label, verdict = sheet.loc[rows, "your_label"], says_correct[rows]
        decided = label != "unsure"
        real = label.isin(["correct", "incorrect"])
        truth = label[real] == "correct"
        agree = truth == verdict[real]
        said_c, said_i = verdict[real], ~verdict[real]
        table.append({"kind": name, "labelled": int(rows.sum()), "unsure": int((label == "unsure").sum()),
                      "not a claim": int((label == "not_a_claim").sum()),
                      "extraction error %": rate((label == "not_a_claim").sum(), decided.sum()),
                      "real claims": int(real.sum()), "checker accuracy %": rate(agree.sum(), real.sum()),
                      "right when it says correct %": rate(agree[said_c].sum(), said_c.sum()),
                      "right when it says incorrect %": rate(agree[said_i].sum(), said_i.sum())})
    return pd.DataFrame(table)


def main() -> None:
    """Export the hand labels without dataset text, or rebuild the sheet from them."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["export", "rebuild", "accuracy"])
    parser.add_argument("--config", default=DEFAULT_CONFIG, type=Path)
    parser.add_argument("--out", type=Path, help="output path (default: the path in the config)")
    parser.add_argument("--force", action="store_true", help="overwrite an existing output file")
    args = parser.parse_args()
    config = load_config(args.config)
    sheet_path, labels_path = (REPO_ROOT / config["annotations"][k] for k in ("sample", "labels"))
    if args.command == "accuracy":  # from the sheet (it has the checker's verdicts)
        table = checker_accuracy(pd.read_csv(sheet_path, keep_default_na=False))
        out = args.out or REPO_ROOT / config["evaluation"]["results_dir"] / "checker_accuracy.md"
        text = ("# Accuracy of the factuality checker (hand labels)\n\n" + markdown_table(table)
                + "\n\nExtraction error = not a claim; checker accuracy = agreement on real claims.\n")
        out.write_text(text)
        print(text)
        return
    out = args.out or (labels_path if args.command == "export" else sheet_path)
    if out.exists() and not args.force:  # protects the sheet being labelled
        raise SystemExit(f"{out} exists; use --force to overwrite or --out for another path")

    test = load_test_set(config)
    if args.command == "export":
        sheet = pd.read_csv(sheet_path, keep_default_na=False)
        result = export_labels(sheet, test, config)
    else:
        labels = pd.read_csv(labels_path, keep_default_na=False)
        result = rebuild_sheet(labels, test, texts_by_system(test, config), config)
    result.to_csv(out, index=False)
    print(f"wrote {len(result)} claims to {out}")


if __name__ == "__main__":
    main()
