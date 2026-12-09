"""Read and write the hand-labelling sheet (data/annotations/factuality_sample.csv)
without changing anything but the label columns.

The sheet is read with the csv module, every cell as a plain string (no type conversion,
so "True", "12" or an empty cell come back exactly as they were), and written with the
same column order, the same quoting rule as pandas' to_csv (quote only when needed),
UTF-8 and "\\n" line endings. Loading and saving without changes gives the same bytes.
Saving writes a temporary file and then swaps it in, so a crash never leaves half a file.
"""

import csv
import os
from dataclasses import dataclass
from pathlib import Path

# correct / incorrect: the claim is true / false in the position (verification);
# not_a_claim: the checker extracted something that is not a claim, e.g. a "?" used as a
# question (extraction error); unsure: left out of both.
LABELS = ("correct", "incorrect", "unsure", "not_a_claim")
BUTTON_NAMES = {"correct": "correct", "incorrect": "incorrect", "unsure": "unsure", "not_a_claim": "not a claim"}


@dataclass
class Sheet:
    """A labelling sheet: the CSV header and its rows as dicts of strings (kept as text for an exact round trip)."""
    header: list[str]
    rows: list[dict[str, str]]


def load_sheet(path: Path) -> Sheet:
    """All rows of the sheet, as strings, in file order."""
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return Sheet(list(reader.fieldnames or []), list(reader))


def save_sheet(path: Path, sheet: Sheet) -> None:
    """Write the sheet back (same columns and order)."""
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=sheet.header, lineterminator="\n")
        writer.writeheader()
        writer.writerows(sheet.rows)
    os.replace(tmp, path)


def set_label(sheet: Sheet, i: int, label: str | None = None, notes: str | None = None) -> None:
    """Change the label and/or the notes of row i (None = keep)."""
    if label is not None:
        if label not in LABELS:
            raise ValueError(f"unknown label {label!r}")
        sheet.rows[i]["your_label"] = label
    if notes is not None:
        sheet.rows[i]["notes"] = notes


def n_labelled(sheet: Sheet) -> int:
    """Number of rows with a label."""
    return sum(bool(r["your_label"].strip()) for r in sheet.rows)


def first_unlabelled(sheet: Sheet) -> int | None:
    """Index of the first row without a label (None when all are labelled)."""
    return next((i for i, r in enumerate(sheet.rows) if not r["your_label"].strip()), None)
