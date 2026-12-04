# Engine-grounded chess commentary

NLP course final project. Given a chess position (FEN) and a move, generate a short,
human-style comment such as *"Blunder: drops the knight after Qxf7"*, and check whether
the comment is factually correct using the Stockfish chess engine.

## Overview

The project has three parts:

1. **Data** (done): human comments on moves from annotated online games, validated with
   python-chess, cleaned, flagged for quality and split by game.
2. **Generation** (to do): baselines (a template baseline built on Stockfish features, and a
   nearest-position retrieval baseline), then learned models.
3. **Evaluation** (to do): text-overlap metrics and a factual-correctness check of each
   generated comment against Stockfish.

Design decisions, experiments and bugs found along the way are logged in [NOTES.md](NOTES.md).

Repository layout:

```
configs/config.yaml        all settings (paths, seed, split ratios, cleaning thresholds)
data/raw/                  original CSVs (not in git, see below)
data/processed/            train/val/test parquet files (not in git, built by the pipeline)
data/scripts/              download_data.py
src/preprocessing.py       data pipeline (load, validate, clean, flag, split)
notebooks/exploration.ipynb  dataset statistics before/after cleaning
tests/                     pytest unit tests
models/                    trained model checkpoints (not in git)
app.py, Dockerfile         demo (later phase)
```

## Installation

Requires Python 3.13.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Then download the data, build the processed dataset (about 15 seconds) and run the tests:

```bash
python data/scripts/download_data.py   # -> data/raw/chess_{train,test}.csv
python -m src.preprocessing            # -> data/processed/{train,val,test}.parquet
pytest
```

## Dataset

**Source:** [`pilipolio/chess-positions-concepts`](https://huggingface.co/datasets/pilipolio/chess-positions-concepts)
on Hugging Face, 97,995 commented moves from 12,552 games. Each row has the position before
and after the move (`previous_fen`, `fen`), the move (`move_san`), the human `comment`,
a `game_id`, and `concepts`, a list of LLM-generated labels (12 tactical/positional concepts
such as `pin`, `fork`, `mating_threat`).

Things to know about the raw data (all checked in code, details in NOTES.md):

- All moves are legal: replaying `move_san` on `previous_fen` gives exactly `fen`.
- `side_to_move` and `move_number` describe the position **after** the move. The pipeline
  adds a `mover` column (the side that played the move).
- The official train/test split leaks: 9,302 games appear in both. We merge the two files
  and re-split **by game**.
- `concepts` is empty on 66% of rows. The 1,993 rows with 2+ concepts were exported in a
  broken format; by default they are kept empty with a `concepts_malformed` flag.

**Processing** (`src/preprocessing.py`, settings in `configs/config.yaml`):

- **Cleaning:** whitespace normalisation and conservative fixing of words glued together by a
  scraping bug ("thethreat" -> "the threat"). Chess notation, chess terms, names and
  non-English comments are left untouched. The raw text is kept in `comment_raw`.
- **Quality flags** (rows are flagged, never deleted): `too_short` (< 3 words), `too_long`
  (> 40 words), `no_chess_vocab`, `chatty` (e.g. "Thanks for reading, please R&C!"),
  `duplicate`, `illegal_move`. `is_clean` = no flag set.
- **Split:** 70/10/20 of games into train/val/test, deterministic with the seed and
  independent of the input row order.

| split | games | rows | clean rows |
|---|---:|---:|---:|
| train | 8,786 | 68,605 | 45,060 |
| val | 1,255 | 9,844 | 6,436 |
| test | 2,511 | 19,546 | 12,694 |
| **total** | **12,552** | **97,995** | **64,190** |

Load a split in Python:

```python
from src.preprocessing import load_split
train = load_split("train")               # clean rows only
train_all = load_split("train", clean=False)  # all rows, with flags
```

Data files are never committed to git: use the download script to reproduce them.
