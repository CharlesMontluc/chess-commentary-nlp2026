# Engine-grounded chess commentary

**Final report:** [report.pdf](report.pdf) (LaTeX source in [report/](report/)).
**Hosted demo:** [chess-commentary.streamlit.app](https://chess-commentary.streamlit.app).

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
data/processed/<mode>/     train/val/test parquet files per long-comment mode (not in git)
data/scripts/              download_data.py
src/preprocessing.py       data pipeline (load, validate, clean, flag, split)
notebooks/exploration.ipynb  dataset statistics before/after cleaning
tests/                     pytest unit tests
models/                    trained model checkpoints (not in git)
app.py, src/demo.py        Streamlit demo (one move -> comment, Stockfish features, checker verdicts)
Dockerfile                 demo image (CPU, Stockfish included)
packages.txt               apt packages for Streamlit Community Cloud (Stockfish)
space/                     Docker Space files (Dockerfile, Space README, model card, stage.sh)
```

## Installation

Requires Python 3.13.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Then download the data, build the processed dataset (about 15 seconds per mode) and run the tests:

```bash
python data/scripts/download_data.py              # -> data/raw/chess_{train,test}.csv
python -m src.preprocessing                       # -> data/processed/truncate/{train,val,test}.parquet
python -m src.preprocessing --long-comments drop  # -> data/processed/drop/... (ablation)
pytest
```

## Demo

**Hosted demo:** [chess-commentary.streamlit.app](https://chess-commentary.streamlit.app) (Streamlit
Community Cloud, Python 3.13), with the model
[chMoGia/chess-commentary-flan-t5-base](https://huggingface.co/chMoGia/chess-commentary-flan-t5-base)
from the Hugging Face Hub, on the CPU. It installs `requirements.txt` (CPU-only torch on Linux
with Python 3.13) and `packages.txt` (Stockfish from Debian, whose version is not 19: the
sidebar shows the version in use, and a few move classes can differ from the report).

A Streamlit page. It opens on an example move already commented. Choose an example position or
paste a FEN, then pick the move from the list of legal moves (★ marks Stockfish's best), or type it
in SAN. The board is shown from the mover's side, before (arrows: the move, Stockfish's best) or
after the move. The comment shows each claim coloured by the factuality checker (green: verified
true, red: false, grey: not counted), with the move's class, centipawn loss, best move and an
evaluation bar before and after, the inference time and the model size; the Stockfish features
and the model's input text are one click away. A sidebar toggle shows the template baseline's
comment next to the model's. Invalid input (bad FEN, illegal or ambiguous move, finished game)
gives an error message. Models run on the CPU only (`DEMO_DEVICE=cuda` to use an NVIDIA
GPU; the Mac GPU is refused). Needs Stockfish on PATH, or `STOCKFISH_PATH`.

```bash
streamlit run app.py                                                  # template baseline
streamlit run app.py -- --checkpoint models/flan-t5-base_lr3e-05/best  # a trained checkpoint
```

The default checkpoint is `demo.checkpoint` in `configs/config.yaml`
(`models/flan-t5-base_lr3e-05/best`, the final Flan-T5: copy it there from Drive), used if the
folder exists, else the same checkpoint from the Hugging Face Hub (`demo.hub_model_id`,
downloaded once to the Hugging Face cache); `--checkpoint` or `DEMO_CHECKPOINT` override both
(a folder or a Hub model id; `DEMO_CHECKPOINT=template` forces the template baseline). The demo decodes with
`greedy_nr3` (greedy, no 3-gram repeated; `demo.decoding`) for readability, because plain greedy
falls into repetition loops. The reported system is greedy (`demo.decoding: null` to use it). The
page shows the decoding in the sidebar and under each comment. Without a checkpoint (or if it
fails to load) the page uses the template baseline. A checkpoint is
a `best/` folder of a training run; the run's `config.json` in the parent folder gives its inputs.

Docker (Stockfish from Debian, CPU PyTorch; the checkpoint is mounted, not copied into the image):

```bash
docker build -t chess-commentary-demo .
docker run --rm -p 8501:8501 chess-commentary-demo          # template baseline
docker run --rm -p 8501:8501 \
  -v "$PWD/models/flan-t5-base_lr3e-05:/models/run:ro" -e DEMO_CHECKPOINT=/models/run/best \
  chess-commentary-demo                                     # trained model
```

Then open http://localhost:8501.

Docker Space files, for anyone who wants to run the demo in Docker (Hugging Face now requires a
PRO subscription for Docker Spaces, so the hosted demo is on Streamlit Community Cloud instead;
build locally with `space/stage.sh && docker build -t chess-commentary-space build/hf-space`,
then `docker run --rm -p 7860:7860 chess-commentary-space`): `space/Dockerfile` installs Stockfish from Debian trixie
(**Stockfish 17**, not the 19 used for the dataset and the reported results, so a few evaluations
can differ) and CPU-only PyTorch, and downloads the model from `demo.hub_model_id` at build time.
`space/stage.sh` assembles the Space repository in `build/hf-space/` (demo code, Dockerfile,
`space/README.md` with the Space metadata); `space/MODEL_CARD.md` is the model repo's README.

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
- `concepts` is empty on 64% of rows. The 1,993 rows with 2+ concepts were exported in a
  broken format (numpy reprs); they are repaired and keep a `concepts_malformed` flag.

**Processing** (`src/preprocessing.py`, settings in `configs/config.yaml`):

- **Cleaning:** whitespace normalisation and conservative fixing of words glued together by a
  scraping bug ("thethreat" -> "the threat"). Chess notation, chess terms, names and
  non-English comments are left untouched. The raw text is kept in `comment_raw`.
- **Long comments** (> 40 words), set by `cleaning.long_comments` (compared as an ablation):
  `truncate` (default) keeps their first 2 sentences; `drop` flags them `too_long`.
- **Quality flags** (rows are flagged, never deleted): `too_short` (< 3 words), `too_long`
  (> 40 words in drop mode, > 80 words after truncation in truncate mode), `no_chess_vocab`,
  `chatty` (e.g. "Thanks for reading, please R&C!"), `non_english`, `engine_output` (pasted
  engine analysis), `duplicate`, `illegal_move`. `is_clean` = no flag set.
- **Split:** 70/10/20 of games into train/val/test, deterministic with the seed and
  independent of the input row order.

| split | games | rows | clean rows (truncate) | clean rows (drop) |
|---|---:|---:|---:|---:|
| train | 8,786 | 68,605 | 54,191 | 44,630 |
| val | 1,255 | 9,844 | 7,869 | 6,376 |
| test | 2,511 | 19,546 | 15,405 | 12,561 |
| **total** | **12,552** | **97,995** | **77,465** | **63,567** |

Load a split in Python:

```python
from src.preprocessing import load_split
train = load_split("train")                        # clean rows, mode from the config
train_all = load_split("train", clean=False)       # all rows, with flags
train_drop = load_split("train", mode="drop")      # clean rows of the other mode
```

Data files are never committed to git: use the download script to reproduce them.

## Pipeline

```bash
python -m src.engine_features        # Stockfish 19, depth 14 (about 80 min on 7 processes; resumes from its cache)
python -m src.evaluate               # template + retrieval baselines -> results/baselines.{md,json}
python -m src.train --lr 1e-4        # fine-tune Flan-T5 (config: training) -> models/<run>/best/
python -m src.sweep                  # one table of the training runs (val loss + val-sample scores)
python -m src.evaluate --checkpoints models/flan-t5-base_lr0.0001/best [...]
                                     # baselines + trained models on the test set -> results/test_results.{md,json}
python -m src.annotations export     # hand labels of the factuality checker, without dataset text
python -m src.compare_cached "flan-t5-base_lr3e-05[beam4_nr3]" flan-t5-base_lr3e-05 \
    --predictions-dir results/kaggle_b/predictions --out results/kaggle_b/beam4_nr3_vs_greedy
                                     # paired test of two systems from cached predictions (CPU, no generation)
python -m src.error_analysis sample   # error-analysis sample of the final Flan-T5 (120 test rows, git-ignored)
streamlit run tools/error_app.py      # label one error category per comment (every change saved)
python -m src.error_analysis export   # labels without dataset text -> data/annotations/error_labels.csv
python -m src.error_analysis summary  # -> results/error_analysis.md + results/figures/error_categories.png
```

Training on Colab: `notebooks/train_colab.ipynb` (checkpoints on Google Drive, resumes after
a disconnect); the final Flan-T5 was trained there. Qwen, the ablations and the GPU evaluations run on
Kaggle: `notebooks/kaggle_train.ipynb` (step-by-step instructions in its first cell). Every evaluation uses the drop-mode clean test split (12,561 rows) with bootstrap
95% intervals, the seen/unseen and move <= 10 / > 10 breakdowns, and paired bootstrap tests
of every model against each baseline. Model predictions use greedy decoding, at most 128 new
tokens, and are cached in `results/predictions/` (git-ignored). Greedy is the reported system.
Run B compared repetition controls on a 3,000-row subset and ran the decoding picked by a fixed
rule (`beam4_nr3`) on the full test split (`results/kaggle_b/`). That decoding was not adopted:
no decoding gave more varied comments without more false claims (NOTES.md, run B decision).
