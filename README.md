# Engine-grounded chess commentary

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://chess-commentary.streamlit.app)
[![Model on HF](https://huggingface.co/datasets/huggingface/badges/resolve/main/model-on-hf-sm.svg)](https://huggingface.co/chMoGia/chess-commentary-flan-t5-base)
[![Report](https://img.shields.io/badge/report-PDF-red)](report.pdf)

**Final report:** [report.pdf](report.pdf) (LaTeX source in [report/](report/)).
**Hosted demo:** [chess-commentary.streamlit.app](https://chess-commentary.streamlit.app).
**Model:** [chMoGia/chess-commentary-flan-t5-base](https://huggingface.co/chMoGia/chess-commentary-flan-t5-base) on the Hugging Face Hub.

NLP course final project (solo). Design decisions, experiments and bugs found along the way are
logged in [NOTES.md](NOTES.md).

## Overview

Given a chess position (FEN) and a move, the system writes a short, human-style comment such as
*"Blunder: drops the knight after Bxc1."* and checks whether the claims in the comment are true.
Human chess commentary is informal and often wrong, and a model that imitates it inherits both:
fluent comments that misjudge the move are worse than no comment for a learner. The project asks
whether grounding a small generator in chess-engine analysis makes its claims more reliable, and
how to measure that reliability automatically.

Each move is analysed with Stockfish (depth 14): move class (best, good, inaccuracy, mistake,
blunder) from the centipawn loss, evaluation before and after, best move, the opponent's reply,
a short engine line, material, forks and pins. These features are serialised as text and given,
with the board and the move, to a fine-tuned Flan-T5-base (and, for comparison, a Qwen2.5-0.5B-Instruct
LoRA model). A template baseline (rules over the same features) and a retrieval baseline (the
comment of the most similar training move) bracket the learned models.

Reference-overlap metrics (BLEU, chrF, ROUGE-L, BERTScore) are reported, but the main metric is
factual: a rule-based checker extracts the checkable claims of a comment (move quality, move
notation, check, mate, material, fork, pin) and verifies each against the same engine analysis.
The checker itself was validated on 105 hand-labelled claims. The headline metric is the
**false-claim rate**: the share of comments with at least one false move-quality or notation claim.

Main findings: Flan-T5-base has a false-claim rate of 7.9% on the 12,561 test comments, against
11.4% for the human comments it learned from and 29.1% for the Qwen LoRA model. Ablations show that
the engine features carry this factuality, and that reference overlap and validation loss can both
reward the less factual system. A manual error analysis of 120 comments shows the limit of the
metric: most comments are repetitive or miss the point of the move, which no claim checker sees.

## Installation

Python 3.13 (the pinned versions in `requirements.txt` were tested with it), Stockfish on PATH
(tested with Stockfish 19: `brew install stockfish` / `apt install stockfish`, or set
`STOCKFISH_PATH`). Training needs a CUDA GPU (Colab or Kaggle notebooks, below); everything else,
including the demo, runs on the CPU.

```bash
git clone https://github.com/CharlesMontluc/chess-commentary-nlp2026.git
cd chess-commentary-nlp2026
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Then download the data, build the processed dataset (about 15 seconds per mode) and run the tests:

```bash
python data/scripts/download_data.py              # -> data/raw/chess_{train,test}.csv
python -m src.preprocessing                       # -> data/processed/truncate/{train,val,test}.parquet
python -m src.preprocessing --long-comments drop  # -> data/processed/drop/... (evaluation split, ablation)
pytest
```

All settings are in `configs/config.yaml`; the global seed is 42.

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

Data files are never committed to git: `python data/scripts/download_data.py` downloads them
(see Installation).

## Model architecture

- **Input** (`src/inputs.py`): one text per move: the position and the move, then an `engine:`
  block (move class, centipawn loss, evaluation before and after for the mover, best move, reply,
  engine line, material, forks, pins) and the dataset's concept labels. Truncated to 256 tokens.
- **Flan-T5-base** (about 250 M parameters, encoder-decoder; `training` in the config): full
  fine-tuning, AdamW, learning rate 3e-5, weight decay 0.01, 3% linear warm-up then linear decay,
  batch 16, 3 epochs; the checkpoint with the lowest validation loss is kept. This is the final model.
- **Qwen2.5-0.5B-Instruct + LoRA** (`training_qwen`; `src/causal_lm.py`): decoder-only, LoRA
  adapters, learning rate 2e-4, 1 epoch, same data and inputs.
- **Baselines** (`src/baselines/`): `template` (rules over the engine features) and `retrieval`
  (the comment of an exact position-and-move match in the training data, else of the most similar
  board among training moves of the same class, piece, capture and check).
- **Hyperparameter tuning:** a sweep over the learning rate (3e-5, 1e-4, 3e-4) was planned; the
  free GPU quota allowed only the first run, so 3e-5 was not selected by the sweep. The ablations
  give one learning-rate comparison (3e-5 vs 1e-4, below). Qwen uses the usual LoRA learning rate,
  untuned. Decoding was compared separately (six settings, a decision rule fixed in advance).
  Details: report, section 4.1.

## Training

```bash
python -m src.train --lr 3e-5                    # final Flan-T5-base -> models/flan-t5-base_lr3e-05/best/
python -m src.train --section training_qwen      # Qwen2.5-0.5B-Instruct + LoRA
python -m src.train --ablation no_engine         # an ablation (config `ablations`: full, no_engine,
                                                 # no_concepts, raw_data, full_lr1e-4), 1 epoch on 15k rows
python -m src.sweep                              # table of the training runs (val loss + val-sample scores)
```

The final Flan-T5 was trained on Colab with `notebooks/train_colab.ipynb` (checkpoints on Google
Drive, resumes after a disconnect). Qwen, the ablations and the GPU evaluations ran on Kaggle with
`notebooks/kaggle_train.ipynb` (step-by-step instructions in its first cell). Checkpoints are not
committed; the final one is on the Hugging Face Hub (link above).

## Evaluation

```bash
python -m src.engine_features        # Stockfish 19, depth 14 (about 80 min on 7 processes; resumes from its cache)
python -m src.evaluate               # template + retrieval baselines -> results/baselines.{md,json}
python -m src.evaluate --checkpoints models/flan-t5-base_lr3e-05/best [...]
                                     # baselines + trained models on the test set -> results/test_results.{md,json}
python -m src.evaluate --checkpoints <run>/best --test-subset --decodings greedy beam4 top_p0.9
                                     # decoding comparison on the fixed 3,000-row subset
python -m src.compare_cached "flan-t5-base_lr3e-05[beam4_nr3]" flan-t5-base_lr3e-05 \
    --predictions-dir results/kaggle_b/predictions --out results/kaggle_b/beam4_nr3_vs_greedy
                                     # paired test of two systems from cached predictions (CPU, no generation)
python -m src.annotations export     # hand labels of the factuality checker, without dataset text
python -m src.error_analysis sample  # error-analysis sample (120 test rows, git-ignored)
streamlit run tools/error_app.py     # label one error category per comment (every change saved)
python -m src.error_analysis export  # labels without dataset text -> data/annotations/error_labels.csv
python -m src.error_analysis summary # -> results/error_analysis.md + results/figures/error_categories.png
```

**Metrics and why.**

- **Factuality** (`src/factuality.py`), the main metric, because fluent but wrong comments are
  the failure that matters. Claim precision (share of checked claims that are true), the
  false-claim rate (share of comments with a false move-quality or notation claim), coverage
  (share of comments with a checkable claim) and verified-true rate. Check, mate and material
  count only when verified true, because their extraction from hypotheticals is unreliable; forks
  and pins are reported separately.
- **Reference overlap:** BLEU, chrF, ROUGE-L and BERTScore. They are reported because they are
  standard, but the references are noisy forum comments, so they are not used to pick systems.
- **Diversity:** distinct-1 and distinct-2, because greedy decoding repeats itself.

**Protocol.** All evaluations use the drop-mode clean test split (12,561 rows), with bootstrap
95% intervals and paired bootstrap tests (1,000 resamples, seed 42) of every model against each
baseline. Results are also broken down by seen/unseen (position, move) and by move <= 10 / > 10.
Predictions use greedy decoding (at most 128 new tokens) and are cached in `results/predictions/`
(git-ignored).

## Results

Test set, 12,561 comments; 95% bootstrap intervals in brackets; all values in %
(`results/kaggle_v5/test_results.md`).

| system | chrF | BERTScore | claim precision | false-claim rate | coverage | distinct-2 |
|---|---:|---:|---:|---:|---:|---:|
| human references | - | - | 73.5 | 11.4 [10.8, 11.9] | 33.6 | 78.1 |
| template | 5.7 | 18.5 | 100.0 | 0.0 | 49.1 | 20.7 |
| retrieval | 15.3 | 8.1 | 36.7 | 24.6 [23.8, 25.4] | 35.2 | 75.4 |
| **Flan-T5-base** | 11.6 | 9.1 | 83.3 | **7.9 [7.4, 8.3]** | 43.2 | 6.9 |
| Qwen2.5-0.5B LoRA | 15.7 | 14.8 | 43.3 | 29.1 [28.3, 29.9] | 47.6 | 20.9 |

The template is 100% precise by construction (it is written from the checker's features): a
sanity check of the checker, not a result.

**Ablations** (Flan-T5-base, 1 epoch on a 15,001-row subset, 3,000 test rows; differences
against `full`, `results/kaggle_v5/ablations_subset3000.md`):

| run | val. loss | chrF | claim precision | false-claim rate | coverage |
|---|---:|---:|---:|---:|---:|
| full | 3.299 | 10.7 | 95.2 | 1.3 | 22.6 |
| no_engine | 3.315 | +1.0 | -13.3 | +2.5 | -5.1 |
| no_concepts | 3.355 | -0.7 | +1.4 (p=0.09) | -0.6 | -5.2 |
| raw_data | 3.280 | -1.1 | -1.9 (p=0.08) | -0.1 (p=0.60) | -8.9 |
| full_lr1e-4 | 3.119 | +0.7 | -32.5 | +20.8 | +31.4 |

**Analysis.**

- **The engine features carry the factuality.** Without them, the false-claim rate almost
  triples, while chrF rises.
- **The concept labels are not what makes the model factual.** These labels are derived from
  the reference comment, so they leak information about it. Removing them does not hurt
  factuality, but the reference-overlap scores of models given concepts are optimistic.
- **Validation loss picks the wrong learning rate.** It prefers 1e-4, which is 20.8 points
  worse on false claims.
- **No decoding adds diversity for free.** None of the five alternatives to greedy raised
  distinct-2 without raising the false-claim rate (`results/kaggle_v5/decoding_subset3000.md`,
  `results/kaggle_b/`). The decoding chosen by the pre-registered rule (beam 4 + nr3) was not
  adopted; greedy stays the reported system.
- **Checker validation:** 95.6% accuracy on the 68 real claims among the 105 labelled, with no
  error on the main-metric claims (`results/checker_accuracy.md`).
- **Error analysis** (120 Flan-T5 comments, half random, half flagged by the checker;
  `results/error_analysis.md`). In the random half:
  - 62% [49, 73] are repetition loops;
  - 45% [33, 58] miss the main point of the move (as primary or secondary category);
  - only 5% [2, 14] are both correct and useful.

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
streamlit run app.py                                                  # final model (local folder, else the Hub)
streamlit run app.py -- --checkpoint models/flan-t5-base_lr3e-05/best  # a given checkpoint folder or Hub id
DEMO_CHECKPOINT=template streamlit run app.py                         # template baseline only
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

## Docker

The root `Dockerfile` builds the demo image (Python 3.13, Stockfish from Debian, CPU-only PyTorch, no
data or models). Without a mounted checkpoint, the app downloads the final model from the Hub at
first use (990 MB, kept until the container stops); mount a local `best/` folder to use it instead:

```bash
docker build -t chess-commentary-demo .
docker run --rm -p 8501:8501 chess-commentary-demo          # model from the Hub (demo.hub_model_id)
docker run --rm -p 8501:8501 \
  -v "$PWD/models/flan-t5-base_lr3e-05:/models/run:ro" -e DEMO_CHECKPOINT=/models/run/best \
  chess-commentary-demo                                     # local checkpoint
docker run --rm -p 8501:8501 -e DEMO_CHECKPOINT=template chess-commentary-demo   # template baseline
```

Then open http://localhost:8501.

Docker Space files, for anyone who wants to run the demo in Docker (Hugging Face now requires a
PRO subscription for Docker Spaces, so the hosted demo is on Streamlit Community Cloud instead;
build locally with `space/stage.sh && docker build -t chess-commentary-space build/hf-space`,
then `docker run --rm -p 7860:7860 chess-commentary-space`): `space/Dockerfile` installs Stockfish from Debian trixie
(**Stockfish 17.1**, not the 19 used for the dataset and the reported results, so a few evaluations
can differ) and CPU-only PyTorch, and downloads the model from `demo.hub_model_id` at build time.
`space/stage.sh` assembles the Space repository in `build/hf-space/` (demo code, Dockerfile,
`space/README.md` with the Space metadata); `space/MODEL_CARD.md` is the model repo's README.

## Project structure

```
app.py                     Streamlit demo (one move -> comment, Stockfish features, checker verdicts)
configs/config.yaml        all settings (paths, seed, cleaning, engine, training, evaluation, demo)
data/raw/                  original CSVs (not in git)
data/processed/<mode>/     train/val/test parquet files per long-comment mode (not in git)
data/scripts/              download_data.py
data/annotations/          hand labels (checker validation, error analysis), without dataset text
src/preprocessing.py       data pipeline (load, validate, clean, flag, split)
src/engine_features.py     Stockfish analysis of every move
src/inputs.py              model input text (engine block, concepts)
src/baselines/             template and retrieval baselines
src/train.py, causal_lm.py training (Flan-T5; Qwen with LoRA)
src/predict.py             cached generation for the test set
src/factuality.py          claim extraction and checking against the engine
src/metrics.py             BLEU, chrF, ROUGE-L, BERTScore, distinct-n, bootstrap tests
src/evaluate.py            test-set evaluation and reports
src/error_analysis.py      error-analysis sample, export and summary
src/negation_check.py      how often the checker scores a negated move-quality claim
src/demo.py                demo logic (engine, model loading, checker view)
src/...                    sweep, ablation/decoding reports, labelling helpers, utilities
tools/                     labelling apps (checker claims, error categories)
notebooks/                 exploration.ipynb; Colab and Kaggle training notebooks
tests/                     pytest unit tests
results/                   reports (Markdown/JSON) and figures; predictions not in git
models/                    trained checkpoints (not in git)
report/, report.pdf        LaTeX source and compiled report
Dockerfile                 demo image (CPU, Stockfish included)
packages.txt               apt packages for Streamlit Community Cloud (Stockfish)
space/                     Docker Space files (Dockerfile, Space README, model card, stage.sh)
NOTES.md                   decision log
```

## Limitations

- **Concept leakage:** the concept labels come from the reference comments. The final models
  use them, so their reference-overlap scores are upper bounds.
- **Incomplete tuning:** only one run of the learning-rate sweep was done. Qwen trained for
  1 epoch against 3 for Flan-T5, so the model comparison mixes architecture and budget.
- **Ablation budget:** each ablation trained for 1 epoch on a subset, with one seed. The paired
  tests cover variation across test rows, not across training runs.
- **Checker coverage:** the checker covers only some claim types. Hypotheticals, suggested
  alternatives and anything beyond a 4-ply engine window are not verified. Its validation used
  15 claims per kind. It also ignores negation: "not a good move" is scored as a claim that the move
  is good. This affects 30 of the 12,561 human comments (11.4% false-claim rate vs 11.3% without
  them) and no scored Flan-T5 claim: its 111 negated phrases repeat an earlier un-negated one,
  which is the one scored (`python -m src.negation_check`, `results/negation_check.md`).
- **The evaluation cap:** evaluations are clipped at ±1000 centipawns. As a result, some moves
  in already decided positions are classed too mildly.
- **Error analysis:** 120 comments, one annotator, no agreement measure, wide intervals.
- **Hosted demo:** it uses Debian's Stockfish (17.1), not the 19 that computed the dataset, so a
  few move classes can differ from the report. It also decodes with `greedy_nr3`, not plain
  greedy, for readability.

## Future work

- Train with an objective that rewards verified claims or penalises repetition, for example
  unlikelihood training.
- Select checkpoints on factuality and coverage, not validation loss.
- Extend the checker to hypotheticals, suggested alternatives and deeper search.
- Complete the learning-rate sweep and train Qwen for the same budget.
- Add a second annotator and an informativeness judgement to the error analysis.

## References

The report cites 27 papers ([report/references.bib](report/references.bib)). The main ones:

- Jhamtani et al. (2018), *Learning to Generate Move-by-Move Commentary for Chess Games from
  Large-Scale Social Forum Data* (ACL).
- Zang et al. (2019), *Automated Chess Commentator Powered by Neural Chess Engine* (ACL).
- Lee et al. (2022), *Improving Chess Commentaries by Combining Language Models with Symbolic
  Reasoning Engines*.
- Wiseman et al. (2017), *Challenges in Data-to-Document Generation* (EMNLP).
- Maynez et al. (2020), *On Faithfulness and Factuality in Abstractive Summarization* (ACL).
- Chung et al. (2022), *Scaling Instruction-Finetuned Language Models* (Flan-T5).
- Hu et al. (2022), *LoRA: Low-Rank Adaptation of Large Language Models* (ICLR).
- Holtzman et al. (2020), *The Curious Case of Neural Text Degeneration* (ICLR).

Dataset: [`pilipolio/chess-positions-concepts`](https://huggingface.co/datasets/pilipolio/chess-positions-concepts)
(Hugging Face). Engine: [Stockfish](https://stockfishchess.org/).
