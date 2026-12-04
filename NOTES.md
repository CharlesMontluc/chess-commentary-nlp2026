# Decision log

What we tried, what we found, what we decided and why. Newest entries at the bottom of each phase.

## Phase 1: data preparation

### Setup
- Python 3.13 virtualenv in `.venv`, pinned versions in `requirements.txt`.
- All settings in `configs/config.yaml`, fixed seed 42.
- Data files are git-ignored (`data/raw/*`, `data/processed/*`); `.gitkeep` keeps the empty folders in a fresh clone.

### Verifying the claims about the raw data (all re-checked in code)
- **Sizes:** 27,991 rows (official train) + 70,004 (official test) = 97,995. The official
  *test* file is 2.5x bigger than *train*; the download script reproduces exactly these files.
- **Legality:** confirmed. All 97,995 moves parse with python-chess, and replaying
  `move_san` on `previous_fen` gives exactly `fen` (full FEN string, incl. clocks).
  The pipeline still checks this and keeps an `illegal_move` flag, in case the data changes.
- **side_to_move:** confirmed. It is the side to play *after* the move on 100% of rows.
  We add a `mover` column (side that played the move) to avoid off-by-one-side bugs later.
- **Split leak:** confirmed. 9,302 games appear in both official files (train has 9,544
  games, test 12,310; 12,552 unique games in total). We merge and re-split by `game_id`.
- `(game_id, move_number, side_to_move)` is a unique key; there are no exact duplicate rows.
- **Concepts:** 62,812 rows (64.1%) are `[]`; 1,993 strings fail to parse; exactly the
  12 announced concept names appear. **Finding:** the 1,993 malformed strings are not
  corrupted. They are numpy-array reprs (dicts separated by a newline, no comma), and a
  one-line regex repairs all 1,993 of them. As asked, we keep them as empty + a
  `concepts_malformed` flag by default (`concepts.repair_malformed: false`), so 66.1% of
  rows have no concepts. Turning repair on is a config switch (open decision).
- We keep only the concept **names** (the LLM "reasoning" text is dropped).
