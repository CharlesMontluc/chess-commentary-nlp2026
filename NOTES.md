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
  corrupted, and they are **exactly the rows with 2-5 concepts** (no parseable row has more
  than 1 concept). The export wrote every multi-element list as a numpy repr. So keeping them
  empty removes all multi-concept labels, not random noise. They are numpy-array reprs (dicts separated by a newline, no comma), and a
  one-line regex repairs all 1,993 of them. As asked, we keep them as empty + a
  `concepts_malformed` flag by default (`concepts.repair_malformed: false`), so 66.1% of
  rows have no concepts. Turning repair on is a config switch (open decision).
- We keep only the concept **names** (the LLM "reasoning" text is dropped).

### Comment cleaning
- **Whitespace:** collapse spaces/tabs/newlines, map curly quotes to straight ones.
- **Glued words** (scraping bug, e.g. "thethreat", "shouldhave", "WhenBlack").
  - *Tried 1:* wordninja on every token with wordfreq zipf < 3. **Bad:** "forking" ->
    "for king" (721 occurrences!), "counterplay" -> "counter play", "affraid" -> "a ff raid",
    "Gameknot" -> "game knot", and lower-casing ("WhenBlack" -> "when black").
  - *Final rule:* only purely alphabetic tokens (so notation like "Nxf7", "O-O", "e4" is
    never a candidate), length >= 4, not ALL-CAPS. Split if wordfreq does not know the token
    (zipf < 1), and every piece is frequent (zipf >= 3) or a chess word, and pieces of 1-2
    letters are common function words ("a", "of", ...). Exception: tokens wordfreq *does*
    know but that split entirely into function words are web typos ("ofthe" has zipf 3.33,
    "inthe" 2.58) and are split. Real chess words ("forking") are protected. Capitalisation
    is kept by cutting the original token.
  - Reviewed all 672 "known word" splits by frequency: most are right ("thisis" 338x,
    "onthe" 321x), but some are real words: "thereby", "Anand", "annotator" (-> "an not at
    or"!), "whoa", "forgo"... Frequency cannot separate them ("Anand" zipf 3.10 vs "andI"
    3.03), so they are in an explicit `PROTECTED_WORDS` list.
  - Known remaining errors: real-word typos can still be split ("discorages" -> "disco
    rages"); words glued to notation ("expectedNxg6", "ando-o") are left as they are.
  - **Bug found in the notebook:** the fixer mangled non-English comments ("brancas" ->
    "bran cas", "jogado" -> "jog a do": the pieces happen to be English words). Fix:
    `looks_english` votes per word (English vs es/pt/fr/de/it/nl word frequency, margin of
    1 zipf point, chess words do not vote since "mate"/"rook" exist in other languages).
    First version used letter runs and no margin: 2.2% "non-English", including "Rook",
    "Mate in 1" and notation-heavy lines. Final: 554 comments (0.57%), nearly all truly
    Spanish/Portuguese/Italian/French/Dutch/Swedish/... The fixer is skipped for them.
    Not a flag (would change the clean subset; open decision).
  - Effect: 56.9% of comments change beyond whitespace. Thresholds are in config.yaml.

### Quality flags (flag, never delete)
- `too_short` < 3 words, `too_long` > 40 words (counted after cleaning).
- `no_chess_vocab`: no chess word (stems like "pawn", "castl", "pinn", plus short exact
  words like "pin", "mate") and no notation (squares, SAN, castling). "move", "white" and
  "black" are deliberately *not* chess vocabulary. Added "position", "advantage" and
  "transpos" after reading samples ("Invading the heart of Black's position" was flagged).
  Result 13.1%, close to the ~13% estimate.
- `chatty`: regex for meta/social talk (thanks, please, R&C, enjoy, lol, emoticons, clock
  times, "annotation", site name). "thanks to" excluded (means "because of"), and "enjoys"
  ("Black enjoys a space advantage", found in the notebook samples). Result 3.8%,
  much lower than the ~20% estimate. A broader definition (any first-person "I/my/me")
  would flag 39.5%, which is most of the human-style commentary. **Open decision.**
- `duplicate`: same comment text (case-insensitive) as another row; one canonical copy
  (first in game_id, move_number, mover order) is kept unflagged, so the result does not
  depend on row order. Mostly short generic phrases ("I take back." 38x).
- Also noticed, not flagged: ~0.6% of comments contain engine output ("Alternative
  variation: ... $16"), and some comments are not in English (Spanish, Portuguese).
- **move_number** (found while checking outputs): it is the full-move counter of `fen`,
  the position *after* the move (100% of rows), same convention as `side_to_move`. So for
  black moves it is one higher than in standard notation (1...d5 is stored as 2). Not
  changed; to print "12...Nf6" use the counter of `previous_fen`.

### Split
- Merge both official files, then split **by game_id** 70/10/20 (train/val/test) on
  12,552 games. Method: sort unique game ids, shuffle with `numpy.random.default_rng(seed)`,
  cut by ratio. Sorting first makes it independent of row order (tested on toy data and on
  the full data after shuffling 97,995 rows); the cut gives exact game counts.
- **All rows are split, flagged or not**, and the clean subset is a filter (`is_clean`)
  inside each split, so raw and clean training runs share the same val/test games.
- Result (seed 42): train 68,605 rows / 8,786 games (45,060 clean); val 9,844 / 1,255
  (6,436 clean); test 19,546 / 2,511 (12,694 clean); 64,190 clean rows in total (65.5%). 0 games in more than one split.
- Output: `data/processed/{train,val,test}.parquet`, all columns, `comment` (cleaned) next
  to `comment_raw`. `load_split(name, clean=True)` loads a split. Note: the `concepts`
  list column comes back from parquet as a numpy array.

### Phase-1 numbers (seed 42, before the decisions below)
| flag | rate |
|---|---|
| too_short | 6.7% |
| too_long | 16.6% |
| no_chess_vocab | 13.1% |
| chatty | 3.8% |
| duplicate | 4.1% |
| illegal_move | 0.0% |
| **any flag** | **34.5%**: 64,190 clean rows of 97,995 |

### Exploration notebook
- `notebooks/exploration.ipynb` (executed, outputs saved). Reading its random samples found two
  of the issues above (non-English comments mangled, "enjoys" counted as chatty) and the
  multi-concept finding.

### Open decisions (to confirm before phase 2)
1. **Repair the multi-concept rows?** The 1,993 "malformed" strings are exactly the rows with
   2-5 concepts. Recommendation: set `concepts.repair_malformed: true` (keeps the flag for
   traceability). Only matters if concepts are used as a signal.
2. **What counts as "clean"?** Currently: no flag at all, with `too_long` > 40 words. This
   removes 16.6% of rows, often the richest annotations. `chatty` is narrow (3.8%, not ~20%),
   and non-English (0.6%) and engine output (0.6%) are not flagged. Options: keep as is; add a
   `non_english` flag; or for long comments keep the first sentence(s) instead of dropping them.
3. **Evaluation set:** report final results on the clean test split (12,694 rows) for both the
   raw-trained and the clean-trained model, so the ablation compares training data only.
   For the retrieval baseline, 7.9% of rows share (position, move) with another row (mostly
   openings): report opening/non-opening separately or exclude exact-position matches.

## Decisions taken after phase 1 review
1. **Concepts:** repair the 1,993 multi-concept rows (`concepts.repair_malformed: true`), keep
   the `concepts_malformed` flag for traceability. Concepts will be a model input, with an
   ablation with vs without concept conditioning.
2. **New flags `non_english` and `engine_output`**, both excluded from "clean".
   - `non_english` = not `looks_english` (see above), 0.6%.
   - `engine_output`: machine analysis pasted into comments (ChessBase "Alternative variation
     ... $16", GameKnot "Mistake: +0.61 » ... Best: +3.20 »", "Computer Analysis: Mate in 5",
     bare evals "(-2.82)"). A label only counts when followed by a numeric evaluation, so a
     human "Blunder: drops the knight" is not flagged. First version was case-insensitive and
     caught human sentences like "the computer analysis views this move as an inaccuracy";
     made case-sensitive. Result 807 rows (0.8%), including human comments that end with a
     pasted engine line (kept as engine output: the text is partly machine-made).
3. **Long comments (> 40 words) are kept**, and how is an ablation: `cleaning.long_comments`
   = `truncate` (default) or `drop`. Each mode writes to `data/processed/<mode>/`; the game
   split does not depend on the mode, so both datasets have the same train/val/test games.
   - `drop`: flagged `too_long` (the phase-1 behaviour).
   - `truncate`: keep the first 2 sentences. A sentence splitter for chess text was needed: a
     naive split on ". " breaks "21. Rd2" and "8. ... Ke8"; periods after move numbers,
     abbreviations ("e.g.") and single letters are not boundaries, and letter-less fragments
     (a leading "!") are merged into the next sentence.
   - Truncated comments are still long: only 56% of them fit in 40 words, and 9% of long
     comments are a single sentence that cannot be cut. So in truncate mode `too_long` means
     "> 80 words after truncation" (`cleaning.truncate.max_words`), 97% fit. **To confirm.**
   - Manual review of 30 random truncations: ~27 read as a complete comment; misses are a cut
     inside a quotation, an engine dump (now flagged anyway), and setups whose payoff is in
     sentence 3. In 32% of cases the 3rd sentence starts with a connective/pronoun ("But",
     "This"), so the cut text sometimes continues an idea.
   - Flags are computed on the final text, so truncation also removes trailing chat ("hope
     you enjoyed", chatty 3.8% -> 2.8%) and sometimes the only chess words (no_chess_vocab
     13.2% -> 13.9%).
   - A `truncated` column marks rows whose text was actually shortened (11,756).
   - Known limit: sentences glued without a space ("or not.The only defense") are not split,
     so some kept texts are longer than 2 real sentences.
4. **Evaluation protocol for phase 2** (agreed): evaluate both the raw-trained and the
   clean-trained models on the clean test split; report every model separately on opening
   and non-opening positions; bootstrap 95% confidence intervals for every metric, with a
   fixed seed. Open: which clean test (the drop-mode clean test, 12,561 rows, is a strict
   subset of the truncate-mode one, 15,405 rows, and has only untouched references), and how
   "opening" is defined.

### Numbers after these decisions (seed 42)
| flag | truncate (default) | drop |
|---|---:|---:|
| too_short | 6.7% | 6.7% |
| too_long | 0.5% | 16.6% |
| no_chess_vocab | 13.9% | 13.1% |
| chatty | 2.8% | 3.8% |
| non_english | 0.6% | 0.6% |
| engine_output | 0.7% | 0.8% |
| duplicate | 4.1% | 4.1% |
| illegal_move | 0.0% | 0.0% |
| **clean rows** | **77,465 (79.0%)** | **63,567 (64.9%)** |

Clean rows per split, truncate / drop: train 54,191 / 44,630; val 7,869 / 6,376;
test 15,405 / 12,561. Concepts: 64.1% of rows empty, 1,993 rows with 2-5 concepts (repaired).

## Evaluation protocol (final, before phase 2)
- **Single test set for every model:** the drop-mode clean test split, 12,561 rows
  (`load_split("test", mode="drop")`). It is a strict subset of the truncate-mode clean test.
  **Limitation:** it contains no comment over 40 words (max 40), so performance on long
  comments is not measured, including for models trained on truncated long comments.
- Train data varies by experiment (raw vs clean, truncate vs drop, with vs without concepts);
  the test set never does.
- **Main breakdown, seen vs unseen:** a test row is *seen* if its (position, move) pair also
  appears in the train split. Position = the first 4 FEN fields of `previous_fen` (board, side
  to move, castling, en passant); the two move counters are ignored because the same position
  reached at another move number is still the same position. "Train split" = all train rows,
  flagged or not, so the breakdown is the same for every model.
  - Seen: **762 / 12,561 (6.1%)**, unseen: 11,799. With the full FEN (counters included):
    722 (5.7%). Against clean train only: 671 (drop) / 706 (truncate).
  - The seen bucket is small, so its confidence intervals will be wide.
- **Secondary breakdown, game phase:** full move <= 10 vs > 10, using the move's *own* number
  (counter of `previous_fen`; the dataset's `move_number` is one too high for black moves).
  <= 10: 3,363 (26.8%), > 10: 9,198. Seen rows are almost all early: 735 of 762.
- Bootstrap 95% confidence intervals for every metric, fixed seed; both breakdowns reported
  for every model.

## Phase 2: models and evaluation

### Approved plan
- **Final comparison:** template baseline, retrieval baseline, Flan-T5-base (full fine-tune),
  Qwen2.5-0.5B (LoRA). The brief asks for 2-3 architectures.
- Small sweep on Flan-T5-base: 3 learning rates, selected on val.
- Ablations (one factor at a time vs the full model): with/without engine features,
  with/without concepts, raw vs clean training data, truncate vs drop. If GPU time gets tight,
  ablations run on Flan-T5-small, and base + Qwen are kept for the main comparison.
- Training: config-driven script for Colab, checkpoints on Google Drive, resumable.
- Metrics with bootstrap 95% CIs; **paired bootstrap tests** on the same test rows for every
  comparison we claim (model vs baseline, each ablation vs full model).
- Factuality checker: fork and pin claims are reported separately and kept only if their
  hand-labelled accuracy is good.
- Order: engine features -> two baselines -> evaluation -> **stop for review** before GPU work.

### Step 0: Stockfish features (`src/engine_features.py`)
- **Stockfish 19** (Homebrew), fixed **depth 14**, 1 thread per process, 7 processes. A new
  game (`ucinewgame`, clears the hash table) before every position, so a position's result does
  not depend on which positions were analysed before. Checked: same scores when re-run.
  About 106 ms per position on an M2.
- Every position before and after each move is analysed once (unique FENs), in chunks cached
  to `data/processed/engine_cache/` so an interrupted run resumes.
- **Conventions:** all scores from the point of view of the side that moved. Scores clipped to
  +/-1000 cp, and a forced mate counts as +/-1000 cp; `mate_before`/`mate_after` keep the signed
  distance to mate (positive = the mover mates, 0 = mate delivered). `cp_loss = max(0,
  eval_before - eval_after)`; classes best (engine's first choice) / good / inaccuracy >= 50 /
  mistake >= 100 / blunder >= 300.
  - Consequence of the cap: in an already lost (or won) position both evals sit at the cap, so
    every move gets cp_loss 0 ("good"). Missing a mate while staying above +1000 is not a loss.
  - Before and after are separate searches, so the engine's own best move can show a loss.
    On the full data: 2,012 best moves (2.1%) have cp_loss >= 50 (1,582 below 100, 43 above
    300, max 1,544). The big ones are a depth horizon, not noise: the search after the move,
    rooted one ply later, finds a forced mate that the depth-14 search before the move missed
    (e.g. eval +544 before, mated in 2 after). The position was already lost, so the move is
    not to blame. The move class puts "best" first, and the factuality checker also treats the
    engine's first choice as loss 0 (found because 1.4% of the template's "The best move."
    were judged false in a dry run). Non-best moves can inherit the same optimistic "before"
    evaluation: a known limit of the fixed depth.
- **Material along the engine line:** the move plus 4 plies of the engine's best reply line;
  `pieces_lost_line` / `pieces_won_line` list captured piece types. This is what grounds
  "drops the knight" / "wins a pawn".
- **Pins** (`find_pins`): a bishop/rook/queen sees an enemy piece with a *more valuable* enemy
  piece directly behind it (absolute pins to the king and relative pins). A skewer (more valuable
  piece in front) is not a pin. Counted before and after the move.
- **Forks** (`fork_targets`): the moved piece attacks at least two non-pawn enemy pieces that are
  the king, more valuable than the attacker, or undefended.
- **Full run:** 165,081 unique positions (97,995 moves), about 80 min of engine time on 7
  processes (the first night was lost to the Mac sleeping; `caffeinate` + the chunk cache made
  that harmless). Checks: every expected FEN analysed exactly once, no missing score, all
  scores within +/-1000, one feature row per move, no missing eval/cp_loss/move class.
  Move classes: best 40.9%, good 30.1%, inaccuracy 9.7%, mistake 12.8%, blunder 6.5%.
  4 moves have no engine line: positions that are draws by rule (K+B vs K; past the 75-move
  rule) where the players kept moving; python-chess treats them as finished (eval 0).
  After the stricter pin rule (rebuilt from the cache in 26 s): a pin on the board after the
  move in 44.0% of rows (was 52.0%), a fork by the moved piece in 2.5%.
- Smoke test on 12 commented test moves: "Kd6 ?? ... Checkmate in 3" -> blunder, mate_after -3;
  "O-O ??? White could have won a free rook" -> blunder, best move Bxh8.
- **Bug found while testing the checker:** the first pin definition (any more valuable piece
  behind) counted 1.e4 d5 2.Qg4 as "pinning" the g7 pawn to the g8 knight. Geometrically true,
  but not what commentators call a pin, and so common that every pin claim would be "correct".
  Now the piece behind must be the king or a more valuable rook/queen. Regression test added.
  Features are rebuilt from the cached engine analyses (no new engine run).

### Factuality checker (`src/factuality.py`)
- Rule-based claim extraction (regex), each claim checked in three positions: before the move,
  after it, and after the engine's best reply.
- Core claims (main metric): `move_quality` (blunder/"??" needs cp_loss >= 300, mistake/"?" >= 100,
  inaccuracy/"?!" >= 50, "good/best move"/"!" < 50), `check` (gives check / was in check),
  `mate` (lenient: some mate exists - delivered, forced by the engine before or after the move
  for either side, or a mate-in-1 threat), `material` (wins/loses/sacrifices/takes, with the
  named piece, along the engine line), `notation` (each written move must be legal before the
  move, after it, or after the engine reply).
- Separate: `fork`, `pin` (lenient: one exists in any of the three positions).
- Annotation glyphs count only at the start of the comment or attached to the played move:
  a "?" in prose is usually a question ("Why not Nf3?").
- "White"/"Black" just before a material verb sets who gains; otherwise the mover is assumed
  ("I", "he" are ambiguous: a known error source).
- Metrics: core claim precision (correct / all core claims), share of comments with at least
  one false core claim, share with at least one core claim (coverage); per kind as well.

### Baselines (step 2-3), evaluated on the drop-mode clean test (12,561 rows)
- Full tables with 95% CIs and paired tests: `results/baselines.md` (`results/baselines.json`).
  `python -m src.evaluate` reruns everything (about 3.5 min with BERTScore cached in
  `results/predictions/`, gitignored). Two reruns gave identical numbers.

| system | BLEU | chrF | ROUGE-L | BERTScore | claim prec. | false-claim rate | coverage | length | distinct-1 | distinct-2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| human | - | - | - | - | 65.2 | 22.3 | 47.9 | 16.4 | 28.6 | 78.1 |
| template | 0.1 | 5.7 | 7.8 | 18.5 | 100.0 | 0.0 | 66.9 | 3.9 | 9.6 | 20.7 |
| retrieval | 0.7 | 15.2 | 8.6 | 8.1 | 34.6 | 34.3 | 46.7 | 20.3 | 26.5 | 75.4 |

- **Text metrics disagree.** chrF prefers retrieval (+9.5, p<0.001), BERTScore prefers the
  template (-10.3 for retrieval, p<0.001): short generic chess sentences sit close to many
  references in embedding space, while retrieval's long real comments share characters but
  talk about other things. So no single text metric is the headline; we report chrF and
  BERTScore together with factuality.
- **The checker accepts all template claims** (100%): a sanity check, since every template
  sentence is written from the same engine features the checker uses.
- **Humans are only 65% "correct"** by the checker. Part is real (annotators misjudge moves,
  talk about other lines), part is checker strictness (lenient for mate/fork/pin, but quality
  words in prose and "I"/"he" subjects are error sources). The hand labels will tell us how much.
- **Retrieval copies comments from other games**, so its claims are mostly wrong (34.6%),
  except on seen pairs (58.9%, close to the human level there, 72.8%) where the exact
  position-move key finds the original commentary.
- Retrieval found an exact key for 706 rows; seen = 762 because seen uses all train rows and
  retrieval only the clean ones.
- Per-kind precision, human / retrieval: quality 57.0 / 53.4, check 44.8 / 47.9,
  mate 46.9 / 23.7, material 40.1 / 25.8, notation 76.3 / 33.9; separate: fork 26.9 / 12.1,
  pin 87.7 / 67.0 (pin likely inflated by the lenient check; decide after hand labels).
- **Bug: distinct-n bootstrap.** The interval did not contain the point estimate: a resample
  repeats rows, which lowers unique/total n-grams, and the ratio also shrinks with set size.
  Now distinct-n is measured on 500 distinct rows drawn without replacement, averaged over
  10 draws, so all systems and subsets are compared at the same size. Regression test on a
  Zipf-like corpus. Remaining quirk: with only 10 draws per resample, a paired interval can
  touch the point (retrieval - template distinct-1 on unseen: +17.2 [+16.3, +17.2]).
- **Hand-labelling sheet:** `data/annotations/factuality_sample.csv`, 105 claims (54 human,
  51 retrieval; per kind 8 the checker says correct + 7 incorrect). Checker accuracy per kind
  from these labels decides whether fork/pin are kept.

### Hand labels of the factuality checker (`src/annotations.py`)
- The labelling sheet `data/annotations/factuality_sample.csv` contains dataset comments, so it
  is git-ignored. Committed instead: `data/annotations/factuality_labels.csv` with only the row id
  (game_id, move_number, mover), the claim id (system, claim_index = position of the claim in
  `extract_claims(comment)`) and the labels (your_label, notes).
- `python -m src.annotations export` writes the labels file from the sheet;
  `python -m src.annotations rebuild` rebuilds the full sheet from the labels file and the
  downloaded data (retrieval output and claims are deterministic). Round trip on the sheet:
  identical, every column.
- `src.evaluate` used to rewrite the sheet on every run, which would have erased the labels:
  it now keeps an existing sheet.

### Step 3: Flan-T5-base training script (`src/train.py`, `src/inputs.py`)
- **Input text** (`src/inputs.py`, shared with the Qwen model later): one line,
  `comment on this chess move | position: <FEN> | move: 29... Nc2 (black knight) | engine:
  mistake, loss 105 cp, eval 536 -> 431 for the mover, best Nb3, reply Qc1 | line: wins bishop |
  fork: queen, rook | pins: 1 by the mover | concepts: fork`. " | " instead of newlines because
  the T5 tokenizer turns newlines into spaces. The engine block (engine/line/fork/pins) and the
  concepts block are the two input ablations (`training.inputs`).
  Lengths with the T5 tokenizer: sources 122 tokens on average, max 171 (limit 256, nothing
  cut); targets 33 on average, 0.37% longer than the 128-token limit (cut). No unknown tokens
  in the sources.
- **Training data:** clean train rows of the config mode (truncate, 54,191 rows); the raw and
  drop variants are config switches. **Validation:** always the drop-mode clean val split
  (6,376 rows; first written here as 7,869, the truncate-mode count), whatever the training data, so the validation loss is comparable across runs
  and matches the test set. The checkpoint with the lowest validation loss is kept (`best/`).
- **Loop:** plain PyTorch (AdamW, weight decay 0.01, linear warm-up over 3% of the steps then
  linear decay, gradient clipping at 1.0, batch 16, 3 epochs = 10,158 steps). Not the Hugging
  Face Trainer: it needs `accelerate`, and the plain loop is short enough to read in full.
  bf16 mixed precision on GPUs that support it, else fp32 (fp16 overflows in T5).
- **Resuming (Colab):** every 500 steps `last/` holds the model, optimizer, scheduler, step and
  RNG states; it is written to a temporary folder and then swapped in, so a disconnect during
  the write leaves the previous checkpoint. The data order of an epoch depends only on
  (seed, epoch), so a resumed run sees the same batches. Checked: 8 steps in one go vs 4 steps +
  resume to 8 (flan-t5-small, CPU) give **bit-identical weights**, the same validation loss
  and the same learning rate. A finished run writes `done.json` and deletes `last/` (2.8 GB for
  flan-t5-base, mostly AdamW's two moment estimates); a rerun then does nothing.
- **LR sweep:** 3e-5, 1e-4, 3e-4 (`training.lr_sweep`), log-spaced around the usual range
  for fine-tuning T5 with AdamW; the run with the lowest validation loss is selected.
- **Local smoke test** (500 training rows, 64 val rows): flan-t5-small on the Mac GPU (MPS)
  and flan-t5-base on CPU (3 steps, 6.5 s/step, loss 4.2), both save `best/` and `last/`.
  flan-t5-base does not fit on the Mac GPU (8 GB shared memory: weights + gradients + AdamW
  state are about 4 GB before activations), so real runs are on Colab.
- **Colab:** `notebooks/train_colab.ipynb` mounts Drive, clones the repo, installs the pinned
  requirements except torch (Colab's torch matches its CUDA driver), unpacks the processed data
  (`data/processed/colab_data.tar.gz`, uploaded once to Drive, never committed), runs the tests
  and launches the first sweep run with checkpoints on Drive.
- **Decisions (review):** validation always on the drop-mode clean val split; checkpoint and
  learning rate selected by validation loss; sweep 3e-5 / 1e-4 / 3e-4.
- **End-of-run scores on a validation sample:** when a run is finished, its `best/` checkpoint
  generates on 500 fixed validation rows (drawn with the global seed, so the same rows for every
  run) and they are scored like the test set, without BERTScore: chrF, BLEU, ROUGE-L, claim
  precision, false-claim rate, coverage, length, distinct-n. The human comments of the same rows
  are scored too (factuality reference). Saved in the run folder (`val_metrics.json`,
  `val_sample.csv`); `python -m src.sweep` puts every run in one table (loss + these scores).
  Decoding: greedy, at most 128 new tokens (`training.generation`). If a disconnect hits during
  this step, rerunning repeats only this step (the run is marked done after it).
- **Decoding fixed (decision):** greedy, at most 128 new tokens, for the validation sample and
  identical for the test evaluation of every model (`training.generation`).

## Phase 3 preparation (branch `phase3-prep`, while the Flan-T5-base sweep runs)

### Task 1: test-set evaluation of trained checkpoints (`src/predict.py`, `src/evaluate.py`)
- `python -m src.evaluate --checkpoints <run>/best [...]` adds trained models to the same report
  as the baselines (`results/test_results.{md,json}`): text metrics, BERTScore, factuality,
  seen/unseen and move <= 10 / > 10 breakdowns, bootstrap CIs, and paired tests of every model
  against each baseline (plus retrieval vs template, as before). Without checkpoints the script
  does exactly what it did (baselines report + labelling sample).
- **Inputs per model:** each checkpoint is fed the input text it was trained with (engine /
  concept blocks, token limits read from the run's `config.json`), so ablation checkpoints are
  evaluated on their own inputs. **Decoding:** the same for every model, `training.generation`
  of the current config (greedy, at most 128 new tokens; decided).
- **Cache:** generations in `results/predictions/<run>.generations.parquet`, reused while the
  checkpoint weights (file sizes and times), input settings, decoding and test rows are unchanged;
  BERTScore is cached per system as before.
- `--limit-test N` (first N rows) for quick checks, with its own cache folder and report name, so
  it can never overwrite the real caches (a 300-row check would otherwise have replaced the
  baselines' cached BERTScore).
- A circular import (train -> evaluate -> predict -> train) is avoided by importing `src.predict`
  inside `evaluate.main`, so `src/train.py` is unchanged while the sweep runs.
- **Check:** flan-t5-small trained 8 steps on 64 rows (MPS). Full test set: generation of
  12,561 comments on MPS, BERTScore for the new system only, total about 30 min; a rerun uses
  the cached predictions (6 min, bootstrap only) and gives identical results. The baselines'
  numbers inside the combined report are identical to `results/baselines.json`. The smoke-test
  reports were deleted, not committed.
- **Seen in the check:** the undertrained model copies the input ("Qh4 (white queen) is a
  blunder, loss 497 cp, ...") and gets 87% claim precision with 14% coverage. Claim precision
  alone rewards restating engine facts; it has to be read with coverage, the text metrics and
  the hand-label accuracy of the checker.
- **Open question (evaluation protocol):** distinct-n uses 500 distinct rows, but a bootstrap
  resample of the "seen" subset (762 rows) only has about 481 distinct rows, so its intervals
  are measured on fewer rows than the point estimate and sit slightly low (human distinct-2 on
  seen: 78.4 [78.1, 79.8]). Other subsets are large enough. Possible fix: sample
  min(500, 0.6 x subset size) rows for both the point estimate and the resamples.

### Protocol changes after the task-1 review (made before any model result)
- **Distinct-n on small subsets (decision):** the sample is min(500, 0.6 x subset size) rows, for
  the point estimate and every resample alike (a resample of n rows holds about 0.63 n distinct
  rows, so 0.6 n is always available). Only the "seen" subset (762 rows -> 457) is affected;
  its intervals now contain the point (human distinct-2 on seen: 78.4 [78.1, 79.8] before,
  79.3 [78.6, 80.2] after). Since the size depends on the subset, **distinct-n is only compared
  between systems within the same subset**, never across subsets. Every other baseline number is
  unchanged (checked: only seen distinct-1/2 differ).
- **Copy rate (new metric, decision):** a comment is *copied* when at least half of its word
  4-grams (lowercased, words = letters/digits, punctuation dropped) also occur in the input text
  of its row; comments under 4 words are not copied. Copy rate = share of copied comments,
  reported next to claim precision and coverage for every system, with CIs and paired tests.
  The input text is the full one (engine + concepts) for every system, so humans and baselines
  give a reference and an ablated model cannot look better just because it saw less.
  Why 4-grams: input fields like "Qh4 (white queen)" share 2-3 word stretches with prose, but four
  words in the same order match almost only copied text. Baselines: human 0.0%, template 0.0%,
  retrieval 0.0%. On the 8-step model (first 300 test rows): 2.7%; its copies are long spans of
  the engine fields ("blunder, loss 497 cp, eval -150 -> -647 for the mover, best Qxf7, reply
  Qg6", 60% of its 4-grams). Borderline example just under the threshold: "The white queen is the
  best, but the eval -644 -> -604 for the mover, best Qh3, reply Qxh6." (47%).

### Labelling tool (`tools/label_app.py`, `src/label_sheet.py`)
- Asked for because labelling took about 6 min per claim (copying every position to Lichess).
  `streamlit run tools/label_app.py`: one claim at a time, boards before/after (python-chess SVG,
  move arrow, mover's side), the move as "29... Nc2", the comment with the claim marked, the
  checker's verdict, the engine data of the row (class, cp loss, evals, best move, engine line in
  SAN, material along the line, forks, pins) and Lichess links for both positions.
- Labels: correct / incorrect / unsure (is the claim true in the position?). Every click saves
  to the sheet at once (temporary file swapped in). The sheet is read and written with the csv
  module as plain strings, so nothing but the two label columns can change: a load/save round
  trip of the real sheet is byte-identical (test), and a scripted session (Streamlit AppTest on a
  copy) changed exactly the cells it labelled. All 105 claims render.

### Task 2: Qwen2.5-0.5B-Instruct with LoRA (`src/causal_lm.py`, `--section training_qwen`)
- **Same pipeline, different model.** `python -m src.train --section training_qwen`: the config
  section lists only what differs from `training` (kind, model, learning rate, LoRA), so the
  data (clean truncate train), input text (src/inputs.py), validation protocol (drop-mode clean
  val, best checkpoint by validation loss), resumable checkpoints, end-of-run scores on the 500
  fixed validation rows, and decoding are the same by construction.
- **Prompt:** the input text is the user turn of Qwen's chat template (default system message),
  the comment is the assistant turn, ended by `<|im_end|>` so the model learns to stop.
  Qwen tokens: inputs 115 on average (max 146 of 3,000 train rows, limit 256), targets 28 (p99 96,
  limit 128). **Loss on the answer only:** prompt and padding labels are -100.
- **LoRA choice:** rank 16, alpha 32 (scale alpha/r = 2), dropout 0.05, on every linear layer of
  the transformer blocks (q, k, v, o, gate, up, down). Adapting all linear layers, not only the
  attention projections, matters more than the rank for small models (QLoRA paper finding);
  r 16 is a common middle value. 8,798,208 trainable parameters, 1.8% of the 494M (computed from
  the model config). Learning rate 2e-4, usual for LoRA (the adapters start at zero, so larger
  steps than full fine-tuning); weight decay, warm-up, schedule, batch 16 and 3 epochs as Flan-T5.
  The base model is loaded in fp32 and frozen; bf16 autocast on GPUs that support it, as Flan-T5.
- **Decoding:** Qwen's own generation config *samples* (temperature 0.7, top-p 0.8, top-k 20,
  repetition penalty 1.1, from its generation_config.json). It is replaced by plain greedy decoding (num_beams 1, at most 128 new
  tokens, stop at `<|im_end|>`) so decoding is identical for every model, as decided.
  Generation pads on the left so each answer directly follows its prompt.
- **Checkpoints:** best/ and last/ hold the adapters only (plus the tokenizer); last/ also the
  optimizer state of the adapters. Resume reloads the adapters with `is_trainable=True`; tested
  on a tiny Qwen2 model that the trainable parameters come back with the same names, order and
  values, so the saved optimizer state lines up. `src.predict` loads base + adapters from a run's
  config.json, so `src.evaluate --checkpoints <qwen run>/best` works as for Flan-T5.
- **Flan-T5 path unchanged:** src/train.py only gained dispatch points on `training.kind`
  (default seq2seq). Checked against the previous version on CPU: identical weights, optimizer
  state, logs and validation-sample scores (partial run and complete run).
- **Local testing limit:** a Qwen run on the Mac GPU (8 GB shared memory) froze the laptop and
  was stopped; Qwen is not run locally (CPU at most 8 rows, batch 1, 2 steps if ever needed).
  Tests use a tiny random Qwen2 model (CPU) with the real tokenizer: answer-only labels and right
  padding, LoRA trains only adapters with the configured target modules, generation returns only
  new text with left padding, adapter checkpoint round trip. The real model is first run on Colab
  (`notebooks/train_qwen_colab.ipynb`).
- **Merge note:** the distinct-n change (task-1 review) also changes the end-of-run validation
  scores (distinct-n on 300 of the 500 sample rows instead of 500). Merge `phase3-prep` into main
  only after the Flan-T5 sweep is finished, so all sweep runs are scored the same way.

### After the task-2 review
- **Qwen: 3 epochs**, as Flan-T5. **Limitation for the report:** Qwen is trained with a single
  learning rate (2e-4, the standard value for LoRA), while Flan-T5-base had a 3-value sweep
  (3e-5, 1e-4, 3e-4) with the best run picked by validation loss. Qwen's result is therefore one
  untuned point and may understate what it can do.
- **Fourth hand label `not_a_claim`** (button "not a claim"): the checker extracted something
  that states nothing checkable, e.g. a "?" used as a question. Existing labels are untouched
  (the label column only gains a value); the round-trip test still passes. This keeps two kinds
  of checker error apart.
- **`python -m src.annotations accuracy`** (writes `results/checker_accuracy.md`), per kind plus
  core and all: labelled, unsure, not a claim, **extraction error %** = not_a_claim / decided
  labels (all but unsure), real claims (correct + incorrect), and **checker accuracy %** =
  agreement with the checker's verdict on real claims only, also split into "right when it says
  correct" and "right when it says incorrect". The sample was drawn with about half "correct"
  and half "incorrect" verdicts per kind, so the overall agreement describes this sample, not
  the population of claims; the two split rates are the ones to quote.
- **Rescore command:** `python -m src.sweep --output-dir <runs> --rescore` recomputes every
  finished run's val_metrics.json from its saved val_sample.csv with the current metrics (no
  model needed): the sample rows are joined to the drop-mode clean validation rows by
  (game_id, move_number, mover), the saved references must equal the validation comments, and
  the copy rate uses the full input text as on the test set. The first original file is kept
  as val_metrics.orig.json; the new file is marked `"rescored": true`. The sweep table gained a
  copy-rate column. **To do after merging `phase3-prep` into main (once the Flan-T5 sweep is
  finished):** run it once on the Drive runs folder, so the sweep runs (scored with the old
  distinct-n and no copy rate) and the Qwen run are scored the same way. Checked on a fake run
  built from 200 real validation rows with the human comments as predictions: model and human
  rows identical, chrF/BLEU/ROUGE-L 100.
- **Push of `phase3-prep`:** the push hangs in `git credential-osxkeychain` (the macOS keychain
  waits for an approval that a background command cannot give); to be pushed from a terminal.

### Check: Flan-T5 tied-weights warning when best/ is reloaded
- Colab prints "[transformers] The tied weights mapping and config for this model specifies to
  tie shared.weight to lm_head.weight, but both are present in the checkpoints with different
  values, so we will NOT tie them". Cause: Flan-T5's hub config.json has
  `tie_word_embeddings: false`, but transformers 5.26 loads it as `true` and writes `true` into
  every saved config.json. The same warning already appears when the original
  google/flan-t5-small is loaded from the hub, before any training.
- What the loader does (checked with flan-t5-small, 6 steps on CPU, transformers 5.26.0, the
  version Colab installs from requirements.txt): the hub model is loaded untied (lm_head and
  shared are different tensors), so training updates them separately. The saved best/ holds
  both. After reloading best/, **lm_head equals the saved lm_head, not shared.weight**, the two
  stay separate tensors, every saved tensor is bit-identical, and **the validation loss of the
  reloaded model equals the logged one exactly** (4.473208282010775 both).
- So nothing is tied and **no fix was made**; the sweep's val_sample.csv generations (run 1
  included) come from the trained weights. The warning is harmless. It could be silenced by
  loading with `tie_word_embeddings=False`, but that would be a change on the sweep's code path
  for no change in results, so it is left as is.

### Task 3: ablation setup (config section `ablations`, `notebooks/ablations_colab.ipynb`)
- **Budget (decision): 1 epoch per run, Flan-T5-base, the learning rate of the sweep winner.**
  Why: sweep run 1 ran at 1.17 s/step on Colab (bf16 GPU), about 3.5 h for 3 epochs (10,158
  steps) with validation, so the first plan (4 ablations at 3 epochs plus a second seed, about
  5 full runs) needed 17-18 GPU hours. The last two epochs add little: run 1's validation
  loss was 3.047 at step 3,000 (0.9 epoch), 2.974 at 6,000 and 2.943 at the end (10,158), so
  only 0.10 more after step 3,000 (0.07, then 0.03). A 1-epoch run should therefore rank the
  input and data choices much as a 3-epoch run would (an assumption, not checked).
- **Runs (6, about 7 h):** one factor at a time against the full model (clean data, truncate
  mode, engine and concept blocks):

  | run | change | train rows | steps (1 epoch, batch 16) |
  |---|---|---:|---:|
  | full | none (reference at the same budget) | 54,191 | 3,386 |
  | full_seed43 | training seed 43 (run-to-run variance) | 54,191 | 3,386 |
  | no_engine | no engine block in the input | 54,191 | 3,386 |
  | no_concepts | no concepts block in the input | 54,191 | 3,386 |
  | raw_data | raw training rows (no cleaning) | 68,605 | 4,287 |
  | drop_mode | long comments dropped, not truncated | 44,630 | 2,789 |

  20,620 steps x 1.17 s = 6.7 h, plus validation (every 1,000 steps and at the end) and the
  500-row validation sample of each run, about 7 h.
- **Same epochs, not same steps, for the data ablations (decision):** raw_data gets 27% more
  steps and drop_mode 18% fewer than the full model. The step counts are reported with the
  results: these two ablations change the amount of training as well as its content.
- **Fair reference:** the full model is retrained at 1 epoch (`full`), so every ablation is
  compared with a model of the same budget. This is not the 3-epoch run cut at epoch 1: the
  learning rate decays to zero over the 1 epoch. A second seed (`full_seed43`) measures how much
  two identical runs differ; an ablation's difference smaller than that is not interpreted.
  The seed changes the data order and dropout only (`training.seed`, null = global seed); the
  500 validation-sample rows stay those of the global seed (checked: same rows for seeds 42/43).
- **The reported model stays the 3-epoch sweep winner.** The ablation table is labelled
  "1-epoch budget" wherever it appears.
- **Bias (limitation for the report):** the learning rate was selected by the sweep for the full
  3-epoch setup and is reused for every ablation, untuned. This can only favour the full model,
  and the best learning rate for 1 epoch may differ from the best for 3. The second seed helps
  judge whether differences are larger than run-to-run noise, not this bias.
- **Implementation:** `python -m src.train --ablation <name>` = `training`, then the shared
  `ablations` keys (learning rate, epochs), then the run's own change (nested keys merged, so
  `inputs: {concepts: false}` keeps `engine_features: true`). Run folders
  `ablation-1ep_<name>`, in their own Drive folder (`MyDrive/chess-commentary/ablations`).
  **The learning rate is set in one place, `ablations.learning_rate`** (null until the sweep
  ends; the runs refuse to start while it is null). `seed` was added to the settings that must
  match on resume.
- **Checks:** tests that each ablation differs from the full model in exactly its one factor
  (plus learning rate, epochs and run name) and that a missing learning rate or unknown name
  stops the run. The default training path is unchanged: a 3-step flan-t5-small run before and
  after the change gives bit-identical weights, optimizer state and logs. Three ablation runs
  (full, full_seed43, no_engine) ran end to end on CPU with flan-t5-small (32 rows); no_engine's
  inputs have no engine block. The notebook loop stops at the first failed run (checked in
  IPython). Its last cell rescores the ablation runs (copy rate) and writes `ablations.md`.

## Compute limit: sweep stopped, GPU work moved to Kaggle
- **The Flan-T5-base sweep was stopped by the compute limit.** Colab's free GPU quota ran out
  (no paid plan). Run 1 (learning rate 3e-5, 3 epochs, 10,158 steps, best validation loss
  2.9433) is complete on Drive. Run 2 (1e-4) never reached a checkpoint, so it does not exist;
  run 3 (3e-4) never started. **Run 1 becomes the final Flan-T5 model** (`flan-t5-base_lr3e-05`).
  It was not selected among learning rates; it is the only finished run.
- **Ablation learning rate = 3e-5** (run 1's), set in `ablations.learning_rate`.
- **Extra run `full_lr1e-4`:** the full model at 1 epoch with learning rate 1e-4. Together with
  `full` (3e-5, 1 epoch), it gives a minimal learning-rate comparison. **Limitation for the
  report:** 2 learning rates at a 1-epoch budget instead of the planned 3-value sweep at 3
  epochs. The final model's learning rate was never tuned at its own budget, and a 1-epoch
  comparison may not rank learning rates as a 3-epoch one would (a higher learning rate often
  helps more when there are fewer steps).

## Reduced plan (Kaggle, little time left), replaces the ablation setup above
The 1-epoch flan-t5-base ablations (task 3 setup, `full_lr1e-4` included) are not run. Plan:
1. **Final Flan-T5 = sweep run 1** (flan-t5-base, learning rate 3e-5, 3 epochs, best validation
   loss 2.9433), already trained. No more sweep runs (compute limit, logged above).
2. **Qwen2.5-0.5B + LoRA: 1 epoch** (was 3), in **fp16 mixed precision if numerically safe**.
   * The T4 has no native bf16. fp16 needs loss scaling: added to the training loop
     (`torch.amp.GradScaler`; off for fp32/bf16, where the Flan-T5 path is checked bit-identical).
     fp16 is refused for T5, whose activations overflow in fp16.
   * Safety check before training (`python -m src.fp16_check`): on 4 validation batches, the fp16
     loss must be finite and within 1% of the fp32 loss, and an fp16 backward pass with loss
     scaling must give finite gradients; else Qwen trains in fp32.
   * During training: the loss scale and the count of non-finite losses are logged; 20
     non-finite training losses in a row, or a non-finite validation loss, stop the run with
     exit code 3, and the notebook reruns it in fp32 (`..._fp32`). Skipped steps with
     non-finite *gradients* are normal for fp16 (the scaler lowers its scale) and are not errors.
   * Generation of a run uses the run's own precision (Qwen in fp16 if trained in fp16).
3. **Ablations on flan-t5-small**, 1 epoch, learning rate 3e-4 (the usual value for t5-small with
   AdamW, not tuned), fp32, 4 runs: `full`, `no_engine`, `no_concepts`, `raw_data`
   (`small-1ep_<name>`). Two at a time, one per T4. Evaluated on a **fixed random 3,000-row subset
   of the clean test split** (global seed; `--test-subset`), with paired bootstrap tests of each
   ablation against `small-1ep_full` (`--reference`).
4. **Decoding ablation** on the final Flan-T5, no training: greedy (as everywhere else), beam
   search with 4 beams, nucleus sampling (top-p 0.9, top-k off, temperature 1, seeded with the
   global seed), all at most 128 new tokens, on the same 3,000 rows, paired tests against greedy
   (`--decodings`, presets in `evaluation.decodings`).
5. **Final models** (Flan-T5 run 1, Qwen) on the full clean test split (12,561 rows) with the
   baselines and paired tests against them (as decided before).

**Limitations for the report:**
- The final Flan-T5's learning rate (3e-5) was not selected: it is the only finished sweep run.
- Flan-T5 (3 epochs) and Qwen (1 epoch) have different training budgets, so their comparison
  mixes model and budget (and learning rate, and fp16 for Qwen if used).
- The ablations use flan-t5-small, not the reported model, for 1 epoch at an untuned learning
  rate: they show the effect of each factor on a small model trained briefly; it may differ for
  flan-t5-base after 3 epochs.
- One seed per ablation: the paired tests cover the variation of the test rows, not of
  training (a second seed would show it; dropped). Differences close to zero are not interpreted.
- The ablations and the decoding comparison use 3,000 test rows, so their intervals are wider
  than on the full test split. Distinct-n is only compared within the same rows.
- Not run: drop vs truncate training data, a learning-rate comparison, decoding variants for Qwen.

**BERTScore of empty texts (found while testing the decoding ablation):** sampling can produce
an empty comment (the model ends at once). bert_score's own rule gives it a raw score of 0
("Empty candidate sentence detected; setting raw BERTscores to 0"), but its code path for empty
texts fails under transformers 5. `bertscore_f1` now applies that rule itself: raw 0, rescaled
like the others, (0 - b) / (1 - b) = -4.9 for roberta-large. Non-empty texts get exactly the
same scores as before (checked). **To decide:** -4.9 is far below the usual range (about -0.5 to
1), so a few empty comments pull the mean down a lot; it is the library's rule, but reporting the
number of empty comments next to BERTScore would make that visible.

**Kaggle notebook (`notebooks/kaggle_train.ipynb`):** one session runs a queue over the two T4s:
Qwen on one GPU, the small ablations on the other, then each evaluation as soon as its models are
finished (one evaluation at a time, since they share caches; only with enough session time left:
1 h, 1.5 h for the full test). Training stops by itself after 11 h with `last/` saved, so the
version ends normally and its output is kept; the next version, with that output attached as an
input, restores the runs (`src/kaggle_runs.py`) and resumes. Checked on CPU with flan-t5-small: a
run stopped by the time limit, restored from the "previous output" and resumed ends with the same
best/ as a run without interruption. The repository and data live in /tmp, so the output holds
only runs, results and logs. Also fixed: `precision: auto` used emulated bf16 on GPUs without native bf16
(torch's `is_bf16_supported()` says yes on a T4), now fp32 there.

**Estimated GPU time on a T4** (not measured; read `sec_per_step` in the logs early and correct):

| job | steps or rows | estimate |
|---|---|---:|
| Qwen, 1 epoch, fp16 (fp32) | 3,386 steps at about 1-1.5 s (2-3 s) + validation | 1.2-1.7 h (2.2-3.3 h) |
| 4 flan-t5-small runs, 1 epoch | 3,386 x 3 + 4,287 steps at about 0.4-0.7 s + validation | 1.7-2.8 h on one GPU |
| ablation evaluation | 4 models x 3,000 rows | 0.3-0.5 h |
| decoding evaluation | 3 decodings x 3,000 rows (beam search the slowest) | 0.4-0.6 h |
| final evaluation | 2 models x 12,561 rows + BERTScore + bootstrap | 1-1.5 h |

Kaggle counts session time, whichever number of GPUs is busy. With Qwen and the small runs side
by side, then the evaluations: one session of about 4.5-6 h, plus about 15 min of setup (clone,
install, data, tests, downloads), well inside the 30 h weekly quota.

## Hand labels of the factuality checker: rules and results
105 claims labelled (15 per kind, human and retrieval comments), exported to
`data/annotations/factuality_labels.csv` (ids and labels only); `results/checker_accuracy.md`.
The rebuilt sheet (`python -m src.annotations rebuild`) is identical to the labelled one.

**Labelling rules used:**
- A quality word (or sign) is **correct if the move is at least that bad** (for praise: at least
  that good). Understatements ("mistake" for a blunder) count as correct and are noted.
- **Not a claim:** words inside a hypothetical, a variation or a conditional, a question about
  another move, a negation ("not pinned"), or a statement about another named move (another
  moment of the game, or another game for retrieved comments). These say nothing checkable
  about the move played.
- **Fork and pin:** a description of the board before the move counts (the checker looks at
  both sides of the move).
- **Notation:** only checks that the move is legal in the 3 positions the checker considers (as
  the checker does); whether it is the move played, or annotations such as "+", is not judged.
- Unsure (2): left out.

**Results:** 35 of 103 decided labels are "not a claim" (34%): extraction is the main source of
error, not verification. On the 68 real claims the checker agrees 95.6% of the time.
- move_quality and notation: 0% extraction errors, 100% agreement (15/15 each).
- check: 60% extraction errors (9/15), real claims 6/6.
- mate: 43% (6/14), real claims 7/8; material: 50% (7/14), real claims 5/7.
- fork: 47% (7/15), 8/8; pin: 40% (6/15), 9/9.
- **When the checker says "correct" it is right 100% of the time (all kinds). When it says
  "incorrect" for check, mate and material, the claim was almost never a real false claim:**
  check 7/7 were not claims; mate 5 not a claim, 1 unsure, 1 in fact correct; material 4 not a
  claim, 1 unsure, 2 in fact correct. So for these kinds a "false claim" mostly measures
  extraction errors.
- Groups of "not a claim" (from the comment contexts): hypothetical / variation / conditional
  17; threats, plans, intentions or questions about another move 6; another move or another game
  (retrieval) 6; negation or avoided event 4; general opening knowledge ("can lead to discovered
  checks", "Legall's mate") 2.
- From the notes: the +/-1000 cap turns a mate-in-3 blunder into a "mistake" (cp loss 130), so
  "mistake"/"?!" were checked against the capped class (2 notes, understatements); "!!" is
  checked as "!" (best move, nothing brilliant); suggested alternatives ("f6 was better") are not
  checked; a "prevent mate" threat deeper than mate in 1 cannot be checked (unsure). The 3 real
  claims the checker got wrong (mate 1, material 2) are a mate further away than it checks and
  material won outside the 4-ply engine-line window.
- Limits: 15 claims per kind, so the rates are rough (0 errors in 15 still allows up to about
  20% at 95%). The sample is human and retrieval text: model comments may contain fewer
  hypotheticals, so their extraction error rate may differ.
- Which kinds go in the main factuality metric: decided after this review (next section).

## Reduced plan, final version (replaces the flan-t5-small ablations just above)
Same as the reduced plan above (final Flan-T5 = sweep run 1, no more sweep runs because of the
compute limit; Qwen 1 epoch in fp16 if safe, else fp32; decoding ablation; final models on the
full test split; everything in `notebooks/kaggle_train.ipynb`), except **the ablations run on
flan-t5-base**, the reported model:
- 1 epoch, learning rate 3e-5 (the final model's), fp32, on a **fixed training subset**: random
  training games (global seed) taken until their clean rows reach 15,000: 2,380 games, 15,001
  clean rows (937 steps). `full`, `no_engine`, `no_concepts` and `full_lr1e-4` train on exactly
  these rows (checked); `raw_data` on all raw rows of the same games, 18,827 rows (1,176 steps,
  26% more, as raw vs clean on the full data: 68,605 vs 54,191). **Decision:** games are sampled,
  not rows: 15,000 random rows touch 6,357 of the 8,484 training games, so "the raw rows of the
  same games" would have been 58,094 rows, almost the whole raw set (`data.subset_rows`).
- 5 runs (`base-1ep-15k_<name>`): full, no_engine, no_concepts, raw_data, and full_lr1e-4 (the
  full model at learning rate 1e-4: a minimal learning-rate comparison).
- Evaluated on the fixed random 3,000-row subset of the clean test split, paired bootstrap tests
  of each against `base-1ep-15k_full`.

**Limitations for the report** (replacing the flan-t5-small ones):
- The final Flan-T5's learning rate (3e-5) was not selected: the sweep was stopped by the compute
  limit after its first run. The only learning-rate evidence is full vs full_lr1e-4, at a 1-epoch,
  15,000-row budget: 2 values instead of a 3-value sweep at 3 epochs on all data.
- The ablations see 28% of the training rows for 1 epoch (937 steps vs 10,158 for the final
  model): each factor's effect is measured on a short training, and may differ after full
  training. Their learning rate was chosen for the full setup and reused (it can only favour
  the full model).
- raw_data trains on 26% more rows (same games, same epochs): the comparison mixes data quality
  and amount, as the plan decided (same epochs, not same steps).
- One seed per run: the paired tests cover the variation of the test rows, not of training.
- 3,000 test rows for the ablations and the decoding comparison: wider intervals than the full
  test split; distinct-n only compared within the same rows.
- Flan-T5 (3 epochs, all data) vs Qwen (1 epoch, all data): different budgets, learning rates
  and possibly precision.
- Not run: drop vs truncate training data, decoding variants for Qwen.

**Estimated GPU time on a T4** (not measured; read `sec_per_step` in the logs early, about 10
steps after each model loads, and correct; fp32 flan-t5-base assumed at 1.5-2.5 s/step, against
1.17 s/step measured on Colab in bf16):

| job | steps or rows | estimate |
|---|---|---:|
| Qwen, 1 epoch, fp16 (fp32) | 3,386 steps + validation | 1.2-1.7 h (2.2-3.3 h) |
| 5 flan-t5-base ablations, 1 epoch | 4 x 937 + 1,176 = 4,924 steps + validation | 2.9-4.2 h in all |
| ablation evaluation | 5 models x 3,000 rows | 0.6-0.9 h |
| decoding evaluation | 3 decodings x 3,000 rows | 0.4-0.6 h |
| final evaluation | 2 models x 12,561 rows | 1-1.5 h |

Kaggle counts session time: with both T4s busy (Qwen and the ablations side by side, then the
evaluations, one at a time, as soon as their models are ready) one session of about 4.5-7 h plus
about 15 min of setup, inside one 11-h session and the 30-h weekly quota. Disk: five
flan-t5-base best/ (about 1 GB each), the final run (1 GB) and two last/ while training (2.8 GB
each) are about 13 GB at the peak, under Kaggle's 20 GB for /kaggle/working.
- **Kaggle inputs as uploaded:** `chess-commentary-data` (Kaggle unpacked `colab_data.tar.gz`:
  `engine_features.parquet` at the top, the parquet files in sub-folders) and `chess-flan-t5-run1`
  (only the files of run 1's `best/`). The notebook searches the inputs instead of assuming paths:
  each of the 7 data files by name (and mode folder), linked into `data/processed/`; the final
  Flan-T5 as the folder whose `model.safetensors` has a T5 `config.json` with d_model 768
  (flan-t5-base), skipping the notebook's own outputs (its `runs/` hold flan-t5-base ablations
  too). It prints what it found. The upload has no run `config.json`, so the run settings are
  rebuilt from `training` with learning rate 3e-5 (what run 1 used: both input blocks, 256/128
  tokens, batch 16); the run's own config.json and val_metrics stay on Drive. Rehearsed locally
  on a copy of this layout (with the Hub flan-t5-base standing in for run 1): files found, the
  ablation output skipped, predictions generated and cached under `flan-t5-base_lr3e-05`.

## Factuality metric, empty comments, demo (after the hand-label review)

### Factuality metric (decision)
- **Main metric** (claim precision, false-claim rate, claim coverage): **move_quality and
  notation** claims only. Evidence (hand labels above): 0% extraction errors and 100% agreement
  on 15 + 15 claims.
- **check, mate, material: "claims verified true"** (`verified_true`, and `verified_<kind>` per
  kind): share of comments with at least one claim of these kinds that the checker verified as
  true. They are not counted as false claims. Evidence: when the checker says "correct" it was
  right 18/18 times on real claims of these kinds, but its "incorrect" verdicts on these kinds were almost never real false
  claims (51% of the labelled words were not claims: hypotheticals, variations, negations,
  another move).
- **fork and pin:** reported separately (precision and coverage), as planned. Their extraction
  error rate (43%) is also high, so their precision is a lower bound.
- **Small sample:** 15 claims per kind. "100%" on 15 claims is compatible with an error rate up
  to about 20% (95%, rule of three). The verified-only rule rests on 21 real claims and 22
  non-claims of these three kinds. The labelled text is human and retrieved comments, not model output: model comments
  may have fewer hypotheticals, so the verified-only rule may undercount their real false claims
  of these kinds. The rule is fixed now, before any model result on the test set.
- Effect on the baselines (rerun, `results/baselines.md`): BLEU, chrF, ROUGE-L, BERTScore
  unchanged. Human claim precision 65.2 -> 73.5%, false-claim rate 22.3 -> 11.4%, coverage
  47.9 -> 33.6%; retrieval 34.6 -> 36.7%, 34.3 -> 24.6%, 46.7 -> 35.3%; template 100% / 0%,
  coverage 66.9 -> 49.1%. Verified true: human 10.8%, template 27.5%, retrieval 5.8%.
- `results/checker_accuracy.md` now groups the kinds the same way (main / verified / separate).
- The sweep table (`src.sweep`) reads the same score functions: val-sample scores logged by runs
  trained before this change keep the old definition until rescored (`python -m src.sweep
  --rescore`).

### Empty generated comments
- BERTScore is **0** for an empty hypothesis (or reference) instead of the library's own value
  (and instead of a crash under transformers 5); non-empty pairs are scored as before.
- **`empty_rate`**: share of empty comments, reported for every system (0 for the baselines).
- My note in the hand labels that quoted a retrieved comment was paraphrased
  ("comment from another game (the tactic it describes is not on this board)"), so no dataset
  text is committed.

### Task 4: demo (`app.py`, `src/demo.py`, `Dockerfile`)
- One move at a time: FEN (or one of 5 example positions built for the demo, not taken from the
  dataset) + a SAN move. Errors for an empty or invalid FEN, an impossible position, a finished
  game, an illegal move (with the legal moves listed), an ambiguous or unreadable SAN.
- Same features as the dataset (`move_features`: Stockfish depth 14, clip +/-1000, 4-ply line);
  the model input is built by the same code as in training, from the run's own `config.json`
  (inputs on/off). Concepts are empty: the dataset concepts come from the human comment, which a
  new move does not have.
- Shows both boards, the comment, generation time (ms), Stockfish time, model name, parameters
  and size on disk, the features, the model input, and the checker's verdict per claim with how
  it is reported (main metric / counted only if verified true / separate).
- Model: a checkpoint folder (`--checkpoint`, `DEMO_CHECKPOINT` or the sidebar), else the template
  baseline (also used if the checkpoint fails to load). **CPU only**; `DEMO_DEVICE=cuda` for an
  NVIDIA GPU; `mps` is refused, so flan-t5-base and Qwen are never put on the Mac GPU. Tested
  locally with a tiny random T5 on the CPU and the template only (`tests/test_demo.py`, incl. a
  Streamlit AppTest run of the page).
- Docker: python:3.13-slim, Stockfish from Debian (a different version from the Stockfish 19 used
  for the dataset features, so a few evaluations may differ slightly), CPU PyTorch; the
  checkpoint is mounted, not copied into the image. **The image was not built here** (no Docker
  daemon running): the demo tests were run with the packages the image leaves out blocked, to
  check the app does not need them.

### Demo UI/UX revision
- Opens on the blunder example (2.Qg4??) already commented, so the page is never empty.
- Moves are chosen from a list of legal moves in SAN (pieces first, then castling and pawns,
  alphabetical; ★ marks Stockfish's best at depth 14, cached per position); typing SAN stays
  available in an expander. Choosing a move comments it.
- Two columns: the board (from the mover's side; Before with arrows for the move and Stockfish's
  best, After with the last move and a king in check highlighted) and the result card: the
  comment in large text with the claims coloured (green verified true, red false, grey "not
  counted" = a check, mate or material claim called false, which the metric does not count),
  badges (move class, cp loss, best move, check, capture), evaluation bars before/after from
  White's side (tanh(cp/400) scale), timings and model size; then one line per claim.
- Sidebar: the checkpoint is `--checkpoint`, else `DEMO_CHECKPOINT`, else `demo.checkpoint`
  (config) if that folder exists, else the template baseline; a toggle puts the template baseline's comment
  next to the model's for the same move.
- Theme accent set to green (`.streamlit/config.toml`, also copied into the Docker image) so red
  only means a false claim or a bad move. Checked by screenshots (light and dark theme, a black
  move, compare mode with a tiny random checkpoint) and by AppTest tests.

## Kaggle run 1 failed: Qwen out of memory on a T4 (fix)
`src.fp16_check` for Qwen ran out of GPU memory on a T4 (16 GB; "reserved by PyTorch but
unallocated"), and the notebook stopped on the failed check. The likely cause is the output
layer: 16 sequences x about 500 tokens x a 152k-word vocabulary is about 4.9 GB of logits in
fp32, before the softmax and its gradient.
- **Micro-batches with gradient accumulation** (`grad_accum_steps`): `batch_size` (16) stays the
  batch of one optimizer step. It is cut into micro-batches whose losses are weighted by their
  share of the step's target tokens, so the summed gradients equal those of one batch of 16
  (tested on tiny T5 and Qwen models: same loss and gradients up to float rounding). Steps per
  epoch, learning rate and schedule are unchanged; only the dropout masks and the float summation
  order differ. In a 10-step CPU run (flan-t5-small) 2 x 8 and 1 x 16 gave validation losses of
  4.578 and 4.579.
  - Qwen: 4 x 4 with **gradient checkpointing** (activations recomputed in the backward pass:
    less memory, about 30% slower, same gradients). Its fp32 fallback uses 2 x 8.
  - Flan-T5-base ablations (fp32): 2 x 8. Batch 16 would probably fit (about 4 GB of weights,
    gradients and Adam states plus a few GB of activations at 256/128 tokens), but this is not
    measured on a T4, and an out-of-memory error costs a session.
  - The final Flan-T5 (sweep run 1, Colab) was trained with 1 x 16; ablations are compared with
    one another, at 2 x 8 each.
  - `grad_accum_steps` is not one of the settings that must match on resume, so a run can be
    resumed with smaller micro-batches. The validation loss uses batches of 2 micro-batches (the
    token-weighted mean does not depend on it); generation batches are unchanged.
- The fp16 check uses the training micro-batch and gradient checkpointing, and moves one batch to
  the GPU at a time.
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` is set in the notebook and by the job queue
  for every job.
- **Failures never stop the notebook:**
  - A failed fp16 check (any exit code other than 0 or 3) is logged in `logs/fp16_check.log`,
    and Qwen trains in fp32.
  - An evaluation waits for its training jobs to *end* (`Job.after`), not to succeed. The
    ablation evaluation then uses the runs that finished (`ablations_partial` if some failed). The
    final evaluation uses the final Flan-T5 alone if Qwen failed (`test_results_flan`).
  - The full reports are made in a later session, from cached predictions.

## Kaggle version 5: results (all jobs finished)
Outputs in `results/kaggle_v5/`: reports (`*.md|json`), `runs.md` (validation sample of each
run), `logs/`. The prediction caches (`predictions/`, `predictions_subset3000/`) are kept locally
only (git-ignored: model outputs and retrieved comments are dataset-derived text). They were not
missing from the Kaggle output: the CLI download (`kaggle kernels output`) has every file; only
Kaggle's web viewer showed the folders as empty. The whole session took about 5 h on 2 x T4.

- **Qwen trained in fp32.** The fp16 check found the fp16 losses within 0.04% of fp32 but
  non-finite *scaled* gradients, and said "not safe". With GradScaler's initial scale (65,536)
  an inf on the first step is normal: the scaler skips the step and lowers the scale. The check
  was too strict, so fp16 was probably safe. This changes the run time only, not the results.

**Final test (drop-mode clean test, 12,561 rows; point estimates, CIs in `test_results.md`):**

| system | chrF | BERTScore | claim precision | false-claim rate | coverage | verified true | distinct-2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| human | - | - | 73.5 | 11.4 | 33.6 | 10.8 | 78.1 |
| template | 5.7 | 18.5 | 100.0 | 0.0 | 49.1 | 27.5 | 20.7 |
| retrieval | 15.3 | 8.1 | 36.7 | 24.6 | 35.2 | 5.8 | 75.4 |
| Flan-T5-base (run 1, greedy) | 11.6 | 9.1 | 83.3 | 7.9 | 43.2 | 22.5 | 6.9 |
| Qwen2.5-0.5B + LoRA (1 epoch, fp32) | 15.7 | 14.8 | 43.3 | 29.1 | 47.6 | 12.3 | 20.9 |

- Flan-T5 is the most factual model: a lower false-claim rate than human comments (7.9 vs
  11.4%), but it repeats itself (distinct-2 6.9% against 78% for humans).
- Qwen is closer to the references (best chrF and BERTScore of the models) but makes false
  claims as often as retrieval (29.1%). Its budget differs from Flan-T5's (1 epoch vs 3, LoRA).

**Ablations (flan-t5-base, 1 epoch, 15k-row game subset; 3,000 test rows; paired against `full`):**

| run | val loss | chrF | claim precision | false-claim rate | coverage | distinct-2 |
|---|---:|---:|---:|---:|---:|---:|
| full | 3.299 | 10.7 | 95.2 | 1.3 | 22.6 | 8.2 |
| no_engine | 3.315 | 11.6 (+1.0) | 81.9 (-13.3) | 3.8 (+2.5) | 17.4 | 4.5 |
| no_concepts | 3.355 | 10.0 (-0.7) | 96.5 (+1.4, p=0.09) | 0.7 (-0.6) | 17.3 | 6.7 |
| raw_data | 3.280 | 9.5 (-1.1) | 93.3 (-1.9, p=0.08) | 1.2 (-0.1, p=0.60) | 13.6 | 7.5 |
| full_lr1e-4 | 3.119 | 11.3 (+0.7) | 62.6 (-32.5) | 22.1 (+20.8) | 53.9 | 4.8 |

Differences in brackets: against `full`, p < 0.01 unless given.
- **The engine features carry the factuality:** without them claim precision drops by 13 points
  and the false-claim rate triples, while chrF goes *up*. The n-gram metrics do not see factuality.
- **Raw data:** no change in factuality, lower coverage and chrF.

**Decoding (final Flan-T5, the same 3,000 rows, paired against greedy):**
- greedy: false-claim rate 8.6%, distinct-2 6.7%, chrF 11.6.
- beam4: false-claim rate 24.5%, distinct-2 7.9%. Longer comments with more claims, and
  barely more diverse.
- top_p0.9: false-claim rate 19.5%, distinct-2 68.7%, chrF 15.6. Diverse but much less factual.
- So neither gives both diversity and factuality. Run B tries repetition controls on greedy and
  beam search (next section).

### Concept leakage
The `concepts` input are labels that an LLM derived from the reference comment itself (the
dataset's annotation). At test time they describe the very comment the model must produce, so
they act as **oracle input**: a model given them is told part of the answer. A real user has no
such labels (the demo leaves them empty). **The realistic setting is the `no_concepts`
ablation.** There, factuality is unchanged: claim precision 96.5 vs 95.2 (p=0.09), and a false-claim rate of
0.7 vs 1.3% (slightly lower). What drops is coverage (-5.2 points: fewer claims) and
chrF (-0.7). So the factuality results do not depend on the leak; the reference-overlap scores
of models with concepts are optimistic. The final Flan-T5 and Qwen use concepts: their chrF,
BLEU and BERTScore are upper bounds for the realistic setting, and their factuality is expected
to hold (from the ablation; not measured on the final models).

### Learning rate
`full_lr1e-4` has the **lower validation loss** (3.119 vs 3.299 at 3e-5) but **far more false
claims** (22.1 vs 1.3%, +20.8 points, CI [+19.4, +22.5]). Its claim precision is 62.6 vs 95.2, and it writes more and longer claims
(coverage 53.9 vs 22.6, length 20.4 vs 12.6 words). Choosing the learning rate by validation
loss would have picked the less factual model: validation loss (fit to human style) is not a
proxy for factuality. The 3e-5 choice of the final model (chosen by validation loss in the
sweep, before this was known) happens to be the factual one; this is one short-training
comparison (1 epoch, one seed).

## Run B (prepared): repetition controls and the decoding of the final Flan-T5
- Decodings on the same 3,000 rows, paired against greedy (reused from the v5 cache):
  `greedy_nr3` (no_repeat_ngram_size 3), `greedy_nr3_rp1.2` (+ repetition_penalty 1.2),
  `beam4_nr3` (4 beams + no_repeat_ngram_size 3).
- **Choice rule, fixed before the results** (`src/decoding_choice.py`,
  `evaluation.decoding_choice`): among these, those whose distinct-2 is at least 3 x greedy's;
  of those, the lowest false-claim rate; if none qualifies, greedy. Point estimates on the
  3,000 rows. top_p0.9 is not a candidate (already measured: false-claim rate 19.5%).
- The chosen decoding is then run on the full test split (`test_results_best_decoding`), with its
  predictions saved; if greedy is chosen nothing is rerun (greedy's full-test predictions are in
  the v5 cache).
- Notebook: `RUN_B = True` (no training, no runs restored, finished reports skipped).

## Run B: results (`results/kaggle_b/`)
- Kaggle run B finished (both jobs exit 0). Downloaded with the kaggle CLI: `runs.md` (empty:
  no training), `results/`, `logs/`. Files byte-identical to version 5 (restored on Kaggle) are
  not copied again; the predictions are git-ignored as before.
- **Decoding comparison, 3,000-row subset** (`decoding_b_subset3000.md`, paired against greedy):

  | decoding | false-claim rate | vs greedy (paired) | distinct-2 | x greedy | qualifies |
  |---|---:|---|---:|---:|---|
  | greedy | 8.6 | reference | 6.7 | 1.0 | no |
  | greedy_nr3 | 9.1 | +0.5 [+0.2, +0.9], p=0.006 | 12.8 | 1.9 | no |
  | greedy_nr3_rp1.2 | 11.0 | +2.5 [+1.8, +3.2], p<0.001 | 12.7 | 1.9 | no |
  | beam4_nr3 | 25.3 | +16.8 [+14.9, +18.6], p<0.001 | 20.6 | 3.05 | yes |

  The floor is 3 x 6.74 = 20.2; beam4_nr3 (20.6) is the only variant above it, so **the rule
  chose beam4_nr3** (`decoding_choice.json`). It passes by a small margin and is by far the
  least factual of the four.
- **Full test split, beam4_nr3 vs greedy** (12,561 rows). The paired test is
  `beam4_nr3_vs_greedy.md`, recomputed on CPU from the cached predictions
  (`python -m src.compare_cached`): same scoring code and seed, no generation. Greedy's numbers
  there are identical to version 5's.

  | metric | greedy | beam4_nr3 | difference [95% CI] |
  |---|---:|---:|---|
  | claim precision | 83.3 | 62.8 | -20.6 [-21.8, -19.4] |
  | false-claim rate | 7.9 | 25.7 | +17.8 [+17.0, +18.6] |
  | claim coverage | 43.2 | 60.7 | +17.5 [+16.5, +18.7] |
  | verified true | 22.5 | 15.4 | -7.0 [-7.6, -6.4] |
  | distinct-2 | 6.9 | 21.0 | +14.1 [+13.5, +14.8] |
  | length (words) | 18.9 | 11.3 | -7.5 [-7.8, -7.3] |
  | chrF | 11.6 | 11.1 | -0.5 [-0.6, -0.4] |
  | BERTScore | 9.1 | 16.2 | +7.1 [+6.8, +7.4] |
  | BLEU | 0.8 | 2.0 | +1.3 [+1.1, +1.4] |

  All p < 0.001 except copy rate (0.0 for both).
- **Reading:**
  - The false claims are move-quality judgements: move-quality precision falls from 81.4 to 43.4
    while notation precision stays at 96.
  - Beam search makes shorter comments that state a judgement more often (coverage +17.5) and get
    it wrong more often. This is worst in the opening: false-claim rate 33.8% for moves <= 10,
    against 3.8% for greedy.
  - The comments are more varied (distinct-2 x3) and closer to the human ones by BERTScore,
    BLEU and ROUGE-L, but chrF is slightly lower.
  - greedy_nr3 almost doubles distinct-2 for +0.5 points of false-claim rate, but it is below
    the 3x floor.
- First applied as the rule said: beam4_nr3 as the demo default and for the error sample.
  Reverted by the decision below.

### Decision: greedy stays the primary system; the rule's outcome is a finding
- **The rule.** It was fixed before run B: among the decodings whose distinct-2 is at least
  3 x greedy's, take the lowest false-claim rate; if none qualifies, keep greedy.
- **Its outcome.**
  - Only beam4_nr3 qualifies, and only just: 20.6 against a floor of 20.2.
  - So the rule never compared factuality: it had one candidate.
  - On the full test split, beam4_nr3 has 17.8 more points of false-claim rate than greedy
    (25.7 vs 7.9) and 20.6 fewer points of claim precision.
- **Why greedy stays primary.**
  - The main test results were greedy before the rule existed. The rule chose a decoding for an
    extra run; it was never meant to replace the main system.
  - The project's measure is factuality. A system whose false-claim rate is three times higher
    than greedy's, and higher than the human comments' (11.4), is not the one to report as the
    model.
  - The rule's outcome is reported honestly as a finding: **no decoding tested gets more varied
    comments without a factuality cost.**
    - greedy_nr3: distinct-2 x1.9 for +0.5 points of false-claim rate;
    - greedy_nr3_rp1.2: x1.9 for +2.5 points;
    - beam4_nr3: x3.05 for +16.8 points (subset) and +17.8 (full test);
    - top_p0.9 (version 5): +11 points.
  - The report gives the table of all decodings and the full-test paired test of beam4_nr3 vs
    greedy (`results/kaggle_b/beam4_nr3_vs_greedy.md`).
- **The demo uses greedy_nr3** (`demo.decoding`).
  - Greedy's repetition loops make comments hard to read.
  - no_repeat_ngram_size 3 removes the loops for +0.5 points of false-claim rate on the subset
    (paired: [+0.2, +0.9]).
  - It is a display choice, not the reported system. The page shows the decoding (sidebar and
    under each comment), and the README says so.
- **The error analysis stays on greedy**, the reported system: the sample was rebuilt from the
  version 5 predictions (`--force`; it had no labels).

## Error analysis tool (`src/error_analysis.py`, `tools/error_app.py`)
- **Sample: 120 test rows of the final Flan-T5.**
  - 60 random rows, drawn first with the global seed. They don't depend on the model, so any
    decoding gets the same random rows.
  - 60 rows among the others where the checker finds at least one false move-quality or
    notation claim (the false-claim rate's definition): 989 of 12,561 greedy comments.
  - The 120 rows are shuffled, so the half is not visible from the order; the checker's colours
    still show it.
  - Built from greedy (version 5 predictions), the reported system. It was briefly rebuilt from
    beam4_nr3 after run B, then rebuilt from greedy again (run B decision), before any label:
    labels belong to the comments they were given for.
- **Shown:**
  - both boards, from the mover's side;
  - the engine data (move class, cp loss, best move, engine line, material, forks, pins);
  - the Flan-T5 comment with the checker's verdicts coloured, as in the demo;
  - the human comment;
  - Qwen's comment on the same row (compared, not labelled).
- **Labels:**
  - one primary category from a fixed list of 9, defined in `CATEGORIES` and shown in the tool;
  - an optional secondary category and a note.
  - Every change is saved at once and only the label columns change (same sheet functions as the
    factuality labels: byte-identical round trip). The tool starts at row 1.
- **Files:** the sheet (`data/annotations/error_sample.csv`) is git-ignored. The labels file
  (`error_labels.csv`: ids, sample half, system names, labels) is committed. `rebuild` gives the
  sheet back byte for byte from the labels file and the cached predictions (tested). Notes must
  not quote the comments.
- **Summary** (`results/error_analysis.md`, `results/figures/error_categories.png`):
  - counts and % per primary category: overall, by sample half, by engine move class, and
    opening (move <= 10) vs later;
  - the secondary categories;
  - 2 example ids per category.
  - The random half is the unbiased estimate; the flagged half over-represents the errors the
    checker can see.
- The display helpers shared with the factuality tool are in `src/board_view.py`
  (`tools/label_app.py` keeps its own copy, unchanged).

## Online demo: Hugging Face model repo and Docker Space

- **Model repo:** `chMoGia/chess-commentary-flan-t5-base` (public, so the Space needs no token):
  the final Flan-T5 `best/` folder (weights, config, tokenizer) and `space/MODEL_CARD.md` as its
  README. The local copy was checked to be the final checkpoint: it regenerates the first 3 test
  comments of the cached greedy predictions exactly (CPU).
- **Hub fallback:** `demo.hub_model_id` in the config; app.py uses it when the
  `demo.checkpoint` folder is missing. `load_commenter` accepts a Hub id ("user/repo", not an
  existing path) and downloads only `*.json` and `*.safetensors`. The Hub repo has no run
  config.json, so the inputs come from `training.inputs` (engine features and concepts, as the
  final run). Decoding unchanged: `demo.decoding: greedy_nr3`.
- **`DEMO_CHECKPOINT=template`** forces the template baseline; the demo tests set it, so they
  never download or load the real model.
- **Space:** `chMoGia/chess-commentary`, Docker SDK, port 7860, `space/Dockerfile`:
  `python:3.13-slim-trixie` (pinned, so the Debian Stockfish version is fixed), Stockfish from
  apt = **Stockfish 17.1** (package 17-1), not 19 (the dataset's features): a few evaluations and move classes
  can differ from the report; said in the Space README. CPU-only torch. Runs as user 1000
  (Spaces requirement); the model is downloaded at build time. `space/stage.sh` copies the demo
  code (app.py, src/, configs/, .streamlit/, requirements.txt) and the Space files into
  `build/hf-space/` (git-ignored), which is uploaded with `hf upload --type space`.
- Tokens: `hf auth login` in the user's own terminal; nothing stored in the repo.

### Hosting: Streamlit Community Cloud instead of a Hugging Face Space

- **Model repo uploaded** (`chMoGia/chess-commentary-flan-t5-base`, public; weights size checked
  on the Hub). **Space refused:** Hugging Face answered 402, Docker and Gradio Spaces on free CPU
  now need a PRO subscription. Decision: no paid plan; host on Streamlit Community Cloud from the
  GitHub repo, model still from the Hub (`demo.hub_model_id`). The `space/` Docker files stay for
  Docker users.
- **`packages.txt`:** `stockfish` from apt. Debian installs it in `/usr/games`, which is not on
  PATH there, so `stockfish_path` falls back to `/usr/games/stockfish` when the configured binary
  is not found. The sidebar shows the engine's own name and version, since it is not 19.
- **CPU-only torch in `requirements.txt`:** a direct link to the PyTorch CPU wheel (2.15.0+cpu,
  cp313, manylinux x86-64; 210 MB instead of the CUDA build and its libraries), with environment
  markers so that it applies only on Linux x86-64 with Python 3.13; elsewhere (Mac) plain
  `torch==2.15.0`. A direct URL, not `--extra-index-url`, so the other pinned packages keep
  coming from PyPI whatever the installer (pip or uv). The Colab/Kaggle notebooks and the
  Dockerfiles now skip both torch lines (`^torch( @|==)`), so a GPU notebook never gets the CPU
  wheel. Tested.
- The model is loaded once per process (`st.cache_resource` on `commenter(path)`), on the CPU.
  If the free tier runs out of memory, the fallback is dynamic int8 quantization on CPU (not done).

### Final checks before merging into main

- README restructured to the brief's sections (overview, installation, dataset, model
  architecture and tuning, training, evaluation with metrics and why, results and ablation tables
  from `results/kaggle_v5/`, demo, Docker, project structure, limitations, future work,
  references). Numbers copied from the result files the report cites, none new.
- Root Dockerfile: `docker build -t chess-commentary-demo .` builds (Docker 29.1, arm64; image
  603 MB compressed). The container serves the Streamlit health endpoint, finds Debian's
  Stockfish (UCI id "Stockfish 17.1") and comments an example move with the template
  (`DEMO_CHECKPOINT=template`; the Hub model was not downloaded in this check).

## Negation in the checker (measured), docstrings, report compiled locally

- **Negation:** `python -m src.negation_check` -> `results/negation_check.md` (counts only). The
  checker scores move-quality words without looking at a negation before them. Negated = not,
  no, never, hardly or n't at most two words before the quality word; longer gaps ("not sure if
  it was a mistake") are hedges and are not counted.
  - Human comments: 30 of 12,561 have a scored negated quality claim (15 scored true, 15 false).
    False-claim rate 11.37% as reported, 11.27% without these claims.
  - Flan-T5 greedy: 111 comments contain a negated quality phrase, all the self-contradiction
    "X is a good move, but it is not a good move". The checker scores only the first occurrence
    of each label, the un-negated one, so no scored claim is negated (false-claim rate 7.87%,
    unchanged).
  - Validation labels: none of the 15 hand-labelled move-quality claims is negated.
  - Effect: below 0.1 point on the human false-claim rate, none on Flan-T5's. Reported numbers
    unchanged; one sentence added to the report's Limitations (claim extraction) and the README.
- **Docstrings:** added to the 67 functions and classes of src/, tools/ and app.py that had none
  (docstring lines only, no code change).
- **Report compiled locally** with tectonic 0.17 (`tectonic -X compile report/main.tex`). Checked
  against the Overleaf PDF of 83bb7d0: tectonic also ends the Conclusion on page 10 for that
  version. The first negation text pushed the Conclusion to page 11; shortened to one sentence,
  it ends on page 10 again (13 pages with references and appendix, no overfull box). `report.pdf`
  replaced with this compile.
