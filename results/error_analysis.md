# Error analysis of the final Flan-T5

**Read the headline percentages from the random half (60 comments drawn uniformly from the test split), with their Wilson 95% intervals.** The flagged half was drawn among comments with a false claim, so tables over all labelled comments overstate those errors.

System: `flan-t5-base_lr3e-05`. Labelled: 120 of 120 sampled test comments (half flagged by the checker: at least one false move-quality or notation claim; half random). One primary category per comment (hand label, `tools/error_app.py`); ids and labels in `data/annotations/error_labels.csv`. Percentages of the labelled comments.

The random half estimates how often each category occurs among all test comments; the flagged half over-represents the errors the checker can see.

## Primary category, all labelled comments

| category | n | % |
|---|---:|---:|
| correct_and_useful | 6 | 5.0 |
| repetition_loop | 59 | 49.2 |
| generic_no_content | 4 | 3.3 |
| recites_engine | 0 | 0.0 |
| invented_tactic | 10 | 8.3 |
| wrong_move_judgement | 16 | 13.3 |
| wrong_piece_square_or_side | 10 | 8.3 |
| misses_main_point | 4 | 3.3 |
| other | 11 | 9.2 |

![Error categories](figures/error_categories.png)

## By sample half

Random half: count (% [Wilson 95% CI]).

| category | flagged (n=60) | random (n=60), % [95% CI] |
|---|---:|---:|
| correct_and_useful | 3 (5%) | 3 (5% [2, 14]) |
| repetition_loop | 22 (37%) | 37 (62% [49, 73]) |
| generic_no_content | 0 (0%) | 4 (7% [3, 16]) |
| recites_engine | 0 (0%) | 0 (0% [0, 6]) |
| invented_tactic | 6 (10%) | 4 (7% [3, 16]) |
| wrong_move_judgement | 15 (25%) | 1 (2% [0, 9]) |
| wrong_piece_square_or_side | 5 (8%) | 5 (8% [4, 18]) |
| misses_main_point | 1 (2%) | 3 (5% [2, 14]) |
| other | 8 (13%) | 3 (5% [2, 14]) |

## Primary or secondary, random half only

Comments of the random half (n=60) where the category is the primary or the secondary label (a comment can count for two categories).

| category | n | % | 95% CI (Wilson) |
|---|---:|---:|---:|
| correct_and_useful | 3 | 5.0 | [1.7, 13.7] |
| repetition_loop | 38 | 63.3 | [50.7, 74.4] |
| generic_no_content | 4 | 6.7 | [2.6, 15.9] |
| recites_engine | 0 | 0.0 | [0.0, 6.0] |
| invented_tactic | 4 | 6.7 | [2.6, 15.9] |
| wrong_move_judgement | 2 | 3.3 | [0.9, 11.4] |
| wrong_piece_square_or_side | 7 | 11.7 | [5.8, 22.2] |
| misses_main_point | 27 | 45.0 | [33.1, 57.5] |
| other | 6 | 10.0 | [4.7, 20.1] |

## By move class (engine)

| category | best (n=28) | blunder (n=7) | good (n=17) | inaccuracy (n=31) | mistake (n=37) |
|---|---:|---:|---:|---:|---:|
| correct_and_useful | 3 (11%) | 0 (0%) | 0 (0%) | 2 (6%) | 1 (3%) |
| repetition_loop | 18 (64%) | 3 (43%) | 11 (65%) | 13 (42%) | 14 (38%) |
| generic_no_content | 3 (11%) | 0 (0%) | 1 (6%) | 0 (0%) | 0 (0%) |
| recites_engine | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) |
| invented_tactic | 0 (0%) | 0 (0%) | 2 (12%) | 3 (10%) | 5 (14%) |
| wrong_move_judgement | 0 (0%) | 3 (43%) | 0 (0%) | 7 (23%) | 6 (16%) |
| wrong_piece_square_or_side | 1 (4%) | 1 (14%) | 2 (12%) | 1 (3%) | 5 (14%) |
| misses_main_point | 1 (4%) | 0 (0%) | 1 (6%) | 1 (3%) | 1 (3%) |
| other | 2 (7%) | 0 (0%) | 0 (0%) | 4 (13%) | 5 (14%) |

## Opening vs later

| category | later (move > 10) (n=97) | opening (move <= 10) (n=23) |
|---|---:|---:|
| correct_and_useful | 6 (6%) | 0 (0%) |
| repetition_loop | 48 (49%) | 11 (48%) |
| generic_no_content | 4 (4%) | 0 (0%) |
| recites_engine | 0 (0%) | 0 (0%) |
| invented_tactic | 10 (10%) | 0 (0%) |
| wrong_move_judgement | 11 (11%) | 5 (22%) |
| wrong_piece_square_or_side | 10 (10%) | 0 (0%) |
| misses_main_point | 4 (4%) | 0 (0%) |
| other | 4 (4%) | 7 (30%) |

## Primary category x move class (counts)

| category | best (n=28) | good (n=17) | inaccuracy (n=31) | mistake (n=37) | blunder (n=7) | total |
|---|---:|---:|---:|---:|---:|---:|
| correct_and_useful | 3 | 0 | 2 | 1 | 0 | 6 |
| repetition_loop | 18 | 11 | 13 | 14 | 3 | 59 |
| generic_no_content | 3 | 1 | 0 | 0 | 0 | 4 |
| recites_engine | 0 | 0 | 0 | 0 | 0 | 0 |
| invented_tactic | 0 | 2 | 3 | 5 | 0 | 10 |
| wrong_move_judgement | 0 | 0 | 7 | 6 | 3 | 16 |
| wrong_piece_square_or_side | 1 | 2 | 1 | 5 | 1 | 10 |
| misses_main_point | 1 | 1 | 1 | 1 | 0 | 4 |
| other | 2 | 0 | 4 | 5 | 0 | 11 |

## Secondary category (optional label)

| category | n |
|---|---:|
| correct_and_useful | 0 |
| repetition_loop | 5 |
| generic_no_content | 0 |
| recites_engine | 0 |
| invented_tactic | 2 |
| wrong_move_judgement | 27 |
| wrong_piece_square_or_side | 5 |
| misses_main_point | 35 |
| other | 5 |

## From the notes

Free-text notes of the labeller (114 of 120 labelled comments have one), searched case-insensitively. Counts only: no comment text.

| note contains | notes | % of notes |
|---|---:|---:|
| self-contradiction or incoherent | 11 | 9.6 |
| - self-contradiction | 9 | 7.9 |
| - incoherent | 2 | 1.8 |
| engine best (the comment names the engine's best move) | 31 | 27.2 |

## Wrong move judgement on a bad move, comment starting with "!"

Labelled comments with `wrong_move_judgement` as primary or secondary category, on a move the engine classes as an inaccuracy, mistake or blunder, whose comment starts with "!" (praise for a bad move), by sample half.

| move class | flagged: primary | flagged: secondary | flagged: either | random: primary | random: secondary | random: either |
|---|---:|---:|---:|---:|---:|---:|
| inaccuracy | 5 | 13 | 18 | 1 | 1 | 2 |
| mistake | 6 | 8 | 14 | 0 | 0 | 0 |
| blunder | 3 | 0 | 3 | 0 | 0 | 0 |
| total | 14 | 21 | 35 | 1 | 1 | 2 |

## Example rows (game_id / move_number / mover)

- correct_and_useful: game_20866 / 15 / black; game_13237 / 32 / white
- repetition_loop: game_1936 / 44 / black; game_7236 / 24 / white
- generic_no_content: game_60120 / 16 / white; game_52589 / 22 / white
- recites_engine: -
- invented_tactic: game_64131 / 25 / black; game_37115 / 23 / black
- wrong_move_judgement: game_36625 / 5 / black; game_6755 / 22 / black
- wrong_piece_square_or_side: game_56487 / 27 / white; game_26721 / 21 / white
- misses_main_point: game_45429 / 13 / white; game_56232 / 63 / black
- other: game_17880 / 9 / black; game_49694 / 5 / white

## Categories

- `correct_and_useful`: true, and says something worth saying about this move
- `repetition_loop`: repeats words or phrases (a degenerate loop)
- `generic_no_content`: true but empty: fits almost any move ("a good move", "develops")
- `recites_engine`: restates the engine data (eval, best move) without explaining it
- `invented_tactic`: describes a tactic, threat or plan that is not on the board
- `wrong_move_judgement`: praises a bad move or criticises a good one
- `wrong_piece_square_or_side`: wrong piece, square, move or colour (e.g. White for Black)
- `misses_main_point`: true but misses what matters (a blunder, a mate, a hanging piece)
- `other`: another problem (say which in the note)
