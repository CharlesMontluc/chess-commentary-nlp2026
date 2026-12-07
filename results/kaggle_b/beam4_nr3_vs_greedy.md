# Results

Test set: drop-mode clean test, 12,561 rows. Values: point estimate [95% bootstrap CI]. 0-1 metrics shown as %.

## Main results (all test rows)

| system | bleu | chrf | rouge_l | bertscore | claim_precision | false_claim_rate | claim_coverage | verified_true | copy_rate | length | empty_rate | distinct_1 | distinct_2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| human | - | - | - | - | 73.5 [72.4, 74.6] | 11.4 [10.8, 11.9] | 33.6 [32.7, 34.4] | 10.8 [10.3, 11.4] | 0.0 [0.0, 0.0] | 16.4 [16.3, 16.6] | 0.0 [0.0, 0.0] | 28.6 [28.3, 29.0] | 78.1 [77.6, 78.4] |
| flan-t5-base_lr3e-05[beam4_nr3] | 2.0 [1.9, 2.1] | 11.1 [11.0, 11.3] | 12.4 [12.2, 12.5] | 16.2 [15.9, 16.4] | 62.8 [62.0, 63.6] | 25.7 [25.0, 26.3] | 60.7 [59.9, 61.5] | 15.4 [14.8, 16.0] | 0.0 [0.0, 0.1] | 11.3 [11.2, 11.5] | 0.0 [0.0, 0.0] | 9.0 [8.7, 9.2] | 21.0 [20.3, 21.4] |
| flan-t5-base_lr3e-05 | 0.8 [0.7, 0.8] | 11.6 [11.5, 11.7] | 9.5 [9.3, 9.6] | 9.1 [8.8, 9.3] | 83.3 [82.4, 84.3] | 7.9 [7.4, 8.3] | 43.2 [42.3, 44.1] | 22.5 [21.7, 23.1] | 0.0 [0.0, 0.0] | 18.9 [18.6, 19.1] | 0.0 [0.0, 0.0] | 3.1 [2.9, 3.2] | 6.9 [6.4, 7.1] |

## Breakdown: chrf

| system | all (n=12,561) | seen (n=762) | unseen (n=11,799) | move<=10 (n=3,363) | move>10 (n=9,198) |
|---|---:|---:|---:|---:|---:|
| flan-t5-base_lr3e-05[beam4_nr3] | 11.1 [11.0, 11.3] | 12.3 [11.9, 12.8] | 11.1 [11.0, 11.2] | 12.6 [12.4, 12.8] | 10.6 [10.5, 10.7] |
| flan-t5-base_lr3e-05 | 11.6 [11.5, 11.7] | 12.4 [12.1, 12.8] | 11.6 [11.5, 11.7] | 11.9 [11.7, 12.1] | 11.5 [11.4, 11.6] |

## Breakdown: bertscore

| system | all (n=12,561) | seen (n=762) | unseen (n=11,799) | move<=10 (n=3,363) | move>10 (n=9,198) |
|---|---:|---:|---:|---:|---:|
| flan-t5-base_lr3e-05[beam4_nr3] | 16.2 [15.9, 16.4] | 18.6 [17.8, 19.6] | 16.0 [15.8, 16.2] | 16.1 [15.6, 16.5] | 16.2 [15.9, 16.5] |
| flan-t5-base_lr3e-05 | 9.1 [8.8, 9.3] | 10.8 [9.9, 11.7] | 9.0 [8.7, 9.2] | 10.7 [10.3, 11.2] | 8.5 [8.2, 8.7] |

## Breakdown: claim_precision

| system | all (n=12,561) | seen (n=762) | unseen (n=11,799) | move<=10 (n=3,363) | move>10 (n=9,198) |
|---|---:|---:|---:|---:|---:|
| human | 73.5 [72.4, 74.6] | 81.0 [76.4, 85.8] | 73.2 [72.1, 74.4] | 75.4 [73.2, 77.5] | 73.1 [71.8, 74.3] |
| flan-t5-base_lr3e-05[beam4_nr3] | 62.8 [62.0, 63.6] | 62.4 [58.2, 66.8] | 62.8 [61.8, 63.7] | 51.1 [49.7, 52.5] | 67.8 [66.7, 68.8] |
| flan-t5-base_lr3e-05 | 83.3 [82.4, 84.3] | 88.9 [82.6, 94.4] | 83.2 [82.3, 84.2] | 81.0 [78.0, 83.8] | 83.7 [82.7, 84.6] |

## Breakdown: false_claim_rate

| system | all (n=12,561) | seen (n=762) | unseen (n=11,799) | move<=10 (n=3,363) | move>10 (n=9,198) |
|---|---:|---:|---:|---:|---:|
| human | 11.4 [10.8, 11.9] | 6.0 [4.3, 7.7] | 11.7 [11.1, 12.3] | 9.2 [8.2, 10.1] | 12.2 [11.6, 12.8] |
| flan-t5-base_lr3e-05[beam4_nr3] | 25.7 [25.0, 26.3] | 14.3 [11.8, 16.7] | 26.4 [25.5, 27.2] | 33.8 [32.3, 35.4] | 22.7 [21.8, 23.5] |
| flan-t5-base_lr3e-05 | 7.9 [7.4, 8.3] | 1.4 [0.7, 2.4] | 8.3 [7.8, 8.8] | 3.8 [3.2, 4.5] | 9.3 [8.8, 9.9] |

## Main factuality kinds: precision (% of claims correct) and coverage (% of comments with such a claim)

| system | precision_move_quality | coverage_move_quality | precision_notation | coverage_notation |
|---|---:|---:|---:|---:|
| human | 57.0 [54.1, 59.9] | 8.9 [8.4, 9.4] | 76.3 [75.1, 77.5] | 28.5 [27.7, 29.3] |
| flan-t5-base_lr3e-05[beam4_nr3] | 43.4 [42.5, 44.3] | 38.4 [37.6, 39.2] | 96.2 [94.4, 97.8] | 34.5 [33.7, 35.3] |
| flan-t5-base_lr3e-05 | 81.4 [80.4, 82.5] | 41.1 [40.3, 42.0] | 95.6 [93.9, 97.0] | 6.1 [5.7, 6.6] |

## Claims verified true (% of comments with at least one claim of the kind the checker verified as true)

| system | verified_check | verified_mate | verified_material | verified_true |
|---|---:|---:|---:|---:|
| human | 1.4 [1.2, 1.6] | 6.1 [5.6, 6.4] | 3.7 [3.4, 4.0] | 10.8 [10.3, 11.4] |
| flan-t5-base_lr3e-05[beam4_nr3] | 1.5 [1.3, 1.7] | 5.9 [5.6, 6.4] | 8.1 [7.7, 8.6] | 15.4 [14.8, 16.0] |
| flan-t5-base_lr3e-05 | 0.5 [0.4, 0.6] | 4.9 [4.6, 5.3] | 17.1 [16.5, 17.7] | 22.5 [21.7, 23.1] |

## Fork and pin (reported separately): precision and coverage

| system | precision_fork | coverage_fork | precision_pin | coverage_pin |
|---|---:|---:|---:|---:|
| human | 26.9 [23.3, 30.5] | 4.7 [4.4, 5.1] | 87.7 [85.8, 89.7] | 9.3 [8.8, 9.8] |
| flan-t5-base_lr3e-05[beam4_nr3] | 31.6 [28.0, 34.9] | 5.3 [4.9, 5.7] | 87.6 [85.6, 89.5] | 9.2 [8.7, 9.7] |
| flan-t5-base_lr3e-05 | 47.3 [41.6, 53.1] | 2.4 [2.1, 2.7] | 95.9 [94.2, 97.3] | 5.3 [4.9, 5.7] |

Main metric (claim precision, false-claim rate, claim coverage): move_quality, notation claims. Check, mate and material claims count only when verified true: on 105 hand-labelled claims the checker's 'correct' verdicts were always right, but most of its 'incorrect' verdicts on these kinds were words that are not claims about the move (hypotheticals, variations, negations). Fork and pin are reported separately. Hand-label sample: 15 claims per kind (results/checker_accuracy.md).

empty_rate: share of empty comments (their BERTScore is set to 0).

## Paired bootstrap: flan-t5-base_lr3e-05[beam4_nr3] vs flan-t5-base_lr3e-05 (difference A - B [95% CI], p-value)

| metric | all | seen | unseen | move<=10 | move>10 |
|---|---:|---:|---:|---:|---:|
| bleu | +1.3 [+1.1, +1.4], p=0.000 | +0.4 [+0.1, +0.7], p=0.016 | +1.3 [+1.2, +1.4], p=0.000 | +0.3 [+0.2, +0.5], p=0.000 | +1.5 [+1.3, +1.6], p=0.000 |
| chrf | -0.5 [-0.6, -0.4], p=0.000 | -0.1 [-0.6, +0.3], p=0.580 | -0.5 [-0.6, -0.4], p=0.000 | +0.7 [+0.5, +0.9], p=0.000 | -0.9 [-1.1, -0.8], p=0.000 |
| rouge_l | +2.9 [+2.7, +3.1], p=0.000 | +4.0 [+3.4, +4.7], p=0.000 | +2.8 [+2.6, +3.0], p=0.000 | +3.1 [+2.7, +3.4], p=0.000 | +2.8 [+2.6, +3.1], p=0.000 |
| bertscore | +7.1 [+6.8, +7.4], p=0.000 | +7.9 [+7.1, +8.6], p=0.000 | +7.0 [+6.8, +7.3], p=0.000 | +5.3 [+4.9, +5.7], p=0.000 | +7.7 [+7.4, +8.0], p=0.000 |
| claim_precision | -20.6 [-21.8, -19.4], p=0.000 | -26.5 [-33.4, -18.7], p=0.000 | -20.5 [-21.7, -19.3], p=0.000 | -29.9 [-32.7, -26.5], p=0.000 | -15.9 [-17.2, -14.6], p=0.000 |
| false_claim_rate | +17.8 [+17.0, +18.6], p=0.000 | +12.9 [+10.2, +15.5], p=0.000 | +18.1 [+17.2, +19.0], p=0.000 | +30.0 [+28.3, +31.7], p=0.000 | +13.3 [+12.3, +14.3], p=0.000 |
| claim_coverage | +17.5 [+16.5, +18.7], p=0.000 | +26.0 [+21.9, +29.8], p=0.000 | +17.0 [+15.7, +18.2], p=0.000 | +40.2 [+38.1, +42.4], p=0.000 | +9.2 [+7.8, +10.6], p=0.000 |
| verified_true | -7.0 [-7.6, -6.4], p=0.000 | -0.3 [-1.7, +1.2], p=0.798 | -7.4 [-8.2, -6.7], p=0.000 | -3.1 [-4.0, -2.2], p=0.000 | -8.4 [-9.2, -7.7], p=0.000 |
| copy_rate | +0.0 [+0.0, +0.1], p=0.104 | +0.0 [+0.0, +0.0], p=1.000 | +0.0 [+0.0, +0.1], p=0.092 | +0.0 [+0.0, +0.0], p=1.000 | +0.0 [+0.0, +0.1], p=0.084 |
| length | -7.5 [-7.8, -7.3], p=0.000 | -8.1 [-8.8, -7.3], p=0.000 | -7.5 [-7.8, -7.3], p=0.000 | -5.3 [-5.6, -4.9], p=0.000 | -8.4 [-8.7, -8.1], p=0.000 |
| empty_rate | +0.0 [+0.0, +0.0], p=1.000 | +0.0 [+0.0, +0.0], p=1.000 | +0.0 [+0.0, +0.0], p=1.000 | +0.0 [+0.0, +0.0], p=1.000 | +0.0 [+0.0, +0.0], p=1.000 |
| distinct_1 | +5.9 [+5.6, +6.1], p=0.000 | +3.1 [+2.8, +3.4], p=0.000 | +5.8 [+5.7, +6.3], p=0.000 | +2.3 [+2.1, +2.5], p=0.000 | +7.2 [+6.7, +7.4], p=0.000 |
| distinct_2 | +14.1 [+13.5, +14.8], p=0.000 | +7.2 [+6.5, +7.9], p=0.000 | +13.7 [+13.8, +15.1], p=0.000 | +5.8 [+5.4, +6.2], p=0.000 | +17.6 [+16.5, +18.1], p=0.000 |

Test rows: 12,561. Recomputed on CPU from the cached predictions (python -m src.compare_cached); same scoring code and bootstrap seed as src.evaluate.
