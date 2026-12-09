# Negated move-quality claims

The checker ignores negation: "not a good move" is scored as a claim that the move is good. Negated = a negation word (not, no, never, hardly, n't) at most two words before the quality word. Drop-mode clean test split; Flan-T5 = cached greedy predictions (results/kaggle_v5). The reported results are unchanged; the last column shows what leaving these claims out would give.

A comment can contain a negated quality phrase that the checker does not score: it scores only the first occurrence of each quality label ("a good move, but not a good move" is scored on the first).

| system | comments | with a negated quality phrase | with a scored negated claim | negated claims | scored true | scored false | false-claim rate % | without negated claims % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Flan-T5-base (greedy) | 12,561 | 111 | 0 | 0 | 0 | 0 | 7.87 | 7.87 |
| human | 12,561 | 30 | 30 | 30 | 15 | 15 | 11.37 | 11.27 |

Validation labels: 0 of the 15 hand-labelled move-quality claims (105 claims in all) are negated.
