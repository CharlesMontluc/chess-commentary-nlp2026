# Accuracy of the factuality checker (hand labels)

| kind | labelled | unsure | not a claim | extraction error % | real claims | checker accuracy % | right when it says correct % | right when it says incorrect % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| move_quality | 15 | 0 | 0 | 0.0 | 15 | 100.0 | 100.0 | 100.0 |
| notation | 15 | 0 | 0 | 0.0 | 15 | 100.0 | 100.0 | 100.0 |
| check | 15 | 0 | 9 | 60.0 | 6 | 100.0 | 100.0 | - |
| mate | 15 | 1 | 6 | 42.9 | 8 | 87.5 | 100.0 | 0.0 |
| material | 15 | 1 | 7 | 50.0 | 7 | 71.4 | 100.0 | 0.0 |
| fork | 15 | 0 | 7 | 46.7 | 8 | 100.0 | 100.0 | 100.0 |
| pin | 15 | 0 | 6 | 40.0 | 9 | 100.0 | 100.0 | 100.0 |
| main (move_quality, notation) | 30 | 0 | 0 | 0.0 | 30 | 100.0 | 100.0 | 100.0 |
| verified (check, mate, material) | 45 | 2 | 22 | 51.2 | 21 | 85.7 | 100.0 | 0.0 |
| separate (fork, pin) | 30 | 0 | 13 | 43.3 | 17 | 100.0 | 100.0 | 100.0 |
| all | 105 | 2 | 35 | 34.0 | 68 | 95.6 | 100.0 | 86.4 |

Extraction error = not a claim; checker accuracy = agreement on real claims.
