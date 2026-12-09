---
title: Engine-grounded chess commentary
emoji: ♟️
colorFrom: green
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
short_description: Move-by-move chess comments, fact-checked with Stockfish
---

# Engine-grounded chess commentary

Give a chess position and a move: a fine-tuned Flan-T5-base writes a short comment from the
Stockfish analysis of the move, and a rule-based checker marks each claim in the comment
(move quality, notation, check, mate, material, fork, pin) as true or false against the engine.

- Model: [chMoGia/chess-commentary-flan-t5-base](https://huggingface.co/chMoGia/chess-commentary-flan-t5-base)
  (Flan-T5-base fine-tuned for 3 epochs, learning rate 3e-5), run on the CPU.
- Decoding: `greedy_nr3` (greedy, no repeated 3-grams), for readability. The reported test
  results use plain greedy decoding, which often repeats itself.
- Code and report: [github.com/CharlesMontluc/chess-commentary-nlp2026](https://github.com/CharlesMontluc/chess-commentary-nlp2026)

**Stockfish version.** This Space uses Stockfish 17.1 from Debian trixie, not Stockfish 19,
which computed the features of the dataset and the reported results. The search settings are
the same, but a few evaluations, and so a few move classes (best, good, inaccuracy, mistake,
blunder), can differ from the report.

The generated comments imitate informal forum comments: they can be wrong, and most say little
about the move. Read the checker's verdicts next to them.
