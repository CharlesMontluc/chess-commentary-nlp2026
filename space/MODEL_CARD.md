---
license: apache-2.0
base_model: google/flan-t5-base
language: en
pipeline_tag: text2text-generation
tags:
- chess
- stockfish
- data-to-text
---

# Flan-T5-base for engine-grounded chess commentary

[google/flan-t5-base](https://huggingface.co/google/flan-t5-base) fine-tuned to write a short,
human-style comment on a chess move from a text serialisation of the position, the move and its
Stockfish analysis (move class, centipawn loss, evaluation, best move, reply, short engine line).
Course project (NLP, 2026); code, data pipeline and report:
[github.com/CharlesMontluc/chess-commentary-nlp2026](https://github.com/CharlesMontluc/chess-commentary-nlp2026).
Demo: [the Space](https://huggingface.co/spaces/chMoGia/chess-commentary).

- **Training:** 3 epochs, learning rate 3e-5, batch 16, on forum-style move comments; checkpoint
  with the lowest validation loss. Inputs: engine features and concept labels (see the report).
- **Input format:** built by `src/inputs.py` in the repository (`build_source`); the demo
  (`app.py`) builds it from a FEN and a move with Stockfish.
- **Test results** (12,561 comments, greedy decoding): false-claim rate 7.9% on the checkable
  move-quality and notation claims, against 11.4% for the human comments.
- **Limitations:** comments are often repetitive or miss the point of the move, which the
  false-claim rate does not measure; the report's error analysis gives the rates. Do not use the
  comments as chess advice without the engine's verdict.
