"""Demo: a comment for a chess move, grounded in Stockfish, with the factuality checker's verdicts.

Run from the repository root:
    streamlit run app.py                                         # template baseline
    streamlit run app.py -- --checkpoint models/<run>/best      # a trained checkpoint (CPU)
or set DEMO_CHECKPOINT (Docker). Models run on the CPU (src/demo.py). Needs Stockfish
(on PATH, or STOCKFISH_PATH).
"""

import argparse
import os
import time

import chess
import chess.svg
import streamlit as st

from src.demo import EXAMPLES, InputError, comment_move, feature_table, load_commenter, open_engine
from src.utils import load_config

CONFIG = load_config()
OWN = "(your own position)"


def default_checkpoint() -> str:
    """--checkpoint after `--` on the streamlit command line, else DEMO_CHECKPOINT, else none."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--checkpoint", default="")
    args, _ = parser.parse_known_args()
    return args.checkpoint or os.environ.get("DEMO_CHECKPOINT", "")


@st.cache_resource(show_spinner="Starting Stockfish ...")
def engine():
    return open_engine(CONFIG["engine"])


@st.cache_resource(show_spinner="Loading the model on the CPU ...")
def commenter(path: str):
    start = time.perf_counter()
    loaded = load_commenter(path or None, CONFIG)
    return loaded, time.perf_counter() - start


def use_example() -> None:
    """Fill the position and the move with the chosen example."""
    for label, fen, san in EXAMPLES:
        if label == st.session_state.example:
            st.session_state.fen, st.session_state.san = fen, san
    st.session_state.pop("result", None)


def board_svg(board: chess.Board, move: chess.Move | None, after: bool) -> str:
    arrows = [] if after or move is None else [chess.svg.Arrow(move.from_square, move.to_square)]
    return chess.svg.board(board, orientation=board.turn if not after else not board.turn, size=340,
                           arrows=arrows, lastmove=move if after else None)


def main() -> None:
    st.set_page_config(page_title="Chess move commentary", layout="wide")
    st.title("Chess move commentary")
    st.caption("A comment for one move, from a fine-tuned model or the template baseline, with the Stockfish "
               "features it is based on and the factuality checker's verdict on each claim.")

    with st.sidebar:
        st.header("Model")
        path = st.text_input("Checkpoint folder (best/ of a training run; empty = template baseline)",
                             value=default_checkpoint())
        try:
            model, load_seconds = commenter(path.strip())
        except (InputError, OSError, ValueError, RuntimeError) as error:
            st.error(f"Could not load the checkpoint: {error}. Using the template baseline.")
            model, load_seconds = commenter("")
        st.markdown(f"**{model.name}**  \n{model.description}  \n**Size:** {model.size}  \n"
                    f"**Load time:** {load_seconds:.1f} s")

    st.selectbox("Example", [OWN] + [label for label, _, _ in EXAMPLES], key="example", on_change=use_example)
    left, right = st.columns([3, 1])
    left.text_input("Position before the move (FEN)", key="fen",
                    placeholder="rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
    right.text_input("Move (SAN)", key="san", placeholder="e4, Nf3, exd5, O-O, e8=Q")
    if st.button("Comment the move", type="primary"):
        try:
            st.session_state.result = comment_move(st.session_state.fen, st.session_state.san, model, engine(), CONFIG)
        except InputError as error:
            st.session_state.pop("result", None)
            st.error(str(error))
        except RuntimeError as error:  # Stockfish missing
            st.session_state.pop("result", None)
            st.error(str(error))

    result = st.session_state.get("result")
    if result is None:
        return
    row = result.row
    before = chess.Board(row["previous_fen"])
    move = chess.Move.from_uci(row["move_uci"])
    after = before.copy()
    after.push(move)

    boards, text = st.columns([5, 4])
    with boards:
        cols = st.columns(2)
        cols[0].markdown(f"**Before:** {row['move_san']} to play")
        cols[0].markdown(board_svg(before, move, after=False), unsafe_allow_html=True)
        cols[1].markdown("**After the move**")
        cols[1].markdown(board_svg(after, move, after=True), unsafe_allow_html=True)
    with text:
        st.subheader("Comment")
        st.markdown(f"> {result.comment or '(empty comment)'}")
        metrics = st.columns(3)
        metrics[0].metric("Comment generated in", f"{result.generation_seconds * 1000:.0f} ms")
        metrics[1].metric("Stockfish (2 positions)", f"{result.engine_seconds:.2f} s")
        metrics[2].metric("Model", model.name)
        st.caption(model.size)
        st.subheader("Factuality checker")
        if result.claims:
            st.table(result.claims)
        else:
            st.write("No checkable claim in this comment.")
        st.caption("Main metric: move quality and notation. Check, mate and material claims count only when "
                   "verified true; fork and pin are reported separately (hand-label evidence: NOTES.md).")

    st.subheader("Stockfish features")
    st.table({"feature": [k for k, _ in feature_table(row)], "value": [v for _, v in feature_table(row)]})
    with st.expander("Model input (the text the model reads)"):
        st.code(result.source, wrap_lines=True)


main()
