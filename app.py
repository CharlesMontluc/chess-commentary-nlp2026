"""Demo: a comment for a chess move, grounded in Stockfish, with the factuality checker's verdicts.

Run from the repository root:
    streamlit run app.py                                         # default model (config demo.checkpoint)
    streamlit run app.py -- --checkpoint models/<run>/best      # another checkpoint (CPU)
or set DEMO_CHECKPOINT (Docker; "template" forces the baseline). Without a checkpoint the template baseline writes the comment.
Models run on the CPU (src/demo.py). Needs Stockfish (on PATH, or STOCKFISH_PATH).
"""

import argparse
import html
import math
import os
import time

import chess
import chess.svg
import streamlit as st

from src.demo import (EXAMPLES, InputError, claim_colour, comment_move, comment_row, engine_best_move,
                      feature_table, highlight_spans, legal_moves_san, load_commenter, open_engine, parse_position)
from src.utils import REPO_ROOT, load_config

CONFIG = load_config()
OWN = "(your own position)"
CHOOSE = "Choose a move ..."
DEFAULT_EXAMPLE = 2  # the blunder 2.Qg4??: a clear case for the badges and the evaluation bar
BEST_MARK = "  ★ engine's best"

CLASS_COLOURS = {"best": "#15803d", "good": "#4d7c0f", "inaccuracy": "#a16207", "mistake": "#c2410c",
                 "blunder": "#b91c1c"}
CLASS_NAMES = {"best": "Best move", "good": "Good move", "inaccuracy": "Inaccuracy", "mistake": "Mistake",
               "blunder": "Blunder"}
VERDICT_TEXT = {"true": "verified true", "false": "false", "uncounted": "not counted"}

CSS = """
<style>
.cc-card {border: 1px solid rgba(128,128,128,.35); border-radius: 14px; padding: 1.1rem 1.3rem 1rem;
          margin: .4rem 0 .8rem; background: rgba(128,128,128,.06);}
.cc-head {font-size: .85rem; opacity: .75; margin-bottom: .35rem; letter-spacing: .02em;}
.cc-comments {display: grid; gap: 1.2rem;}
.cc-label {font-size: .75rem; text-transform: uppercase; opacity: .65; letter-spacing: .06em;}
.cc-comment {font-size: 1.45rem; line-height: 1.5; font-weight: 500; margin: .15rem 0 .2rem;}
.cc-small .cc-comment {font-size: 1.15rem;}
.cc-claim {border-radius: 5px; padding: 0 .2em; border-bottom: 3px solid;}
.cc-true {background: rgba(34,197,94,.22); border-color: #16a34a;}
.cc-false {background: rgba(239,68,68,.22); border-color: #dc2626;}
.cc-uncounted {background: rgba(148,163,184,.28); border-color: #94a3b8;}
.cc-legend {font-size: .78rem; opacity: .8; margin-top: .3rem;}
.cc-legend span {margin-right: .9rem;}
.cc-dot {display: inline-block; width: .7em; height: .7em; border-radius: 3px; margin-right: .3em;
         vertical-align: -.05em;}
.cc-badges {display: flex; flex-wrap: wrap; gap: .45rem; margin: .85rem 0 .7rem;}
.cc-badge {border-radius: 999px; padding: .18rem .75rem; font-size: .85rem; font-weight: 600; color: #fff;}
.cc-chip {border-radius: 999px; padding: .15rem .7rem; font-size: .85rem; border: 1px solid rgba(128,128,128,.45);}
.cc-evals {display: grid; grid-template-columns: auto 1fr auto; gap: .3rem .6rem; align-items: center;
           font-size: .8rem; max-width: 420px;}
.cc-bar {height: 12px; border-radius: 6px; background: #3f3f46; overflow: hidden; border: 1px solid #71717a;}
.cc-bar > div {height: 100%; background: #f4f4f5;}
.cc-foot {font-size: .78rem; opacity: .7; margin-top: .75rem;}
</style>
"""


# ---------------------------------------------------------------------------
# Resources
# ---------------------------------------------------------------------------


def default_checkpoint() -> tuple[str, str]:
    """(path, where it comes from): --checkpoint after `--`, else DEMO_CHECKPOINT, else the
    config's demo.checkpoint if that folder exists, else the Hub model demo.hub_model_id (the
    Space), else none (template baseline)."""
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--checkpoint", default="")
    args, _ = parser.parse_known_args()
    if args.checkpoint:
        return args.checkpoint, "--checkpoint"
    if os.environ.get("DEMO_CHECKPOINT") == "template":  # force the template baseline (tests)
        return "", "DEMO_CHECKPOINT"
    if os.environ.get("DEMO_CHECKPOINT"):
        return os.environ["DEMO_CHECKPOINT"], "DEMO_CHECKPOINT"
    configured = (CONFIG.get("demo") or {}).get("checkpoint")
    if configured and (REPO_ROOT / configured).is_dir():
        return str(REPO_ROOT / configured), "config"
    hub_id = (CONFIG.get("demo") or {}).get("hub_model_id")
    if hub_id:
        return hub_id, "config (demo.hub_model_id)"
    return "", f"config ({configured} not found)" if configured else "none"


@st.cache_resource(show_spinner="Starting Stockfish ...")
def engine():
    """The Stockfish process, started once per server process."""
    return open_engine(CONFIG["engine"])


@st.cache_resource(show_spinner="Loading the model on the CPU (downloaded from the Hub on first use) ...")
def commenter(path: str):
    """The comment writer for a checkpoint path (empty: the template), loaded once per path, with its load time in seconds."""
    start = time.perf_counter()
    loaded = load_commenter(path or None, CONFIG)
    return loaded, time.perf_counter() - start


@st.cache_data(show_spinner=False, max_entries=512)
def best_move(fen: str) -> str | None:
    """Stockfish's best move in SAN for a position (cached)."""
    return engine_best_move(engine(), chess.Board(fen), CONFIG["engine"])


# ---------------------------------------------------------------------------
# Callbacks (they run before the page is drawn again)
# ---------------------------------------------------------------------------


def init_state() -> None:
    """First visit: an example position, with its move already commented."""
    if "fen" not in st.session_state:
        label, fen, san = EXAMPLES[DEFAULT_EXAMPLE]
        st.session_state.update(example=label, fen=fen, san=san, pending=san, view="After")


def use_example() -> None:
    """Callback: load the chosen example position and move."""
    for label, fen, san in EXAMPLES:
        if label == st.session_state.example:
            st.session_state.update(fen=fen, san=san, pending=san, view="After")
    st.session_state.pop("result", None)


def new_position() -> None:
    """Callback: a FEN was edited, so leave the example and clear the move and result."""
    st.session_state.example = OWN
    st.session_state.move = CHOOSE
    st.session_state.pop("result", None)


def move_chosen() -> None:
    """Callback: a move was picked from the list; comment it, or clear the result for the placeholder."""
    label = st.session_state.move
    if label == CHOOSE:
        st.session_state.pop("result", None)
    else:
        st.session_state.san = label.split()[0]
        st.session_state.update(pending=st.session_state.san, view="After")


def typed_move() -> None:
    """Callback: a move was typed in SAN; comment it."""
    st.session_state.update(pending=st.session_state.san, view="After")


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------


def board_svg(before: chess.Board, move: chess.Move | None, best: str | None, after: bool) -> str:
    """The board from the mover's side: before (arrows: green the move, blue the engine's best if
    different) or after the move (last move and a king in check highlighted)."""
    board, arrows, check = before, [], None
    if move is not None and after:
        board = before.copy()
        board.push(move)
        check = board.king(board.turn) if board.is_check() else None
    elif move is not None:
        arrows.append(chess.svg.Arrow(move.from_square, move.to_square, color="#15781Bcc"))
        if best and best != before.san(move):
            best_move_ = before.parse_san(best)
            arrows.append(chess.svg.Arrow(best_move_.from_square, best_move_.to_square, color="#1d4ed8aa"))
    svg = chess.svg.board(board, orientation=before.turn, size=440, arrows=arrows, check=check,
                          lastmove=move if after else None,
                          colors={"square light": "#eeeed2", "square dark": "#769656",
                                  "square light lastmove": "#f6f669", "square dark lastmove": "#baca2b"})
    return f'<div style="max-width:460px;margin:auto">{svg}</div>'


def move_name(board: chess.Board, san: str) -> str:
    """2. Qg4 / 3... Bg4"""
    return f"{board.fullmove_number}.{'' if board.turn == chess.WHITE else '..'} {san}"


def comment_html(comment: str, claims: list[dict]) -> str:
    """The comment as HTML with each claim's words coloured by its verdict."""
    if not comment.strip():
        return '<span style="opacity:.6">(empty comment)</span>'
    out = []
    for text, claim in highlight_spans(comment, claims):
        if claim is None:
            out.append(html.escape(text))
        else:
            colour = claim_colour(claim)
            tip = f"{claim['kind']} ({claim['type']}): {VERDICT_TEXT[colour]}, {claim['reported as']}"
            out.append(f'<span class="cc-claim cc-{colour}" title="{html.escape(tip)}">{html.escape(text)}</span>')
    return "".join(out)


def eval_text(cp: int, mate) -> str:
    """An evaluation as short text: #, M3, -M2, or pawns with a sign."""
    if mate is not None and not (isinstance(mate, float) and math.isnan(mate)):
        return "#" if mate == 0 else f"M{int(mate)}" if mate > 0 else f"-M{-int(mate)}"
    return f"{cp / 100:+.2f}"


def eval_bar(label: str, cp: int, mate, mover_white: bool) -> str:
    """One row of the evaluation bars, from White's side (white share of the bar)."""
    white_cp = cp if mover_white else -cp
    if mate is not None and not (isinstance(mate, float) and math.isnan(mate)):
        mate = mate if mover_white else -mate
    share = 50 + 50 * math.tanh(white_cp / 400)
    return (f"<span>{label}</span><div class='cc-bar' title='White {share:.0f}%'><div style='width:{share:.1f}%'>"
            f"</div></div><span><b>{eval_text(white_cp, mate)}</b></span>")


def result_card(result, model, compare: tuple[str, list[dict]] | None) -> str:
    """The HTML card of a result: the comment(s) with coloured claims, legend, move class, evaluation bars and timings."""
    row = result.row
    before = chess.Board(row["previous_fen"])
    mover_white = before.turn == chess.WHITE
    head = (f"{move_name(before, row['move_san'])} &nbsp;·&nbsp; {'White' if mover_white else 'Black'} "
            f"&nbsp;·&nbsp; comment by <b>{html.escape(model.name)}</b>"
            + (" and the template baseline" if compare else ""))
    blocks = [(model.name, result.comment, result.claims)]
    if compare is not None:
        blocks.append(("template baseline", *compare))
    comments = "".join(f"<div>{'<div class=cc-label>' + html.escape(name) + '</div>' if compare else ''}"
                       f"<div class='cc-comment'>{comment_html(text, claims)}</div></div>"
                       for name, text, claims in blocks)
    columns = "1fr 1fr" if compare else "1fr"
    legend = ("<div class='cc-legend'><span><i class='cc-dot' style='background:#16a34a'></i>verified true</span>"
              "<span><i class='cc-dot' style='background:#dc2626'></i>false</span>"
              "<span><i class='cc-dot' style='background:#94a3b8'></i>not counted (check, mate, material "
              "called false)</span><span>plain: no checkable claim</span></div>")

    cls = row["move_class"]
    badges = [f"<span class='cc-badge' style='background:{CLASS_COLOURS[cls]}'>{CLASS_NAMES[cls]}</span>",
              f"<span class='cc-chip' title='centipawn loss: how much worse than the best move'>"
              f"cp loss {int(row['cp_loss'])}</span>"]
    if not row["is_best"] and row["best_move_san"]:
        badges.append(f"<span class='cc-chip'>best: <b>{html.escape(row['best_move_san'])}</b></span>")
    if row["is_checkmate"]:
        badges.append("<span class='cc-chip'>checkmate</span>")
    elif row["gives_check"]:
        badges.append("<span class='cc-chip'>check</span>")
    if row["captured_piece"]:
        badges.append(f"<span class='cc-chip'>takes {html.escape(str(row['captured_piece']))}</span>")
    evals = (eval_bar("before", row["eval_before"], row["mate_before"], mover_white)
             + eval_bar("after", row["eval_after"], row["mate_after"], mover_white))
    ms = "&lt;1" if result.generation_seconds < 0.001 else f"{result.generation_seconds * 1000:,.0f}"
    foot = (f"generated in {ms} ms &nbsp;·&nbsp; Stockfish "
            f"{result.engine_seconds:.2f} s (2 positions, depth {CONFIG['engine']['depth']}) &nbsp;·&nbsp; "
            f"{html.escape(model.size)}"
            + (f" &nbsp;·&nbsp; decoding {html.escape(model.decoding)}" if model.decoding else ""))
    return (f"<div class='cc-card{' cc-small' if compare else ''}'><div class='cc-head'>{head}</div>"
            f"<div class='cc-comments' style='grid-template-columns:{columns}'>{comments}</div>{legend}"
            f"<div class='cc-badges'>{''.join(badges)}</div>"
            f"<div class='cc-evals'>{evals}</div><div class='cc-foot'>{foot}</div></div>")


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------


def model_panel():
    """Sidebar: which model writes the comments, its size, and the comparison toggle."""
    with st.sidebar:
        st.header("Model")
        default, origin = default_checkpoint()
        path = st.text_input("Checkpoint (local folder or Hugging Face id)", value=default, key="checkpoint",
                             help="The best/ folder of a training run, or a Hugging Face model id "
                                  "(user/repo). Empty: the template baseline. Default: --checkpoint, "
                                  "DEMO_CHECKPOINT, demo.checkpoint, else demo.hub_model_id in the config.")
        try:
            model, load_seconds = commenter(path.strip())
        except (InputError, OSError, ValueError, RuntimeError) as error:
            st.error(f"Could not load the checkpoint: {error} Using the template baseline.")
            model, load_seconds = commenter("")
        if model.model is None:
            st.info("**Template baseline**  \nRules over the Stockfish features, no model.")
            if not path.strip() and "not found" in origin:
                st.caption(f"Default checkpoint from the {origin}: copy a trained run there, or give a folder.")
        else:
            st.success(f"**{model.name}**  \n{model.size}  \nloaded in {load_seconds:.1f} s on {model.device}  \n"
                       f"decoding: **{model.decoding}**")
            if model.decoding != "greedy":
                st.caption("The reported test results use greedy decoding; the demo uses "
                           f"{model.decoding} (`demo.decoding`) for readability: greedy repeats itself.")
        compare = st.toggle("Compare with the template baseline", key="compare", disabled=model.model is None,
                            help="Show the template's comment for the same move next to the model's.")
        st.divider()
        try:
            engine_name = engine().id.get("name", "Stockfish")  # the UCI "id name" line, e.g. "Stockfish 17.1"
        except RuntimeError:  # Stockfish missing: the main page says so
            engine_name = "Stockfish (not found)"
        st.caption("Models run on the CPU. "
                   f"{engine_name}: depth {CONFIG['engine']['depth']}, as for the training data "
                   "(computed with Stockfish 19; another version can classify a few moves differently).")
    return model, compare and model.model is not None


def main() -> None:
    """The demo page: model panel, position and move inputs, board, and the comment card."""
    st.set_page_config(page_title="Chess move commentary", page_icon="♞", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    init_state()
    model, compare = model_panel()

    st.title("♞ Chess move commentary")
    st.caption("Pick a position and a move: a fine-tuned model writes a comment from Stockfish's analysis, "
               "and a factuality checker verifies each claim against the board.")

    top = st.columns([2, 3])
    top[0].selectbox("Example position", [OWN] + [label for label, _, _ in EXAMPLES], key="example",
                     on_change=use_example)
    top[1].text_input("Position before the move (FEN)", key="fen", on_change=new_position,
                      placeholder="rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
    try:
        board = parse_position(st.session_state.fen)
    except InputError as error:
        st.session_state.pop("result", None)
        st.error(str(error))
        return

    problem, best = None, None
    try:
        best = best_move(board.fen())
    except RuntimeError as error:  # Stockfish missing
        problem = str(error)
    sans = legal_moves_san(board)

    pending = st.session_state.pop("pending", None)
    if pending is not None and problem is None:
        try:
            with st.spinner("Stockfish analyses the move, then the comment is written ..."):
                st.session_state.result = comment_move(board.fen(), pending, model, engine(), CONFIG)
        except (InputError, RuntimeError) as error:
            st.session_state.pop("result", None)
            problem = str(error)
    result = st.session_state.get("result")
    if result is not None and result.row["previous_fen"] != board.fen():
        result = None
    labels = [CHOOSE] + [san + (BEST_MARK if san == best else "") for san in sans]
    if result is not None:  # keep the list in step with the move commented (an example, a typed move)
        st.session_state.move = next(l for l in labels if l.split()[0] == result.row["move_san"])
    elif st.session_state.get("move") not in labels:
        st.session_state.move = CHOOSE

    left, right = st.columns([1, 1.15], gap="large")
    with left:
        move = chess.Move.from_uci(result.row["move_uci"]) if result else None
        after = False
        if result is not None:
            view = st.segmented_control("Board", ["Before", "After"], key="view", required=True,
                                        label_visibility="collapsed")
            after = view != "Before"
        st.markdown(board_svg(board, move, best, after), unsafe_allow_html=True)
        side = "White" if board.turn == chess.WHITE else "Black"
        if result is None:
            note = f"{side} to move, {len(sans)} legal moves · seen from {side}'s side"
        elif after:
            note = f"After {move_name(board, result.row['move_san'])} · seen from {side}'s side"
        else:
            note = f"Before the move · green arrow: {result.row['move_san']} · blue: Stockfish's best"
        st.caption(note)

    with right:
        st.selectbox("Move to comment", labels, key="move", on_change=move_chosen,
                     help="Legal moves in SAN; ★ marks Stockfish's first choice. Choosing a move comments it.")
        with st.expander("Or type a move (SAN)"):
            cols = st.columns([3, 2])
            cols[0].text_input("Move (SAN)", key="san", placeholder="e4, Nf3, exd5, O-O, e8=Q",
                               label_visibility="collapsed")
            cols[1].button("Comment the move", type="primary", on_click=typed_move, width="stretch")
        if problem:
            st.error(problem)
        if result is None:
            if not problem:
                st.info("Choose a move above: its comment, the checker's verdicts and Stockfish's view appear here.")
        else:
            other = None
            if compare:
                comment, claims, _ = comment_row(result.row, commenter("")[0], CONFIG)
                other = (comment, claims)
            st.markdown(result_card(result, model, other), unsafe_allow_html=True)
            st.markdown("**Factuality checker: one line per claim**")
            if result.claims:
                st.dataframe([{"words": c["words"], "kind": c["kind"], "verdict": VERDICT_TEXT[claim_colour(c)],
                               "reported as": c["reported as"]} for c in result.claims],
                             hide_index=True, width="stretch")
            else:
                st.caption("No checkable claim in this comment.")

    if result is not None:
        with st.expander("Stockfish features (what the model is given)"):
            names, values = zip(*feature_table(result.row))
            st.dataframe({"feature": names, "value": values}, hide_index=True, width="stretch")
        with st.expander("Model input (the text the model reads)"):
            st.code(result.source, wrap_lines=True)
    with st.expander("How it works"):
        st.markdown(
            f"1. **Stockfish** (depth {CONFIG['engine']['depth']}) analyses the position before and after the move: "
            "evaluation, centipawn loss, best move, material along the engine line, checks, forks and pins.\n"
            "2. **The model** (Flan-T5 fine-tuned on human comments) reads these features as text and writes the "
            "comment; the template baseline writes it by rules, without a model.\n"
            "3. **The factuality checker** finds the claims in the comment and checks each one against the board and "
            "the engine: move quality and notation make the main metric; check, mate and material count only when "
            "verified true; fork and pin are reported apart.")


main()
