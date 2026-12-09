"""Labelling tool for the factuality sample: one claim at a time, with the boards and the
engine data of its row, and every click saved to the sheet at once.

Run from the repository root:
    streamlit run tools/label_app.py

Label = is the claim true in the position? correct / incorrect / unsure, or "not a claim"
when the checker extracted something that is not a claim (e.g. a "?" used as a question).
The checker's verdict is shown; `python -m src.annotations accuracy` compares the two.
Keyboard: in the notes box, Enter saves the notes (label unchanged) and moves to the next claim.
"""

import html
import os
import re
import sys
from pathlib import Path

import chess
import chess.svg
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # streamlit puts tools/ on the path, not the repo root

from src.data import load_test_set  # noqa: E402
from src.engine_features import KEY  # noqa: E402
from src.label_sheet import BUTTON_NAMES, LABELS, first_unlabelled, load_sheet, n_labelled, save_sheet, set_label  # noqa: E402
from src.utils import REPO_ROOT, load_config  # noqa: E402

CONFIG = load_config()
SHEET = Path(os.environ.get("LABEL_SHEET", REPO_ROOT / CONFIG["annotations"]["sample"]))  # override: tests on a copy


@st.cache_resource
def test_rows() -> dict[tuple, dict]:
    """Every test row with its engine features, by (game_id, move_number, mover)."""
    test = load_test_set(CONFIG)
    return {tuple(r[k] for k in KEY): r for r in test.to_dict("records")}


# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------


def missing(value) -> bool:
    """True for None and NaN (missing values after a parquet round trip)."""
    return value is None or value != value  # NaN after parquet


def move_number_text(board: chess.Board, san: str) -> str:
    """29... Nc2 / 29. Nc2"""
    return f"{board.fullmove_number}{'.' if board.turn == chess.WHITE else '...'} {san}"


def lichess(fen: str) -> str:
    """Lichess analysis-board URL of a FEN."""
    return "https://lichess.org/analysis/standard/" + fen.replace(" ", "_")


def highlight(comment: str, claim: str) -> str:
    """The comment as HTML with every occurrence of the claim's words marked."""
    if not claim:
        return html.escape(comment)
    parts = re.split(f"({re.escape(claim)})", comment, flags=re.IGNORECASE)
    return "".join(f"<mark>{html.escape(p)}</mark>" if i % 2 else html.escape(p) for i, p in enumerate(parts))


def score_text(cp, mate) -> str:
    """An evaluation from the mover's point of view, e.g. +0.35 or mate in 3."""
    if not missing(mate):
        mate = int(mate)
        return "mate delivered" if mate == 0 else f"mover mates in {mate}" if mate > 0 else f"mover gets mated in {-mate}"
    return f"{int(cp) / 100:+.2f}"


def line_san(board: chess.Board, ucis) -> str:
    """An engine line (UCI moves from `board`) in numbered SAN."""
    moves = []
    for uci in list(ucis) if ucis is not None else []:
        try:
            moves.append(chess.Move.from_uci(uci))
        except ValueError:
            break
    try:
        return board.variation_san(moves) if moves else "-"
    except (ValueError, AssertionError):
        return " ".join(m.uci() for m in moves)


def names(values) -> str:
    """A comma-separated list of the values, or "none"."""
    values = [str(v) for v in (values if values is not None else [])]
    return ", ".join(values) if values else "none"


def engine_table(row: dict, after: chess.Board) -> str:
    """Markdown table of the engine data of a row."""
    best = "yes (engine's first choice)" if row["is_best"] else "no"
    items = [
        ("Move class", f"**{row['move_class']}** (centipawn loss {int(row['cp_loss'])}; best move played: {best})"),
        ("Eval before -> after (mover's view)",
         f"{score_text(row['eval_before'], row['mate_before'])} -> {score_text(row['eval_after'], row['mate_after'])}"),
        ("Engine's best move", row["best_move_san"] if isinstance(row["best_move_san"], str) else "-"),
        ("Engine line after the move", line_san(after, row["pv_after"])),
        ("Capture", row["captured_piece"] if isinstance(row["captured_piece"], str) else "no"),
        ("Check / checkmate", f"{'yes' if row['gives_check'] else 'no'} / {'yes' if row['is_checkmate'] else 'no'}"),
        ("Material (mover - opponent)", f"before {row['material_before']}, after the move {row['material_after_move']}, "
                                        f"after the engine line {row['material_after_line']}"),
        ("Won / lost along the line", f"won: {names(row['pieces_won_line'])}; lost: {names(row['pieces_lost_line'])}"),
        ("Fork by the moved piece", names(row["fork_targets"])),
        ("Pins on the board", f"before {row['pins_before']}, after {row['pins_after']} "
                              f"({row['pins_by_mover_after']} by the mover)"),
    ]
    return "| | |\n|---|---|\n" + "\n".join(f"| {k} | {v} |" for k, v in items)


# ---------------------------------------------------------------------------
# Actions (each one saves to the CSV at once)
# ---------------------------------------------------------------------------


def go_to(i: int, n: int) -> None:
    """Move to claim i, kept within the sheet."""
    st.session_state.i = max(0, min(n - 1, i))


def save(i: int, n: int, label: str | None, advance: bool) -> None:
    """Save the label (None = keep) and the notes of claim i, then maybe move on."""
    sheet = load_sheet(SHEET)  # re-read: the file is the only state
    set_label(sheet, i, label=label, notes=st.session_state.get(f"notes_{i}", sheet.rows[i]["notes"]))
    save_sheet(SHEET, sheet)
    if advance:
        go_to(i + 1, n)


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------


def main() -> None:
    """The labelling page: one claim with its comment, boards and engine data, the label inputs and navigation."""
    st.set_page_config(page_title="Factuality labels", layout="wide")
    sheet = load_sheet(SHEET)
    n = len(sheet.rows)
    st.session_state.setdefault("i", 0)  # always start at claim 1
    i = st.session_state.i
    claim = sheet.rows[i]
    row = test_rows()[(claim["game_id"], int(claim["move_number"]), claim["mover"])]

    before = chess.Board(row["previous_fen"])
    move = chess.Move.from_uci(row["move_uci"])
    after = before.copy()
    after.push(move)
    orientation = before.turn  # from the mover's side

    top = st.columns([3, 1, 1, 1, 2])
    top[0].markdown(f"### Claim {i + 1} / {n} — {n_labelled(sheet)}/{n} labelled")
    top[1].button("◀ Previous", on_click=go_to, args=(i - 1, n), disabled=i == 0)
    top[2].button("Next ▶", on_click=go_to, args=(i + 1, n), disabled=i == n - 1)
    todo = first_unlabelled(sheet)
    top[3].button("First unlabelled", on_click=go_to, args=(todo if todo is not None else i, n), disabled=todo is None)
    top[4].number_input("Go to claim", 1, n, i + 1, key=f"goto_{i}",
                        on_change=lambda: go_to(st.session_state[f"goto_{i}"] - 1, n))

    left, right = st.columns([5, 4])
    with left:
        boards = st.columns(2)
        boards[0].markdown(f"**Before:** {move_number_text(before, row['move_san'])} "
                           f"([Lichess]({lichess(row['previous_fen'])}))")
        boards[0].markdown(chess.svg.board(before, orientation=orientation, size=330,
                                           arrows=[chess.svg.Arrow(move.from_square, move.to_square)]),
                           unsafe_allow_html=True)
        boards[1].markdown(f"**After** ([Lichess]({lichess(after.fen())}))")
        boards[1].markdown(chess.svg.board(after, orientation=orientation, size=330, lastmove=move),
                           unsafe_allow_html=True)
        st.markdown(engine_table(row, after))

    with right:
        st.markdown(f"**{claim['system']} comment** (game {claim['game_id']}):")
        st.markdown(f"<div style='font-size:1.1em;line-height:1.5'>{highlight(claim['comment'], claim['claim_text'])}</div>",
                    unsafe_allow_html=True)
        verdict = "correct" if claim["checker_says_correct"] == "True" else "incorrect"
        st.markdown(f"**Claim:** kind `{claim['kind']}`, type `{claim['label']}`, words “{claim['claim_text']}”  \n"
                    f"**Checker says:** {verdict}")
        current = BUTTON_NAMES.get(claim["your_label"], claim["your_label"]) or "not labelled yet"
        st.markdown(f"**Your label:** {current}" + (f" — notes: {claim['notes']}" if claim["notes"] else ""))
        st.caption("Is the claim true in this position? \"not a claim\": the checker picked up words "
                   "that state nothing checkable (e.g. a \"?\" asking a question).")

        with st.form(f"label_{i}", border=False):
            st.text_input("Notes (Enter = save notes, keep the label, next claim)", value=claim["notes"],
                          key=f"notes_{i}")
            # Enter submits with the first button, so the first one never changes the label.
            buttons = st.columns(1 + len(LABELS))
            buttons[0].form_submit_button("Save notes & next", on_click=save, args=(i, n, None, True))
            for col, label in zip(buttons[1:], LABELS):
                col.form_submit_button(BUTTON_NAMES[label], type="primary" if claim["your_label"] == label else "secondary",
                                       on_click=save, args=(i, n, label, True))


main()
