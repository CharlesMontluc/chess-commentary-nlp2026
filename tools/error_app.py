"""Error-analysis tool: one sampled test comment of the final Flan-T5 at a time, with the boards,
the engine data, the checker's verdicts, the human comment and Qwen's comment; one primary
error category per comment (+ an optional secondary one and a note). Every change is saved to
the sheet at once (only the label columns change).

Run from the repository root (the sheet is made by `python -m src.error_analysis sample`):
    streamlit run tools/error_app.py
Then `python -m src.error_analysis export` (labels file) and `... summary` (report).
"""

import html
import os
import sys
from pathlib import Path

import chess
import chess.svg
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # streamlit puts tools/ on the path, not the repo root

from src.board_view import engine_table, lichess, move_number_text  # noqa: E402
from src.data import load_test_set  # noqa: E402
from src.demo import check_comment, claim_colour, highlight_spans  # noqa: E402
from src.engine_features import KEY  # noqa: E402
from src.factuality import VERIFIED_KINDS  # noqa: E402
from src.error_analysis import CATEGORIES, first_unlabelled, n_labelled, set_labels  # noqa: E402
from src.label_sheet import load_sheet, save_sheet  # noqa: E402
from src.utils import REPO_ROOT, load_config  # noqa: E402

CONFIG = load_config()
SHEET = Path(os.environ.get("ERROR_SHEET", REPO_ROOT / CONFIG["error_analysis"]["sample"]))  # override: tests on a copy
NONE = "(none)"
CSS = """
<style>
.ea-comment {font-size: 1.3rem; line-height: 1.5; font-weight: 500; margin: .2rem 0 .3rem;}
.ea-other {font-size: 1.02rem; line-height: 1.45; margin: .1rem 0 .6rem;}
.ea-claim {border-radius: 4px; padding: 0 .15em; border-bottom: 3px solid;}
.ea-true {background: rgba(34,197,94,.22); border-color: #16a34a;}
.ea-false {background: rgba(239,68,68,.22); border-color: #dc2626;}
.ea-uncounted {background: rgba(148,163,184,.28); border-color: #94a3b8;}
.ea-legend {font-size: .78rem; opacity: .75;}
</style>
"""


@st.cache_resource
def test_rows() -> dict[tuple, dict]:
    """Every test row with its engine features, by (game_id, move_number, mover) as strings."""
    test = load_test_set(CONFIG)
    return {tuple(str(r[k]) for k in KEY): r for r in test.to_dict("records")}


def highlighted(comment: str, row: dict) -> tuple[str, list[dict]]:
    """The comment as HTML with the checker's claims coloured, and the claims."""
    if not comment.strip():
        return "<i>(empty comment)</i>", []
    claims = check_comment(comment, row, CONFIG["engine"]["thresholds"])
    out = []
    for text, claim in highlight_spans(comment, claims):
        if claim is None:
            out.append(html.escape(text))
        else:
            colour = claim_colour(claim)
            tip = f"{claim['kind']} ({claim['type']}): {claim['verdict']}"
            out.append(f"<span class='ea-claim ea-{colour}' title='{html.escape(tip)}'>{html.escape(text)}</span>")
    return "".join(out), claims


# ---------------------------------------------------------------------------
# Actions (each one saves to the CSV at once)
# ---------------------------------------------------------------------------


def go_to(i: int, n: int) -> None:
    """Move to row i, kept within the sheet."""
    st.session_state.i = max(0, min(n - 1, i))


def save(i: int) -> None:
    """Save the three label widgets of row i (re-read the file: it is the only state)."""
    sheet = load_sheet(SHEET)
    primary = st.session_state.get(f"primary_{i}")
    secondary = st.session_state.get(f"secondary_{i}", NONE)
    set_labels(sheet, i, primary=primary, secondary="" if secondary == NONE else secondary,
               note=st.session_state.get(f"note_{i}", sheet.rows[i]["note"]))
    save_sheet(SHEET, sheet)


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------


def main() -> None:
    """The labelling page: one comment with its boards and engine data, the category inputs and navigation."""
    st.set_page_config(page_title="Error analysis", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    sheet = load_sheet(SHEET)
    n = len(sheet.rows)
    st.session_state.setdefault("i", 0)  # always start at row 1
    i = st.session_state.i
    item = sheet.rows[i]
    row = test_rows()[tuple(item[k] for k in KEY)]

    before = chess.Board(row["previous_fen"])
    move = chess.Move.from_uci(row["move_uci"])
    after = before.copy()
    after.push(move)

    done = n_labelled(sheet)
    top = st.columns([3, 1, 1, 1.4, 1.6])
    top[0].markdown(f"### Comment {i + 1} / {n} — {done}/{n} labelled")
    top[1].button("◀ Previous", on_click=go_to, args=(i - 1, n), disabled=i == 0)
    top[2].button("Next ▶", on_click=go_to, args=(i + 1, n), disabled=i == n - 1)
    todo = first_unlabelled(sheet)
    top[3].button("First unlabelled", on_click=go_to, args=(todo if todo is not None else i, n), disabled=todo is None)
    top[4].number_input("Go to comment", 1, n, i + 1, key=f"goto_{i}",
                        on_change=lambda: go_to(st.session_state[f"goto_{i}"] - 1, n))
    st.progress(done / n)

    left, right = st.columns([5, 5], gap="large")
    with left:
        boards = st.columns(2)
        boards[0].markdown(f"**Before:** {move_number_text(before, row['move_san'])} "
                           f"([Lichess]({lichess(row['previous_fen'])}))")
        boards[0].markdown(chess.svg.board(before, orientation=before.turn, size=320,
                                           arrows=[chess.svg.Arrow(move.from_square, move.to_square)]),
                           unsafe_allow_html=True)
        boards[1].markdown(f"**After** ([Lichess]({lichess(after.fen())}))")
        boards[1].markdown(chess.svg.board(after, orientation=before.turn, size=320, lastmove=move),
                           unsafe_allow_html=True)
        st.markdown(engine_table(row, after))

    with right:
        text, claims = highlighted(item["comment"], row)
        st.markdown(f"**Flan-T5** (`{item['system']}`)")
        st.markdown(f"<div class='ea-comment'>{text}</div>", unsafe_allow_html=True)
        st.markdown("<div class='ea-legend'>checker: <span class='ea-claim ea-true'>verified true</span> "
                    "<span class='ea-claim ea-false'>false</span> <span class='ea-claim ea-uncounted'>"
                    f"called false, not counted ({', '.join(VERIFIED_KINDS)})</span></div>", unsafe_allow_html=True)
        if claims:
            st.dataframe([{k: c[k] for k in ("words", "kind", "type", "verdict")} for c in claims], hide_index=True,
                         width="stretch")
        st.markdown("**Human comment**")
        st.markdown(f"<div class='ea-other'>{html.escape(row['comment'])}</div>", unsafe_allow_html=True)
        other, _ = highlighted(item["compare_comment"], row)
        st.markdown(f"**Qwen** (`{item['compare_system']}`, not labelled)")
        st.markdown(f"<div class='ea-other'>{other}</div>", unsafe_allow_html=True)

        st.divider()
        names = list(CATEGORIES)
        st.radio("Primary category (what is most wrong with the Flan-T5 comment)", names,
                 index=names.index(item["primary"]) if item["primary"] in CATEGORIES else None,
                 captions=list(CATEGORIES.values()), key=f"primary_{i}", on_change=save, args=(i,))
        cols = st.columns([2, 3])
        cols[0].selectbox("Secondary category (optional)", [NONE, *names],
                          index=1 + names.index(item["secondary"]) if item["secondary"] in CATEGORIES else 0,
                          key=f"secondary_{i}", on_change=save, args=(i,))
        cols[1].text_input("Note (saved on Enter; do not quote the comments: the labels file is committed)",
                           value=item["note"], key=f"note_{i}", on_change=save, args=(i,))
        st.button("Next unlabelled ▶", type="primary", on_click=go_to,
                  args=(todo if todo is not None else i, n), disabled=todo is None)


main()
