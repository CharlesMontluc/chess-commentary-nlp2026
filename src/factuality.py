"""Factual-correctness checker: extract checkable claims from a comment, verify them with
the Stockfish features and the board.

Claim kinds (core = used in the main factuality metric):
  core      move_quality  "Blunder", "??", "?!", "best move", "!" (glyphs only at the start
                          of the comment or right after the played move)
            check         "with check" (the move gives check), "out of check" (mover was in check)
            mate          "Checkmate", "mate in 3", "threatens mate"
            material      "wins a pawn", "drops the knight", "sacrifices the rook", "takes the bishop"
            notation      moves written in the comment ("Qxf7", "O-O") must be legal
  separate  fork, pin     reported separately; kept only if hand-labelled accuracy is good

Each claim is checked in three positions: before the move (B0), after it (B1), and after
the engine's best reply (B2). The mate, fork and pin checks are lenient on purpose ("is
there a mate / fork / pin here at all?"): they catch invented tactics, not wrong details.
The extractor is rule-based and will make mistakes; its accuracy is measured on a
hand-labelled sample (data/annotations/).
"""

import re
from dataclasses import dataclass
from functools import cached_property

import chess

from src.engine_features import PIECE_NAMES, PIECE_VALUES, find_pins, fork_targets

# How each kind is reported (decision after the hand labels, NOTES.md):
# * MAIN_KINDS: the main metric (claim precision, false-claim rate): 0% extraction errors and
#   100% agreement on the hand-labelled sample;
# * VERIFIED_KINDS: only "claims verified true" (the checker's "correct" verdicts were always
#   right, its "incorrect" ones were mostly extraction errors: hypotheticals, variations, ...);
# * SEPARATE_KINDS: precision and coverage, reported apart (as planned from the start).
MAIN_KINDS = ("move_quality", "notation")
VERIFIED_KINDS = ("check", "mate", "material")
SEPARATE_KINDS = ("fork", "pin")
ALL_KINDS = MAIN_KINDS + VERIFIED_KINDS + SEPARATE_KINDS


@dataclass
class Claim:
    """One checkable statement found in a comment."""

    kind: str  # one of ALL_KINDS
    label: str  # finer type, e.g. "blunder", "gives_check", "loses"
    text: str  # the matched words
    correct: bool


class Position:
    """The three boards of one example (B0, B1, B2) and their features, computed lazily."""

    def __init__(self, previous_fen: str, move_uci: str, features: dict) -> None:
        """Boards before and after the move, the mover and the move in SAN, from the row's FEN, move and features."""
        self.features = features
        self.before = chess.Board(previous_fen)
        self.mover = self.before.turn
        self.move_san = self.before.san(chess.Move.from_uci(move_uci))
        self.after = self.before.copy()
        self.after.push_uci(move_uci)

    @cached_property
    def after_reply(self) -> chess.Board | None:
        """The board after the engine's reply, or None if there is no legal reply."""
        reply = self.features.get("reply_uci")
        # Missing values come back from parquet/pandas as NaN, not None: test for a string.
        if not isinstance(reply, str) or not self.after.is_legal(chess.Move.from_uci(reply)):
            return None
        board = self.after.copy()
        board.push_uci(reply)
        return board

    @property
    def boards(self) -> list[chess.Board]:
        """The boards a claim may refer to: before the move, after it and after the reply."""
        return [b for b in (self.before, self.after, self.after_reply) if b is not None]

    @cached_property
    def any_mate(self) -> bool:
        """Some mate is on the board: delivered, forced (engine, either side, before or
        after the move), or threatened in one move by either side after the move."""
        f = self.features
        return bool(f["is_checkmate"] or _is_number(f["mate_before"]) or _is_number(f["mate_after"])
                    or _mate_in_one(self.after) or _mate_threat(self.after))

    @cached_property
    def any_fork(self) -> bool:
        """Some piece forks two or more targets on one of the boards."""
        return any(fork_targets(b, sq) for b in self.boards for sq in b.piece_map())

    @cached_property
    def any_pin(self) -> bool:
        """Some pin exists on one of the boards."""
        return any(find_pins(b) for b in self.boards)


def _is_number(value: object) -> bool:
    """True unless the value is None or NaN."""
    return value is not None and value == value  # False for None and NaN


def _mate_in_one(board: chess.Board) -> bool:
    """The side to move can mate in one."""
    for move in board.legal_moves:
        board.push(move)
        mate = board.is_checkmate()
        board.pop()
        if mate:
            return True
    return False


def _mate_threat(board: chess.Board) -> bool:
    """The side that just moved threatens mate in one (if it could move again)."""
    if board.is_check() or board.is_game_over():
        return False
    board = board.copy()
    board.push(chess.Move.null())
    return _mate_in_one(board)


# ---------------------------------------------------------------------------
# Claim patterns
# ---------------------------------------------------------------------------

PIECE_VALUES_BY_NAME = {PIECE_NAMES[t]: v for t, v in PIECE_VALUES.items()}
PIECE_WORDS = r"(pawn|knight|bishop|rook|queen|exchange|piece|material)s?"
_FILLER = r"\s+(?:[\w'-]+\s+){0,2}?"  # up to 2 words between verb and piece: "the free", "black's"
MATERIAL_VERBS = {
    "wins": r"wins?|winning|won|picks? up|picking up|grabs?|grabbing|nets?|netting|gains?|gaining",
    "loses": r"loses?|losing|lost|drops?|dropping|dropped|hangs?|hanging|hung|gives? away|giving away",
    "sacrifices": r"sacrific\w*|sacs?|sacked",
    "takes": r"takes?|taking|took|captures?|capturing|captured",
}
MATERIAL_PATTERNS = {label: re.compile(rf"\b(?:{verbs}){_FILLER}{PIECE_WORDS}\b", re.IGNORECASE)
                     for label, verbs in MATERIAL_VERBS.items()}
_SUBJECT = re.compile(r"\b(white|black)\b\W+(?:\w+\W+)?$", re.IGNORECASE)  # "Black now wins ..."

QUALITY_WORDS = [
    ("blunder", re.compile(r"\bblunder\w*", re.IGNORECASE)),
    ("mistake", re.compile(r"\b(?:mistake|error|bad move|weak move|poor move)\b", re.IGNORECASE)),
    ("inaccuracy", re.compile(r"\b(?:inaccura\w*|dubious)\b", re.IGNORECASE)),
    ("good", re.compile(r"\b(?:best|strongest|only|good|strong|excellent|great|brilliant|fine) move\b",
                        re.IGNORECASE)),
]
GLYPHS = {"??": "blunder", "?": "mistake", "?!": "inaccuracy", "!": "good", "!!": "good"}  # "!?" = no claim

ESCAPE_CHECK = re.compile(r"\b(?:out of|escap\w* (?:the |a )?|block\w* (?:the |a )?|answer\w* (?:the |a )?)check\b",
                          re.IGNORECASE)
GIVES_CHECK = re.compile(r"\bchecks?\b(?!\s?mate)", re.IGNORECASE)
MATE = re.compile(r"\b(?:check\s?mate\w*|mate[sd]?|mating)\b", re.IGNORECASE)
SAN_MOVE = re.compile(
    r"(?<![\w-])(?:[KQRBN][a-h]?[1-8]?x?[a-h][1-8](?:=?[QRBN])?|[a-h]x[a-h][1-8](?:=?[QRBN])?|O-O(?:-O)?|0-0(?:-0)?)[+#]?(?![\w-])"
)
FORK = re.compile(r"\bfork\w*", re.IGNORECASE)
PIN = re.compile(r"\b(?:un)?pin(?:s|ned|ning)?\b", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Extraction and checking
# ---------------------------------------------------------------------------


def _quality_claims(text: str, pos: Position, thresholds: dict[str, int]) -> list[Claim]:
    """Move-quality claims: a glyph at the start or after the move, and quality words (first occurrence of each label), checked against the centipawn loss."""
    labels: dict[str, str] = {}
    start = re.match(r"\s*(\?\?|\?!|!\?|!!|\?|!)(?=\s|$)", text)
    if start:
        labels.setdefault(GLYPHS.get(start.group(1), ""), start.group(1))
    after_move = re.search(re.escape(pos.move_san.rstrip("+#")) + r"[+#]?(\?\?|\?!|!\?|!!|\?|!)", text)
    if after_move:
        labels.setdefault(GLYPHS.get(after_move.group(1), ""), after_move.group(0))
    for label, pattern in QUALITY_WORDS:
        match = pattern.search(text)
        if match:
            labels.setdefault(label, match.group(0))
    labels.pop("", None)

    # The engine's first choice counts as loss 0: before and after are separate searches,
    # so its measured loss can be noise (seen up to ~75 cp), and it is never an error.
    loss = 0 if pos.features["is_best"] else pos.features["cp_loss"]
    minimum = {"blunder": thresholds["blunder"], "mistake": thresholds["mistake"], "inaccuracy": thresholds["inaccuracy"]}
    claims = []
    for label, words in labels.items():
        correct = loss < thresholds["inaccuracy"] if label == "good" else loss >= minimum[label]
        claims.append(Claim("move_quality", label, words, bool(correct)))
    return claims


def _check_claims(text: str, pos: Position) -> list[Claim]:
    """Check claims: escaping a check (true if the mover was in check) and giving check (true if the move checks)."""
    claims = []
    escape = ESCAPE_CHECK.search(text)
    if escape:
        claims.append(Claim("check", "was_in_check", escape.group(0), pos.before.is_check()))
        text = ESCAPE_CHECK.sub(" ", text)
    gives = GIVES_CHECK.search(text)
    if gives:
        claims.append(Claim("check", "gives_check", gives.group(0), pos.after.is_check()))
    return claims


def _mate_claims(text: str, pos: Position) -> list[Claim]:
    """A mate claim (stalemate words ignored), true if some mate is on the board (Position.any_mate)."""
    match = MATE.search(re.sub(r"\bstale\s?mate\w*", " ", text, flags=re.IGNORECASE))
    return [Claim("mate", "mate", match.group(0), pos.any_mate)] if match else []


def _material_claims(text: str, pos: Position) -> list[Claim]:
    """Material claims (wins, loses, sacrifices, takes, optionally a piece), checked from the claim subject's side against the material change over the engine line."""
    f = pos.features
    change = f["material_after_line"] - f["material_before"]  # mover's point of view
    won, lost = list(f["pieces_won_line"]), list(f["pieces_lost_line"])
    mover_name = "white" if pos.mover else "black"
    claims = []
    for label, pattern in MATERIAL_PATTERNS.items():
        match = pattern.search(text)
        if not match:
            continue
        piece = match.group(1).lower()
        named = piece if piece in ("pawn", "knight", "bishop", "rook", "queen") else None
        subject = _SUBJECT.search(text[: match.start()])
        by_mover = subject is None or subject.group(1).lower() == mover_name
        # From the claim's subject point of view:
        gains, gained, given = (change, won, lost) if by_mover else (-change, lost, won)
        if label == "wins":
            correct = gains > 0 and (named is None or named in gained)
        elif label == "loses":
            correct = gains < 0 and (named is None or named in given)
        elif label == "sacrifices":
            correct = (named in given) if named else any(PIECE_VALUES_BY_NAME[p] >= 3 for p in given)
        else:  # takes
            took = [f["captured_piece"]] if by_mover and isinstance(f["captured_piece"], str) else []
            pool = took + gained
            correct = (named in pool) if named else bool(pool)
        claims.append(Claim("material", label, match.group(0), bool(correct)))
    return claims


def _legal_somewhere(san: str, boards: list[chess.Board]) -> bool:
    """True if the SAN move is legal on one of the boards (0-0 read as O-O)."""
    for board in boards:
        try:
            board.parse_san(san.replace("0", "O"))
            return True
        except ValueError:
            continue
    return False


def _notation_claims(text: str, pos: Position) -> list[Claim]:
    """One claim per distinct SAN move in the text, true if it is legal before the move, after it or after the reply."""
    mentioned = dict.fromkeys(m.group(0) for m in SAN_MOVE.finditer(text))  # unique, in order
    return [Claim("notation", "move", san, _legal_somewhere(san, pos.boards)) for san in mentioned]


def extract_claims(comment: str, previous_fen: str, move_uci: str, features: dict,
                   thresholds: dict[str, int]) -> list[Claim]:
    """All checkable claims of one comment, each with its verdict."""
    pos = Position(previous_fen, move_uci, features)
    claims = (_quality_claims(comment, pos, thresholds) + _check_claims(comment, pos)
              + _mate_claims(comment, pos) + _material_claims(comment, pos) + _notation_claims(comment, pos))
    if FORK.search(comment):
        claims.append(Claim("fork", "fork", FORK.search(comment).group(0), pos.any_fork))
    if PIN.search(comment):
        claims.append(Claim("pin", "pin", PIN.search(comment).group(0), pos.any_pin))
    return claims


def claim_counts(claims: list[Claim]) -> dict[str, int]:
    """Per-kind counts for one comment: n_<kind> claims, ok_<kind> correct ones."""
    counts = {}
    for kind in ALL_KINDS:
        of_kind = [c for c in claims if c.kind == kind]
        counts[f"n_{kind}"] = len(of_kind)
        counts[f"ok_{kind}"] = sum(c.correct for c in of_kind)
    counts["n_main"] = sum(counts[f"n_{k}"] for k in MAIN_KINDS)
    counts["ok_main"] = sum(counts[f"ok_{k}"] for k in MAIN_KINDS)
    counts["ok_verified"] = sum(counts[f"ok_{k}"] for k in VERIFIED_KINDS)
    return counts
