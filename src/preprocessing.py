"""Preprocessing pipeline: raw CSVs -> validated, cleaned, flagged, game-split parquet files.

Steps (each one is a small function so it can be unit-tested):
  1. load_raw            merge the two official CSVs (their split leaks games, we re-split)
  2. add_move_columns    replay every move with python-chess to check legality
  3. parse_concepts      turn the concepts string into a list of names, flag malformed ones
  4. clean_comment       normalise whitespace, split glued words ("thethreat" -> "the threat")
  5. add_comment_columns quality flags (too_short, too_long, no_chess_vocab, chatty, duplicate)

Run the whole pipeline with:  python -m src.preprocessing
"""

import ast
import re
from functools import lru_cache
from pathlib import Path

import chess
import pandas as pd
import wordninja
from wordfreq import zipf_frequency

# ---------------------------------------------------------------------------
# 1. Loading
# ---------------------------------------------------------------------------


def load_raw(raw_dir: str | Path, files: list[str]) -> pd.DataFrame:
    """Read and concatenate the raw CSV files.

    A `source_file` column ("train" / "test") records which official split each row
    came from. We keep it only for analysis: the official split is discarded because
    ~9,300 games appear in both files.
    """
    frames = []
    for name in files:
        frame = pd.read_csv(Path(raw_dir) / name)
        frame["source_file"] = Path(name).stem.removeprefix("chess_")
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


# ---------------------------------------------------------------------------
# 2. Move legality
# ---------------------------------------------------------------------------


def replay_move(previous_fen: str, move_san: str) -> tuple[str, str] | None:
    """Play `move_san` on the position `previous_fen`.

    Returns:
        (resulting FEN, move in UCI notation, e.g. "g1f3"), or None if the move is
        illegal or cannot be parsed in this position.
    """
    board = chess.Board(previous_fen)
    try:
        move = board.parse_san(move_san)  # raises ValueError for illegal/ambiguous moves
    except ValueError:
        return None
    board.push(move)
    return board.fen(), move.uci()


def add_move_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Replay every move and add `move_uci`, `mover` and the `illegal_move` flag.

    A row is flagged illegal if the move cannot be played on `previous_fen`, or if
    playing it does not give exactly `fen`.

    `mover` is the side that played the move. The dataset's `side_to_move` column is
    the side to play AFTER the move, i.e. the opponent of the mover; we add `mover`
    explicitly so later code does not have to remember this.
    """
    df = df.copy()
    replays = [replay_move(p, m) for p, m in zip(df["previous_fen"], df["move_san"])]
    df["move_uci"] = [r[1] if r else None for r in replays]
    df["illegal_move"] = [r is None or r[0] != fen for r, fen in zip(replays, df["fen"])]
    # In a FEN, the second field is the side to move: "w" or "b".
    df["mover"] = df["previous_fen"].str.split().str[1].map({"w": "white", "b": "black"})
    return df


# ---------------------------------------------------------------------------
# 3. Concepts
# ---------------------------------------------------------------------------

# Malformed strings are numpy-array reprs: dicts separated by a newline instead of
# a comma ("[{...}\n {...}]"). This pattern finds those separators.
_NUMPY_SEPARATOR = re.compile(r"\}\s*\n\s*\{")


def parse_concepts(raw: str, repair: bool = False) -> tuple[list[str], bool]:
    """Parse the `concepts` column into a list of concept names.

    The raw value is a Python-literal list of dicts such as
    "[{'name': 'pin', 'validated_by': 'llm', 'temporal': 'actual', 'reasoning': '...'}]".
    We keep only the names; the LLM reasoning text is not needed.

    Args:
        raw: The raw string from the CSV.
        repair: If True, try to fix numpy-style separators before giving up.

    Returns:
        (names, malformed). Malformed rows get an empty list unless `repair`
        succeeds; `malformed` is True whenever the raw string was not valid, so the
        flag still records the problem after a repair.
    """
    names = _literal_concept_names(raw)
    if names is not None:
        return names, False
    if repair:
        names = _literal_concept_names(_NUMPY_SEPARATOR.sub("}, {", raw))
        if names is not None:
            return names, True
    return [], True


def _literal_concept_names(raw: str) -> list[str] | None:
    """Return the concept names in `raw`, or None if it is not a valid list of dicts."""
    try:
        value = ast.literal_eval(raw)  # safe: only evaluates Python literals, never code
    except (ValueError, SyntaxError):
        return None
    if not isinstance(value, list) or not all(isinstance(d, dict) and "name" in d for d in value):
        return None
    return [d["name"] for d in value]


def add_concept_columns(df: pd.DataFrame, repair: bool = False) -> pd.DataFrame:
    """Replace the raw `concepts` string by a list of names plus a `concepts_malformed` flag."""
    df = df.copy()
    parsed = [parse_concepts(raw, repair) for raw in df["concepts"]]
    df["concepts"] = [names for names, _ in parsed]
    df["concepts_malformed"] = [malformed for _, malformed in parsed]
    return df


# ---------------------------------------------------------------------------
# 4. Comment cleaning
# ---------------------------------------------------------------------------

# Chess vocabulary, used (a) to detect comments that talk about chess and (b) to
# protect chess words from the glued-word splitter ("forking" must not become
# "for king"). A token matches if it starts with one of the stems...
CHESS_STEMS = (
    "king", "queen", "rook", "bishop", "knight", "pawn", "piece",
    "check", "castl", "captur", "recaptur", "sacrific", "exchang", "promot", "queening",
    "pinn", "unpin", "fork", "skewer", "discovered", "attack", "threat", "defen", "develop",
    "gambit", "opening", "endgame", "middlegame", "stalemat", "checkmat", "zugzwang",
    "zwischenzug", "fianchett", "outpost", "diagonal", "counterplay", "initiative",
    "tempo", "tempi", "tactic", "blunder", "inaccura", "passant", "isolani", "material",
    "resign", "centre", "center", "doubled", "isolated", "majority", "variation",
    "position", "advantage", "transpos",
)
# ...or is one of these short words (too short to use as a prefix safely: "pin" would
# match "pine", "mate" would match "matey"). "move", "white" and "black" are left out
# on purpose: they also appear in comments that say nothing about the position.
CHESS_WORDS = {
    "pin", "pins", "mate", "mates", "mated", "mating", "sac", "sacs", "sack", "file",
    "files", "rank", "ranks", "square", "squares", "draw", "draws", "drawn", "trade",
    "trades", "traded", "trading", "hanging", "hangs", "passed", "fritz", "stockfish",
}
# Chess notation: squares and SAN moves ("e4", "Nxf7", "exd5+", "e8=Q") and castling.
CHESS_NOTATION = re.compile(
    r"(?<![A-Za-z])(?:[KQRBN]?[a-h]?[1-8]?x?[a-h][1-8](?:=?[QRBN])?[+#]?|[O0]-[O0](?:-[O0])?)"
    r"(?![A-Za-z0-9])"
)

# Real words that the splitter would otherwise break. Found by manually reviewing all
# splits of tokens wordfreq knows, sorted by frequency (see NOTES.md), e.g.
# "annotator" -> "an not at or", "Anand" -> "An and", "thereby" -> "there by".
PROTECTED_WORDS = {
    "gameknot", "onto", "thereby", "therein", "thereof", "thereto", "therefor", "wherein",
    "whereby", "whatnot", "anand", "whoa", "hehe", "annotator", "annotators", "forgo",
    "atone", "justin", "isis", "goin", "doin",
}

# English function words. Pieces of length <= 2 are only accepted from SHORT_WORDS
# (this rejects "affraid" -> "a ff raid"). FUNCTION_WORDS are used for an exception:
# frequent web typos like "ofthe" are in wordfreq, so they look "known", but if a
# token splits entirely into function words it is still split.
SHORT_WORDS = {
    "a", "i", "an", "as", "at", "be", "by", "do", "go", "he", "if", "in", "is", "it",
    "me", "my", "no", "of", "on", "or", "so", "to", "up", "us", "we",
}
FUNCTION_WORDS = SHORT_WORDS | {
    "the", "and", "for", "but", "not", "his", "her", "its", "this", "that", "with",
    "was", "are", "has", "have", "had", "will", "would", "can", "could", "from", "then",
    "than", "there", "they", "them", "you", "your", "our", "all", "any", "one", "out",
    "now", "what", "which", "who", "when", "where", "how", "why", "just", "also", "only",
    "off", "own", "some", "been", "were", "she", "him", "may", "might", "must", "should",
    "does", "did", "very", "too", "more", "most",
}

# Chatty comments: talk about the annotation, the site or the reader rather than the
# position (e.g. "Thanks for reading. Please R&C!", "Time: 32m"). "thanks to" is
# excluded because it usually means "because of" ("weak thanks to the pin").
CHATTY_PATTERNS = re.compile(
    r"\bthanks?\b(?! to\b)|\bthank you\b|\bplease\b|\br ?& ?c\b|\brate\b|\bcomments?\b"
    r"|\benjoy|\bhope you\b|\bhello\b|\bhi\b|\bhey\b|\blol\b|\bhaha|\blmao\b"
    r"|[:;]-?[)(DPp](?!\w)|\btime\s*:|\b\d+\s*(?:m|min|mins|minutes|s|sec|secs|seconds)\b"
    r"|\bgameknot\b|\bannotat|\bblog\b|\bfollowers?\b",
    flags=re.IGNORECASE,
)

_QUOTES = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"'})


def normalise_whitespace(text: str) -> str:
    """Collapse runs of whitespace (spaces, tabs, newlines) to one space and trim.

    Curly quotes are also mapped to straight quotes so that "Black’s" and "Black's"
    are the same string.
    """
    return " ".join(text.translate(_QUOTES).split())


def is_chess_word(word: str) -> bool:
    """True if the lower-cased alphabetic `word` belongs to the chess vocabulary."""
    word = word.lower()
    return word in CHESS_WORDS or word.startswith(CHESS_STEMS)


def has_chess_vocab(text: str) -> bool:
    """True if the comment contains a chess word or a piece of chess notation."""
    if CHESS_NOTATION.search(text):
        return True
    return any(is_chess_word(w) for w in re.findall(r"[A-Za-z]+", text))


def is_chatty(text: str) -> bool:
    """True if the comment matches one of the CHATTY_PATTERNS."""
    return CHATTY_PATTERNS.search(text) is not None


@lru_cache(maxsize=None)
def _zipf(word: str) -> float:
    """English word frequency on the Zipf scale (0 = unseen, ~7 = "the"). Cached."""
    return zipf_frequency(word, "en")


@lru_cache(maxsize=None)
def split_glued_token(token: str, min_len: int, unknown_zipf: float, piece_zipf: float) -> str:
    """Split one purely alphabetic token if it looks like glued words.

    Rules (deliberately conservative: a missed fix costs little, a wrong split
    corrupts a correct word):
      * never touch short tokens, ALL-CAPS tokens (acronyms) or protected/chess words;
      * a token that wordfreq knows (zipf >= unknown_zipf) is a real word and is kept,
        except if wordninja splits it entirely into function words ("ofthe");
      * otherwise accept wordninja's split only if every piece is a frequent word
        (or a chess word), and pieces of 1-2 letters are common function words.
    The original capitalisation is kept by slicing the original token.

    Examples: "thethreat" -> "the threat", "WhenBlack" -> "When Black",
    "forking" -> "forking", "Najdorf" -> "Najdorf", "affraid" -> "affraid".
    """
    lower = token.lower()
    if len(token) < min_len or token.isupper() or lower in PROTECTED_WORDS:
        return token
    # Real chess words ("forking", "counterplay") are protected. Glued strings that
    # merely start with a chess stem ("pawnson") are unknown to wordfreq, so not protected.
    if is_chess_word(lower) and _zipf(lower) > 0:
        return token
    pieces = wordninja.split(lower)
    if len(pieces) < 2 or "".join(pieces) != lower:
        return token

    if _zipf(lower) >= unknown_zipf:
        accept = all(p in FUNCTION_WORDS for p in pieces)
    else:
        accept = all(
            p in SHORT_WORDS if len(p) <= 2 else (_zipf(p) >= piece_zipf or is_chess_word(p))
            for p in pieces
        )
    if not accept:
        return token

    # Cut the original token at the piece boundaries to keep its capital letters.
    out, start = [], 0
    for piece in pieces:
        out.append(token[start : start + len(piece)])
        start += len(piece)
    return " ".join(out)


# Leading/trailing punctuation around a whitespace token, e.g. '("thethreat!)'.
_TOKEN_PARTS = re.compile(r"^(\W*)(.*?)(\W*)$")


def fix_glued_words(text: str, min_len: int = 4, unknown_zipf: float = 1.0, piece_zipf: float = 3.0) -> str:
    """Split glued words in a comment, leaving everything that is not a plain word untouched.

    Only tokens made of letters (after stripping surrounding punctuation) are
    candidates, so chess notation such as "Nxf7", "O-O" or "e4" is never changed.
    """
    tokens = []
    for token in text.split(" "):
        lead, core, trail = _TOKEN_PARTS.match(token).groups()
        if core.isascii() and core.isalpha():
            core = split_glued_token(core, min_len, unknown_zipf, piece_zipf)
        tokens.append(lead + core + trail)
    return " ".join(tokens)


def clean_comment(text: str, cleaning_cfg: dict) -> str:
    """Full cleaning of one comment: whitespace normalisation, then glued-word fixing."""
    text = normalise_whitespace(text)
    if cleaning_cfg["fix_glued_words"]:
        g = cleaning_cfg["glued"]
        text = fix_glued_words(text, g["min_token_len"], g["unknown_zipf"], g["piece_zipf"])
    return text


# ---------------------------------------------------------------------------
# 5. Quality flags (we flag, we never delete)
# ---------------------------------------------------------------------------

FLAG_COLUMNS = ["illegal_move", "too_short", "too_long", "no_chess_vocab", "chatty", "duplicate"]


def add_comment_columns(df: pd.DataFrame, cleaning_cfg: dict) -> pd.DataFrame:
    """Add `comment_raw`, the cleaned `comment`, `n_words` and the comment flags.

    The raw text is kept so we can later compare training on raw vs clean data.
    """
    df = df.rename(columns={"comment": "comment_raw"})
    df["comment"] = [clean_comment(c, cleaning_cfg) for c in df["comment_raw"]]
    df["n_words"] = df["comment"].str.split().str.len()
    df["too_short"] = df["n_words"] < cleaning_cfg["min_words"]
    df["too_long"] = df["n_words"] > cleaning_cfg["max_words"]
    df["no_chess_vocab"] = ~df["comment"].map(has_chess_vocab)
    df["chatty"] = df["comment"].map(is_chatty)
    df["duplicate"] = flag_duplicates(df)
    return df


def flag_duplicates(df: pd.DataFrame) -> pd.Series:
    """Flag every repeat of a comment text except one canonical occurrence.

    Texts are compared case-insensitively. The kept occurrence is the first one in
    (game_id, move_number, mover) order, a unique key, so the result does not depend
    on the order of the input rows.
    """
    key = df["comment"].str.lower()
    order = df.sort_values(["game_id", "move_number", "mover"]).index
    return key.loc[order].duplicated(keep="first").reindex(df.index)
