"""The logic of the demo app (app.py): from a position (FEN) and a move (SAN) to a comment,
with the Stockfish features, the factuality checker's verdict per claim, and timings.

Kept out of app.py so it can be tested without Streamlit. The comment comes from a local
checkpoint folder (a `best/` folder of src/train.py: Flan-T5, or Qwen LoRA adapters) or, when
none is given, from the template baseline. Models run on the CPU; a GPU only when DEMO_DEVICE
asks for it (cuda), and never the Mac GPU (MPS): flan-t5-base and Qwen do not fit next to
the rest in 8 GB of shared memory.
"""

import json
import os
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

import chess
import chess.engine

from src.baselines import template
from src.engine_features import Analysis, move_features
from src.factuality import MAIN_KINDS, SEPARATE_KINDS, VERIFIED_KINDS, extract_claims
from src.inputs import build_source

# Example positions (constructed, not from the dataset): (label, FEN, move in SAN)
EXAMPLES = [
    ("Opening: develops a knight", "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2", "Nf3"),
    ("Mate in one (Scholar's mate)", "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4", "Qxf7#"),
    ("Blunder: the queen can be taken (1.e4 d5 2.Qg4??)", "rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq d6 0 2", "Qg4"),
    ("Knight fork of king and rook", "r3k3/8/8/1N6/8/8/8/4K3 w q - 0 1", "Nc7+"),
    ("Pin: the bishop pins the knight to the queen (3...Bg4)", "rnbqkbnr/ppp2ppp/3p4/4p3/3PP3/5N2/PPP2PPP/RNBQKB1R b KQkq - 0 3", "Bg4"),
]


class InputError(ValueError):
    """A problem with the user's input, shown as is in the app."""


# ---------------------------------------------------------------------------
# Input
# ---------------------------------------------------------------------------


def parse_position(fen: str) -> chess.Board:
    """The board of a FEN, or an InputError saying what is wrong."""
    fen = " ".join(fen.split())
    if not fen:
        raise InputError("Enter a position (FEN) or choose an example.")
    try:
        board = chess.Board(fen)
    except ValueError as error:
        raise InputError(f"Invalid FEN: {error}. Expected 6 fields, e.g. "
                         "'rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1'.") from None
    status = board.status()
    if status != chess.STATUS_VALID:
        problems = [name.lower().replace("_", " ") for name, flag in chess.Status.__members__.items()
                    if flag and flag in status and name not in ("VALID",)]
        raise InputError("Impossible position: " + ", ".join(problems) + ".")
    if board.is_game_over():
        raise InputError(f"The game is already over in this position ({board.result()}): there is no move to comment.")
    return board


def parse_move(board: chess.Board, san: str) -> chess.Move:
    """The move given in SAN (e.g. Nf3, exd5, O-O, e8=Q), or an InputError."""
    san = san.strip()
    if not san:
        raise InputError("Enter a move in SAN, e.g. Nf3, exd5, O-O.")
    side = "White" if board.turn == chess.WHITE else "Black"
    try:
        return board.parse_san(san)
    except chess.IllegalMoveError:
        raise InputError(f"'{san}' is not legal here ({side} to move). Legal moves: "
                         + ", ".join(sorted(board.san(m) for m in board.legal_moves)) + ".") from None
    except chess.AmbiguousMoveError:
        raise InputError(f"'{san}' is ambiguous: say which piece moves, e.g. Nbd2 or R1e2.") from None
    except chess.InvalidMoveError:
        raise InputError(f"'{san}' is not a move in SAN (examples: Nf3, exd5, O-O, e8=Q).") from None


# ---------------------------------------------------------------------------
# Stockfish features
# ---------------------------------------------------------------------------


DEBIAN_STOCKFISH = "/usr/games/stockfish"  # apt's location, not on PATH (Streamlit Community Cloud)


def stockfish_path(engine_cfg: dict) -> str:
    """The Stockfish binary: STOCKFISH_PATH, else the config's (on PATH by default), else
    Debian's /usr/games/stockfish if it exists."""
    if os.environ.get("STOCKFISH_PATH"):
        return os.environ["STOCKFISH_PATH"]
    configured = engine_cfg["path"]
    if shutil.which(configured) is None and Path(DEBIAN_STOCKFISH).is_file():
        return DEBIAN_STOCKFISH
    return configured


def open_engine(engine_cfg: dict) -> chess.engine.SimpleEngine:
    """A Stockfish process with the settings used for the dataset (1 thread, fixed hash)."""
    path = stockfish_path(engine_cfg)
    try:
        engine = chess.engine.SimpleEngine.popen_uci(path)
    except (FileNotFoundError, PermissionError, chess.engine.EngineError) as error:
        raise RuntimeError(f"Stockfish not found or not runnable at '{path}' ({error}). Install it "
                           "(brew install stockfish / apt install stockfish) or set STOCKFISH_PATH.") from None
    engine.configure({"Threads": engine_cfg["threads"], "Hash": engine_cfg["hash_mb"]})
    return engine


def analyse(engine: chess.engine.SimpleEngine, fen: str, engine_cfg: dict) -> Analysis:
    """Stockfish's analysis of one position, as for the dataset (src/engine_features.analyse_fen):
    fixed depth, fresh hash table, score clipped to +/- mate_cp, from the side to move."""
    board, mate_cp = chess.Board(fen), engine_cfg["mate_cp"]
    if board.is_checkmate():
        return Analysis(cp=-mate_cp, mate=0, pv=[])
    if board.is_game_over():
        return Analysis(cp=0, mate=None, pv=[])
    info = engine.analyse(board, chess.engine.Limit(depth=engine_cfg["depth"]), game=object())
    score = info["score"].pov(board.turn)
    cp = max(-mate_cp, min(mate_cp, score.score(mate_score=100_000)))
    return Analysis(cp=cp, mate=score.mate(), pv=[m.uci() for m in info.get("pv", [])[:8]])


def move_row(board: chess.Board, move: chess.Move, engine: chess.engine.SimpleEngine, engine_cfg: dict) -> dict:
    """A row like a dataset example (position, move, Stockfish features). The dataset's concept
    annotations do not exist for a new position: the concepts list is empty (as for 64% of the
    training rows), so the input says "concepts: none"."""
    fen = board.fen()
    after = board.copy()
    after.push(move)
    features = move_features(fen, move.uci(), analyse(engine, fen, engine_cfg),
                              analyse(engine, after.fen(), engine_cfg), engine_cfg)
    return {**features, "previous_fen": fen, "move_uci": move.uci(), "move_san": board.san(move), "concepts": []}


def engine_best_move(engine: chess.engine.SimpleEngine, board: chess.Board, engine_cfg: dict) -> str | None:
    """Stockfish's first choice in the position, in SAN (same depth as the features)."""
    pv = analyse(engine, board.fen(), engine_cfg).pv
    return board.san(chess.Move.from_uci(pv[0])) if pv else None


def legal_moves_san(board: chess.Board) -> list[str]:
    """The legal moves in SAN: pieces first (K, Q, R, B, N), then castling and pawn moves,
    alphabetical inside each group, so a move is easy to find in a list."""
    order = {"K": 0, "Q": 1, "R": 2, "B": 3, "N": 4, "O": 5}
    return sorted((board.san(m) for m in board.legal_moves), key=lambda s: (order.get(s[0], 6), s))


# ---------------------------------------------------------------------------
# Comment generators
# ---------------------------------------------------------------------------


@dataclass
class Commenter:
    """Writes a comment for a row: a trained checkpoint, or the template baseline."""

    name: str
    description: str
    size: str
    model: object = None
    tokenizer: object = None
    settings: dict = field(default_factory=dict)
    device: str = "cpu"
    decoding: str = ""  # model.generate settings by name (demo_generation); empty for the template

    def comment(self, row: dict) -> str:
        """The comment for one row: the template's, or the model's from the row's input text."""
        if self.model is None:
            return template.generate(row)
        import torch

        from src.train import generate_comments

        source = build_source(row, self.settings["inputs"]["engine_features"], self.settings["inputs"]["concepts"])
        return generate_comments(self.model, self.tokenizer, [source], self.settings, torch.device(self.device), None)[0]


def demo_device() -> str:
    """cpu, or cuda if DEMO_DEVICE=cuda and a CUDA GPU exists. Never the Mac GPU (MPS)."""
    wanted = os.environ.get("DEMO_DEVICE", "cpu").lower()
    if wanted == "mps":
        raise RuntimeError("DEMO_DEVICE=mps is refused: the models are run on the CPU on a Mac.")
    if wanted == "cuda":
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    return "cpu"


def folder_size_mb(folder: Path) -> float:
    """Total size of the files in a folder, in MB."""
    return sum(f.stat().st_size for f in folder.rglob("*") if f.is_file()) / 1e6


def demo_generation(config: dict) -> tuple[str, dict]:
    """The demo's decoding: demo.decoding (a name in evaluation.decodings; greedy_nr3, for
    readability), else training.generation (greedy, the reported system)."""
    name = config.get("demo", {}).get("decoding")
    if not name:
        return "greedy", config["training"]["generation"]
    decodings = config["evaluation"]["decodings"]
    if name not in decodings:
        raise SystemExit(f"demo.decoding {name!r} is not one of evaluation.decodings: {list(decodings)}")
    return name, decodings[name]


def is_hub_id(checkpoint: str) -> bool:
    """A Hugging Face model id ("user/repo") that is not a local path."""
    parts = checkpoint.split("/")
    return (len(parts) == 2 and all(parts) and not checkpoint.startswith((".", "~"))
            and not Path(checkpoint).expanduser().exists())


def hub_folder(repo_id: str) -> Path:
    """The local copy of a Hub model repo (downloaded once into the Hugging Face cache)."""
    from huggingface_hub import snapshot_download

    try:
        return Path(snapshot_download(repo_id, allow_patterns=["*.json", "*.safetensors"]))
    except Exception as error:  # network, missing or private repo
        raise InputError(f"Could not download {repo_id} from the Hugging Face Hub ({error}).") from None


def load_commenter(checkpoint: str | Path | None, config: dict) -> Commenter:
    """The template baseline (no checkpoint), a local checkpoint folder (best/ of a run), or a
    Hugging Face model id ("user/repo", downloaded to the cache). The run's settings (inputs,
    token limits, model kind) come from the run's config.json next to the folder, else from the
    current training config; decoding: demo_generation."""
    if not checkpoint:
        return Commenter("template", "Template baseline: rules over the Stockfish features (no model).",
                         "0 parameters (rule-based)")
    hub_id = str(checkpoint) if is_hub_id(str(checkpoint)) else ""
    folder = hub_folder(hub_id) if hub_id else Path(checkpoint).expanduser()
    if not folder.is_dir():
        raise InputError(f"Checkpoint folder not found: {folder}")
    if not any(folder.glob("*.safetensors")):
        raise InputError(f"No model weights (*.safetensors) in {folder}: give a best/ folder of a training run.")
    run_config = folder.parent / "config.json"
    saved = json.loads(run_config.read_text()) if run_config.exists() and not hub_id else {}
    if "inputs" not in saved:  # e.g. only the best/ files were copied
        saved = dict(config["training"])
    decoding, generation = demo_generation(config)
    settings = {**saved, "generation": generation}

    from src.train import load_model

    device = demo_device()
    model, tokenizer = load_model(folder, settings, trainable=False)
    model.to(device).eval()
    n_params = sum(p.numel() for p in model.parameters())
    name = hub_id or (folder.parent.name if folder.name == "best" else folder.name)
    return Commenter(name, f"Checkpoint {hub_id or folder} ({settings['model']}, {device})",
                     f"{n_params / 1e6:,.1f} M parameters, {folder_size_mb(folder):,.0f} MB on disk",
                     model, tokenizer, settings, device, decoding)


# ---------------------------------------------------------------------------
# Checker
# ---------------------------------------------------------------------------


def reported_as(kind: str) -> str:
    """How a claim kind counts in the metric: main metric, counted only if verified true, or reported separately."""
    if kind in MAIN_KINDS:
        return "main metric"
    if kind in VERIFIED_KINDS:
        return "counted only if verified true"
    return "reported separately"


def check_comment(comment: str, row: dict, thresholds: dict) -> list[dict]:
    """The factuality checker's verdict on each claim of the comment."""
    claims = extract_claims(comment, row["previous_fen"], row["move_uci"], row, thresholds)
    return [{"words": c.text, "kind": c.kind, "type": c.label,
             "verdict": "true" if c.correct else "false", "reported as": reported_as(c.kind)} for c in claims]


def claim_colour(claim: dict) -> str:
    """How the app colours a claim: "true" (verified true), "false" (a false claim counted by the
    metric), or "uncounted" (a check, mate or material claim the checker calls false: not
    counted, since such verdicts were mostly words that are not claims, NOTES.md)."""
    if claim["verdict"] == "true":
        return "true"
    return "uncounted" if claim["kind"] in VERIFIED_KINDS else "false"


def highlight_spans(comment: str, claims: list[dict]) -> list[tuple[str, dict | None]]:
    """The comment cut into pieces, each with the claim it belongs to (None for plain text).
    Each claim's words are found in the comment (case-insensitive, first free occurrence)."""
    taken: list[tuple[int, int, dict]] = []
    lower = comment.lower()
    for claim in claims:
        words, start = claim["words"].lower(), 0
        while words and (pos := lower.find(words, start)) >= 0:
            end = pos + len(words)
            if all(end <= a or pos >= b for a, b, _ in taken):
                taken.append((pos, end, claim))
                break
            start = pos + 1
    pieces, at = [], 0
    for pos, end, claim in sorted(taken, key=lambda x: x[0]):
        if pos > at:
            pieces.append((comment[at:pos], None))
        pieces.append((comment[pos:end], claim))
        at = end
    if at < len(comment):
        pieces.append((comment[at:], None))
    return pieces


@dataclass
class Result:
    """Everything the page shows for one move: features row, model input, comment, checked claims and timings."""
    row: dict
    source: str
    comment: str
    claims: list[dict]
    engine_seconds: float
    generation_seconds: float


def comment_row(row: dict, commenter: Commenter, config: dict) -> tuple[str, list[dict], float]:
    """A commenter's comment on an analysed move, the checker's verdicts, and the generation time."""
    start = time.perf_counter()
    comment = commenter.comment(row)
    seconds = time.perf_counter() - start
    return comment, check_comment(comment, row, config["engine"]["thresholds"]), seconds


def comment_move(fen: str, san: str, commenter: Commenter, engine: chess.engine.SimpleEngine, config: dict) -> Result:
    """Everything the app shows for one move. Raises InputError for invalid input."""
    board = parse_position(fen)
    move = parse_move(board, san)
    start = time.perf_counter()
    row = move_row(board, move, engine, config["engine"])
    engine_seconds = time.perf_counter() - start
    comment, claims, generation_seconds = comment_row(row, commenter, config)
    inputs = commenter.settings.get("inputs", {"engine_features": True, "concepts": True})
    return Result(row, build_source(row, inputs["engine_features"], inputs["concepts"]), comment, claims,
                  engine_seconds, generation_seconds)


def feature_table(row: dict) -> list[tuple[str, str]]:
    """The Stockfish features of a move, as (name, value) lines for display."""
    def score(cp, mate):
        """An evaluation as text: mate information if there is a mate, else pawns with a sign."""
        if mate is not None:
            return "mate delivered" if mate == 0 else (f"mover mates in {mate}" if mate > 0 else f"mover gets mated in {-mate}")
        return f"{cp / 100:+.2f}"

    names = lambda xs: ", ".join(xs) if xs else "none"
    return [
        ("Move class", f"{row['move_class']} (centipawn loss {row['cp_loss']}; engine's first choice: "
                       f"{'yes' if row['is_best'] else 'no'})"),
        ("Evaluation before -> after (mover's view)",
         f"{score(row['eval_before'], row['mate_before'])} -> {score(row['eval_after'], row['mate_after'])}"),
        ("Engine's best move", row["best_move_san"] or "-"),
        ("Capture", row["captured_piece"] or "no"),
        ("Check / checkmate", f"{'yes' if row['gives_check'] else 'no'} / {'yes' if row['is_checkmate'] else 'no'}"),
        ("Material (mover - opponent)", f"before {row['material_before']}, after the move {row['material_after_move']}, "
                                        f"after the engine line {row['material_after_line']}"),
        ("Won / lost along the engine line", f"won: {names(row['pieces_won_line'])}; lost: {names(row['pieces_lost_line'])}"),
        ("Fork by the moved piece", names(row["fork_targets"])),
        ("Pins", f"before {row['pins_before']}, after {row['pins_after']} ({row['pins_by_mover_after']} by the mover)"),
    ]
