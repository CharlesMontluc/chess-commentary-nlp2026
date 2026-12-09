"""Stockfish features for every (position, move) in the dataset.

Two layers, so that most of the logic can be tested without an engine:
  * analyse_positions: run Stockfish once per unique FEN (parallel, cached in chunks so an
    interrupted run can resume). Output per FEN: evaluation, mate distance, best line.
  * move_features: pure function. From the analyses of the position before and after a
    move it computes what the commentary talks about: evaluation change, move quality,
    material won/lost along the engine line, checks, captures, forks and pins.

Conventions (also in NOTES.md):
  * Every score is from the point of view of the side that played the move ("mover").
  * Scores are clipped to +/- mate_cp centipawns (1000), and a forced mate counts as
    +/- mate_cp. `mate_*` keeps the signed distance to mate (positive = mover mates).
  * cp_loss = max(0, eval_before - eval_after): how much worse the move is than the
    engine's best move. Move class: best (engine's move), good, inaccuracy (>= 50),
    mistake (>= 100), blunder (>= 300).

Run with:  python -m src.engine_features
"""

import argparse
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

import chess
import chess.engine
import pandas as pd

from src.utils import DEFAULT_CONFIG, REPO_ROOT, load_config

PIECE_VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 100}
PIECE_NAMES = {chess.PAWN: "pawn", chess.KNIGHT: "knight", chess.BISHOP: "bishop",
               chess.ROOK: "rook", chess.QUEEN: "queen", chess.KING: "king"}


@dataclass
class Analysis:
    """Engine result for one position, from the point of view of the side to move."""

    cp: int  # clipped centipawn score
    mate: int | None  # moves to mate: > 0 side to move mates, < 0 it gets mated, 0 = mated now
    pv: list[str]  # best line in UCI notation (empty for finished games)


# ---------------------------------------------------------------------------
# 1. Running the engine
# ---------------------------------------------------------------------------

_ENGINE: chess.engine.SimpleEngine | None = None  # one engine per worker process
_LIMIT: chess.engine.Limit | None = None


def _start_engine(path: str, depth: int, threads: int, hash_mb: int) -> None:
    """Worker initialiser: open one Stockfish process and keep it for all positions."""
    global _ENGINE, _LIMIT
    _ENGINE = chess.engine.SimpleEngine.popen_uci(path)
    _ENGINE.configure({"Threads": threads, "Hash": hash_mb})
    _LIMIT = chess.engine.Limit(depth=depth)


def analyse_fen(fen: str, mate_cp: int = 1000) -> Analysis:
    """Analyse one position with the worker's engine.

    Finished games are handled without the engine (it returns no line for them).
    `game=object()` starts a new game for every call, which clears the engine's hash
    table: the result then does not depend on which positions were analysed before.
    """
    board = chess.Board(fen)
    if board.is_checkmate():
        return Analysis(cp=-mate_cp, mate=0, pv=[])
    if board.is_game_over():  # stalemate, insufficient material, ...
        return Analysis(cp=0, mate=None, pv=[])
    info = _ENGINE.analyse(board, _LIMIT, game=object())
    score = info["score"].pov(board.turn)
    cp = max(-mate_cp, min(mate_cp, score.score(mate_score=100_000)))
    return Analysis(cp=cp, mate=score.mate(), pv=[m.uci() for m in info.get("pv", [])[:8]])


def _analyse_chunk(args: tuple[list[str], int]) -> list[dict]:
    """Analyse a chunk of FENs in one worker process: one feature dict per FEN."""
    fens, mate_cp = args
    return [{"fen": f, **vars(analyse_fen(f, mate_cp))} for f in fens]


def analyse_positions(fens: list[str], engine_cfg: dict, chunk_size: int = 2000) -> pd.DataFrame:
    """Analyse every FEN, in parallel, caching each chunk of results as a parquet file.

    An interrupted run can be restarted: finished chunks are read back from the cache.
    The cache is only valid for the same list of FENs and engine settings.
    """
    cache = REPO_ROOT / engine_cfg["cache_dir"]
    cache.mkdir(parents=True, exist_ok=True)
    chunks = [fens[i : i + chunk_size] for i in range(0, len(fens), chunk_size)]
    todo = [i for i in range(len(chunks)) if not (cache / f"chunk_{i:04d}.parquet").exists()]
    print(f"{len(fens):,} positions in {len(chunks)} chunks, {len(todo)} to analyse")

    init_args = (engine_cfg["path"], engine_cfg["depth"], engine_cfg["threads"], engine_cfg["hash_mb"])
    with Pool(engine_cfg["workers"], initializer=_start_engine, initargs=init_args) as pool:
        for i in todo:
            # Split each chunk again so that all workers share it.
            parts = [(chunks[i][j :: engine_cfg["workers"]], engine_cfg["mate_cp"]) for j in range(engine_cfg["workers"])]
            rows = [row for part in pool.map(_analyse_chunk, parts) for row in part]
            pd.DataFrame(rows).to_parquet(cache / f"chunk_{i:04d}.parquet", index=False)
            print(f"  chunk {i + 1}/{len(chunks)} done")
    return pd.concat([pd.read_parquet(cache / f"chunk_{i:04d}.parquet") for i in range(len(chunks))], ignore_index=True)


# ---------------------------------------------------------------------------
# 2. Board helpers (pure python-chess, no engine)
# ---------------------------------------------------------------------------


def material_balance(board: chess.Board, color: chess.Color) -> int:
    """Material of `color` minus material of the opponent (pawn = 1, ..., queen = 9)."""
    total = 0
    for piece_type in (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
        value = PIECE_VALUES[piece_type]
        total += value * (len(board.pieces(piece_type, color)) - len(board.pieces(piece_type, not color)))
    return total


_DIRECTIONS = {
    chess.BISHOP: [(1, 1), (1, -1), (-1, 1), (-1, -1)],
    chess.ROOK: [(1, 0), (-1, 0), (0, 1), (0, -1)],
}
_DIRECTIONS[chess.QUEEN] = _DIRECTIONS[chess.BISHOP] + _DIRECTIONS[chess.ROOK]


def find_pins(board: chess.Board) -> list[dict]:
    """All pins on the board, absolute (to the king) and relative (to a more valuable piece).

    A pin: a bishop, rook or queen looks along a line at an enemy piece, and behind that
    piece (on the same line, nothing in between) stands the enemy king (absolute pin) or a
    more valuable enemy rook or queen (relative pin). A pawn "pinned" to a knight or bishop
    is not counted: it fits the geometry but is not what commentators call a pin, and it
    is so common that almost every position would contain a "pin".
    Returns dicts with the pinning side and the names of the pinned and shielded pieces.
    """
    pins = []
    for square, piece in board.piece_map().items():
        if piece.piece_type not in _DIRECTIONS:
            continue
        for d_file, d_rank in _DIRECTIONS[piece.piece_type]:
            hits = []  # the first two pieces met along this line
            file, rank = chess.square_file(square) + d_file, chess.square_rank(square) + d_rank
            while 0 <= file < 8 and 0 <= rank < 8 and len(hits) < 2:
                other = board.piece_at(chess.square(file, rank))
                if other:
                    hits.append(other)
                file, rank = file + d_file, rank + d_rank
            if (len(hits) == 2 and all(h.color != piece.color for h in hits)
                    and hits[1].piece_type in (chess.KING, chess.QUEEN, chess.ROOK)
                    and PIECE_VALUES[hits[1].piece_type] > PIECE_VALUES[hits[0].piece_type]):
                pins.append({"by": "white" if piece.color else "black",
                             "pinned": PIECE_NAMES[hits[0].piece_type], "to": PIECE_NAMES[hits[1].piece_type]})
    return pins


def fork_targets(board: chess.Board, square: chess.Square) -> list[str]:
    """Pieces forked by the piece on `square`: it attacks two or more enemy pieces that are
    the king, more valuable than the attacker, or undefended. Empty list if not a fork."""
    attacker = board.piece_at(square)
    if attacker is None:
        return []
    targets = []
    for target_sq in board.attacks(square):
        target = board.piece_at(target_sq)
        if target is None or target.color == attacker.color or target.piece_type == chess.PAWN:
            continue
        undefended = not board.is_attacked_by(target.color, target_sq)
        if (target.piece_type == chess.KING or undefended
                or PIECE_VALUES[target.piece_type] > PIECE_VALUES[attacker.piece_type]):
            targets.append(PIECE_NAMES[target.piece_type])
    return sorted(targets) if len(targets) >= 2 else []


# ---------------------------------------------------------------------------
# 3. Features of one move
# ---------------------------------------------------------------------------


def move_class(cp_loss: int, is_best: bool, thresholds: dict[str, int]) -> str:
    """Quality label of a move from its centipawn loss."""
    if is_best:
        return "best"
    if cp_loss >= thresholds["blunder"]:
        return "blunder"
    if cp_loss >= thresholds["mistake"]:
        return "mistake"
    if cp_loss >= thresholds["inaccuracy"]:
        return "inaccuracy"
    return "good"


def move_features(previous_fen: str, move_uci: str, before: Analysis, after: Analysis,
                  engine_cfg: dict) -> dict:
    """All features of one move. Scores are from the mover's point of view.

    Args:
        previous_fen: Position before the move.
        move_uci: The move played.
        before: Engine analysis of the position before the move (mover to play).
        after: Engine analysis of the position after the move (opponent to play).
        engine_cfg: The `engine` section of the config (mate_cp, pv_plies, thresholds).
    """
    board = chess.Board(previous_fen)
    mover = board.turn
    move = chess.Move.from_uci(move_uci)
    moved_piece = board.piece_at(move.from_square)
    captured = board.piece_at(move.to_square) or (
        chess.Piece(chess.PAWN, not mover) if board.is_en_passant(move) else None)
    pins_before = find_pins(board)
    material_before = material_balance(board, mover)
    is_castling = board.is_castling(move)
    board.push(move)

    # Scores after the move are from the opponent's view: flip the sign for the mover.
    eval_before, eval_after = before.cp, -after.cp
    mate_after = None if after.mate is None else -after.mate
    is_best = bool(before.pv) and before.pv[0] == move_uci
    cp_loss = max(0, eval_before - eval_after)

    # Follow the engine's best reply line to see which pieces each side loses.
    line = board.copy()
    lost, won = [], [PIECE_NAMES[captured.piece_type]] if captured else []
    for uci in after.pv[: engine_cfg["pv_plies"]]:
        reply = chess.Move.from_uci(uci)
        if not line.is_legal(reply):
            break
        taken = line.piece_at(reply.to_square) or (
            chess.Piece(chess.PAWN, not line.turn) if line.is_en_passant(reply) else None)
        if taken:
            (lost if taken.color == mover else won).append(PIECE_NAMES[taken.piece_type])
        line.push(reply)

    pins_after = find_pins(board)
    mover_name = "white" if mover else "black"
    return {
        "moved_piece": PIECE_NAMES[moved_piece.piece_type],
        "is_capture": captured is not None,
        "captured_piece": PIECE_NAMES[captured.piece_type] if captured else None,
        "is_castling": is_castling,
        "is_promotion": move.promotion is not None,
        "gives_check": board.is_check(),
        "is_checkmate": board.is_checkmate(),
        "is_stalemate": board.is_stalemate(),
        "eval_before": eval_before,
        "eval_after": eval_after,
        "mate_before": before.mate,
        "mate_after": mate_after,
        "cp_loss": cp_loss,
        "is_best": is_best,
        "move_class": move_class(cp_loss, is_best, engine_cfg["thresholds"]),
        "best_move_uci": before.pv[0] if before.pv else None,
        "best_move_san": chess.Board(previous_fen).san(chess.Move.from_uci(before.pv[0])) if before.pv else None,
        "reply_uci": after.pv[0] if after.pv else None,
        "pv_after": after.pv,
        "material_before": material_before,
        "material_after_move": material_balance(board, mover),
        "material_after_line": material_balance(line, mover),
        "pieces_won_line": won,
        "pieces_lost_line": lost,
        "fork_targets": fork_targets(board, move.to_square),
        "pins_before": len(pins_before),
        "pins_after": len(pins_after),
        "pins_by_mover_after": sum(p["by"] == mover_name for p in pins_after),
    }


# ---------------------------------------------------------------------------
# 4. Whole dataset
# ---------------------------------------------------------------------------

KEY = ["game_id", "move_number", "mover"]


def build_engine_features(config: dict) -> pd.DataFrame:
    """Analyse every position of the processed dataset and return one feature row per move."""
    from src.preprocessing import SPLITS, load_split  # local import: avoids a cycle at import time

    rows = pd.concat([load_split(s, clean=False, config=config) for s in SPLITS], ignore_index=True)
    rows = rows[KEY + ["previous_fen", "fen", "move_uci"]]
    fens = sorted(set(rows["previous_fen"]) | set(rows["fen"]))  # sorted: same chunks every run
    analyses = analyse_positions(fens, config["engine"])
    by_fen = {r.fen: Analysis(int(r.cp), None if pd.isna(r.mate) else int(r.mate), list(r.pv))
              for r in analyses.itertuples()}

    features = [move_features(r.previous_fen, r.move_uci, by_fen[r.previous_fen], by_fen[r.fen], config["engine"])
                for r in rows.itertuples()]
    return pd.concat([rows[KEY].reset_index(drop=True), pd.DataFrame(features)], axis=1)


def main() -> None:
    """Command-line entry point: write data/processed/engine_features.parquet."""
    parser = argparse.ArgumentParser(description="Compute Stockfish features for every move.")
    parser.add_argument("--config", default=DEFAULT_CONFIG, type=Path)
    config = load_config(parser.parse_args().config)
    features = build_engine_features(config)
    out = REPO_ROOT / config["engine"]["output"]
    features.to_parquet(out, index=False)
    print(f"{len(features):,} rows -> {out}")
    print(features["move_class"].value_counts(normalize=True).round(3).to_string())


if __name__ == "__main__":
    main()
