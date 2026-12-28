"""Move parsing and Stockfish reward functions for LLM and decision-model RL."""
from __future__ import annotations

import atexit
import os
import re
import sys
from pathlib import Path
from typing import Optional, Tuple

import chess
import chess.engine

from .stockfish import PositionAnalysisCache, make_limit

_analyst: Optional[chess.engine.SimpleEngine] = None
_atexit_registered: bool = False


def _find_stockfish_binary(path: Optional[str] = None) -> Path:
    if path:
        p = Path(path)
        if p.exists():
            return p
    base = Path("./stockfish")
    candidate = base / ("stockfish.exe" if (sys.platform == "win32" or os.name == "nt") else "stockfish")
    if candidate.exists():
        return candidate
    if base.exists():
        for p in sorted(base.iterdir()):
            if p.name.lower().startswith("stockfish") and p.is_file():
                if sys.platform == "win32" and p.suffix.lower() == ".exe":
                    return p
                if sys.platform != "win32" and not p.suffix:
                    return p
    raise FileNotFoundError(
        f"Stockfish binary not found in {base.resolve()}. Run setup_stockfish.sh first."
    )


def _close_analyst() -> None:
    global _analyst
    if _analyst is not None:
        try:
            _analyst.quit()
        except Exception:
            pass
        _analyst = None


def _get_analyst(path: Optional[str] = None) -> chess.engine.SimpleEngine:
    global _analyst, _atexit_registered
    if _analyst is None:
        binary = _find_stockfish_binary(path)
        _analyst = chess.engine.SimpleEngine.popen_uci(str(binary))
        if not _atexit_registered:
            atexit.register(_close_analyst)
            _atexit_registered = True
    return _analyst


def get_analyst(path: Optional[str] = None) -> chess.engine.SimpleEngine:
    """Public accessor for the fallback module-level Stockfish analyst singleton."""
    return _get_analyst(path=path)


_MOVE_TAG = re.compile(r"<move>(.*?)</move>", re.IGNORECASE | re.DOTALL)
_THINK_START = re.compile(r"<think>", re.IGNORECASE)
_THINK_END = re.compile(r"</think>", re.IGNORECASE)

# Strict SAN regex (castling with optional +/#, pieces, pawns); rejects UCI like "e2e4".
# https://python-chess.readthedocs.io/en/latest/core.html#chess.Board.parse_san
_STRICT_SAN_PATTERN = re.compile(
    r"^(?:O-O(?:-O)?|[KQRBN][a-h]?[1-8]?x?[a-h][1-8]|(?:[a-h]x)?[a-h][1-8](?:=[QRBN])?)[+#]?$"
)


def extract_san(response: str) -> str:
    """Extract move text from a single <move>...</move> tag, or "" on multiple tags."""
    matches = _MOVE_TAG.findall(response)
    if len(matches) == 1:
        return matches[0].strip().rstrip(".")
    if len(matches) > 1:
        return ""
    return response.strip().rstrip(".")


def parse_legal_move(
    response: str,
    board: chess.Board,
    require_canonical_san: bool = False,
) -> Optional[chess.Move]:
    """Parse response into a verified legal chess.Move (rejecting null moves like '--')."""
    san = extract_san(response)
    if not san or san in ("--", "0000"):
        return None
    try:
        move = board.parse_san(san)
    except (
        chess.InvalidMoveError,
        chess.IllegalMoveError,
        chess.AmbiguousMoveError,
        ValueError,
    ):
        return None
    if move == chess.Move.null() or move not in board.legal_moves:
        return None
    if require_canonical_san and board.san(move) != san:
        return None
    return move


def reward_format(
    response: str,
    require_think: bool = True,
    board: Optional[chess.Board] = None,
) -> float:
    """Validate tag structure and strict SAN syntax (+0.2 valid, -1.0 invalid)."""
    move_matches = list(_MOVE_TAG.finditer(response))
    if len(move_matches) != 1:
        return -1.0
    move_m = move_matches[0]

    if require_think:
        think_starts = list(_THINK_START.finditer(response))
        think_ends = list(_THINK_END.finditer(response))
        if len(think_starts) != 1 or len(think_ends) != 1:
            return -1.0
        if not (think_starts[0].start() < think_ends[0].start() < move_m.start()):
            return -1.0
    else:
        outside = (response[: move_m.start()] + response[move_m.end() :]).strip()
        if outside:
            return -1.0

    san = move_m.group(1).strip().rstrip(".")
    if not _STRICT_SAN_PATTERN.fullmatch(san):
        return -1.0

    if board is not None:
        try:
            mv = board.parse_san(san)
            if mv in board.legal_moves and board.san(mv) != san:
                return -1.0
        except Exception:
            pass

    return 0.2


def reward_legality(response: str, board: chess.Board) -> float:
    """Return +0.5 if extracted strict SAN is legal on `board`, else -5.0."""
    move = parse_legal_move(response, board, require_canonical_san=False)
    if move is None:
        return -5.0
    san = extract_san(response)
    if not _STRICT_SAN_PATTERN.fullmatch(san):
        return -5.0
    return 0.5


def evaluate_move_delta(
    move: chess.Move,
    board: chess.Board,
    analyst: chess.engine.SimpleEngine,
    cache: Optional[PositionAnalysisCache] = None,
    nodes: Optional[int] = None,
    time_limit: Optional[float] = None,
) -> float:
    """Return normalized centipawn delta in [-10.0, 0.0]; raises on engine failure."""
    if move == chess.Move.null() or move not in board.legal_moves:
        raise ValueError(f"Move {move!r} is not legal on board {board.fen()}")
    if analyst is None:
        raise RuntimeError("Stockfish analyst engine is None; initialize StockfishManager.get_analyst() first.")

    if cache is not None:
        all_deltas = cache.get_all_move_deltas(board.fen())
        if all_deltas is not None and move.uci() in all_deltas:
            return all_deltas[move.uci()]
        best_score = cache.get_pre_score(board, analyst, nodes=nodes, time_limit=time_limit)
        model_score = cache.get_post_score(board, move, analyst, nodes=nodes, time_limit=time_limit)
    else:
        limit = make_limit(nodes=nodes, time_limit=time_limit)
        info_pre = analyst.analyse(board, limit)
        best_score = info_pre["score"].relative.score(mate_score=10000)
        if best_score is None:
            raise RuntimeError(f"Stockfish returned None pre-move score for FEN: {board.fen()}")

        board_copy = board.copy(stack=False)
        board_copy.push(move)
        if board_copy.is_checkmate():
            model_score = 10000
        elif board_copy.is_stalemate() or board_copy.is_insufficient_material():
            model_score = 0
        else:
            info_post = analyst.analyse(board_copy, limit)
            opponent_score = info_post["score"].relative.score(mate_score=10000)
            if opponent_score is None:
                raise RuntimeError(f"Stockfish returned None post-move score for FEN: {board.fen()}")
            model_score = -int(opponent_score)

    delta = (model_score - int(best_score)) / 100.0
    return max(-10.0, min(0.0, float(delta)))


def reward_strategic(
    response: str,
    board: chess.Board,
    analyst: chess.engine.SimpleEngine,
    cache: Optional[PositionAnalysisCache] = None,
    nodes: Optional[int] = None,
    time_limit: Optional[float] = None,
) -> Optional[float]:
    """Return centipawn delta in [-10.0, 0.0] for legal moves, or None if illegal."""
    move = parse_legal_move(response, board, require_canonical_san=False)
    if move is None:
        return None
    san = extract_san(response)
    if not _STRICT_SAN_PATTERN.fullmatch(san):
        return None
    return evaluate_move_delta(
        move,
        board,
        analyst,
        cache=cache,
        nodes=nodes,
        time_limit=time_limit,
    )


def reward_optimal(delta: Optional[float]) -> float:
    """Return +1.0 when move delta is within 10 cp of Stockfish best, else 0.0."""
    if delta is None:
        return 0.0
    return 1.0 if delta > -0.1 else 0.0


def compute_move_reward(
    move: chess.Move,
    board: chess.Board,
    analyst: chess.engine.SimpleEngine,
    cache: Optional[PositionAnalysisCache] = None,
    nodes: Optional[int] = None,
    time_limit: Optional[float] = None,
) -> Tuple[float, float]:
    """Return (R3 + R4, delta) for verified legal moves (used by decision models)."""
    delta = evaluate_move_delta(
        move,
        board,
        analyst,
        cache=cache,
        nodes=nodes,
        time_limit=time_limit,
    )
    return delta + reward_optimal(delta), delta


def compute_reward(
    response: str,
    board: chess.Board,
    analyst: chess.engine.SimpleEngine,
    require_think: bool = True,
    cache: Optional[PositionAnalysisCache] = None,
    nodes: Optional[int] = None,
    time_limit: Optional[float] = None,
) -> float:
    """Evaluate R1 + R2 + R3 + R4 unconditionally; engine errors propagate."""
    r1 = reward_format(response, require_think=require_think, board=board)
    r2 = reward_legality(response, board)
    r3_raw = reward_strategic(
        response,
        board,
        analyst,
        cache=cache,
        nodes=nodes,
        time_limit=time_limit,
    )
    r3 = r3_raw if r3_raw is not None else 0.0
    r4 = reward_optimal(r3_raw)
    return r1 + r2 + r3 + r4
