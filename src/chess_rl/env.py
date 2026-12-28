from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Callable, Literal, Optional

import chess

from .prompts import build_messages
from .rewards import parse_legal_move, reward_format


@dataclass
class GameMetrics:
    total_llm_turns: int = 0
    illegal: int = 0
    legal: int = 0
    format_ok: int = 0
    format_fail: int = 0
    truncated: int = 0
    no_legal_fallback: int = 0
    centipawn_losses: list[float] = field(default_factory=list)
    turn_latencies_s: list[float] = field(default_factory=list)

    @property
    def legality_rate(self) -> float:
        denom = max(1, self.total_llm_turns or (self.legal + self.illegal))
        return self.legal / denom

    @property
    def format_rate(self) -> float:
        denom = max(1, self.total_llm_turns or (self.format_ok + self.format_fail))
        return self.format_ok / denom

    @property
    def fallback_rate(self) -> float:
        denom = max(1, self.total_llm_turns or (self.legal + self.no_legal_fallback))
        return self.no_legal_fallback / denom


class ChessEnvironment:
    def __init__(self, config: dict, stockfish_mgr, tokenizer=None):
        self.config = config
        self.stockfish = stockfish_mgr
        self.tokenizer = tokenizer
        self.board: chess.Board = chess.Board()
        self.pgn_san: list[str] = []
        self.llm_color: bool = chess.WHITE
        self.metrics: GameMetrics = GameMetrics()
        self.arm: str = config.get("training", {}).get("arm", "fen_pgn")
        self.output_mode: str = config.get("prompts", {}).get("output_mode", "move_only")
        self.pgn_max_tokens: Optional[int] = config.get("game", {}).get("pgn_max_tokens")
        # Note: config key is `max_moves` for backward compatibility; represents max half-moves (plies).
        self.max_moves: int = config.get("game", {}).get("max_moves", 200)
        self._force_quit: bool = False

    def reset(self, llm_color: Optional[bool] = None, start_fen: Optional[str] = None) -> None:
        self.board = chess.Board(start_fen) if start_fen else chess.Board()
        self.pgn_san = []
        self.metrics = GameMetrics()
        self._force_quit = False
        if llm_color is None:
            self.llm_color = random.choice([chess.WHITE, chess.BLACK])
        else:
            self.llm_color = llm_color

    def is_llm_turn(self) -> bool:
        return self.board.turn == self.llm_color

    def get_messages(self) -> list[dict]:
        return build_messages(
            self.board,
            self.pgn_san,
            self.arm,
            llm_color=(self.llm_color == chess.WHITE),
            output_mode=self.output_mode,
            pgn_max_tokens=self.pgn_max_tokens,
        )

    def apply_llm_move(self, raw_response: str, require_think: Optional[bool] = None) -> bool:
        """Parse SAN from LLM text and push. Records legality & format metrics."""
        self.metrics.total_llm_turns += 1
        req_think = (self.output_mode == "think_move") if require_think is None else require_think
        if reward_format(raw_response, require_think=req_think, board=self.board) > 0:
            self.metrics.format_ok += 1
        else:
            self.metrics.format_fail += 1

        move = parse_legal_move(raw_response, self.board, require_canonical_san=False)
        if move is None:
            self.metrics.illegal += 1
            return False

        san_clean = self.board.san(move)
        self.pgn_san.append(san_clean)
        self.board.push(move)
        self.metrics.legal += 1
        return True

    def apply_decision_move(self, move: chess.Move) -> bool:
        """Push a chess.Move directly (for decision models like Kev-9B or heuristic baselines)."""
        self.metrics.total_llm_turns += 1
        if move is None or move == chess.Move.null() or move not in self.board.legal_moves:
            self.metrics.illegal += 1
            self.metrics.format_fail += 1
            return False
        san_clean = self.board.san(move)
        self.pgn_san.append(san_clean)
        self.board.push(move)
        self.metrics.legal += 1
        self.metrics.format_ok += 1
        return True

    def record_truncated_fallback(self) -> None:
        """Account for a turn that hit the token limit and fell back to a random move."""
        self.metrics.total_llm_turns += 1
        self.metrics.truncated += 1
        self.metrics.illegal += 1
        self.metrics.format_fail += 1

    def apply_random_fallback(self, rng=None) -> bool:
        """Push a random legal move when the agent fails. Returns False if no legal moves exist."""
        legal = list(self.board.legal_moves)
        if not legal:
            self._force_quit = True
            return False
        chooser = rng if rng is not None else random
        mv = chooser.choice(legal)
        self.pgn_san.append(self.board.san(mv))
        self.board.push(mv)
        self.metrics.no_legal_fallback += 1
        return True

    def apply_stockfish_move(self) -> None:
        sf_cfg = self.config.get("stockfish", {})
        mv = self.stockfish.play(
            self.board,
            time_limit=sf_cfg.get("opponent_time", 0.1),
            nodes=sf_cfg.get("opponent_nodes"),
        )
        self.pgn_san.append(self.board.san(mv))
        self.board.push(mv)

    def is_game_over(self) -> bool:
        return (
            self._force_quit
            or self.board.is_game_over(claim_draw=True)
            or len(self.pgn_san) >= self.max_moves
        )

    def get_result(self) -> Literal["win", "loss", "draw"]:
        outcome = self.board.outcome(claim_draw=True)
        if outcome is None or outcome.winner is None:
            return "draw"
        return "win" if outcome.winner == self.llm_color else "loss"


def play_full_game(
    env: ChessEnvironment,
    generate_fn: Callable[[list[dict]], str],
    forfeit_on_illegal: bool = False,
) -> tuple[str, GameMetrics]:
    """Run a complete game; returns (result, metrics)."""
    while not env.is_game_over():
        if env.is_llm_turn():
            msgs = env.get_messages()
            raw = generate_fn(msgs)
            ok = env.apply_llm_move(raw)
            if not ok:
                if forfeit_on_illegal:
                    return "loss", env.metrics
                if not env.apply_random_fallback():
                    break
        else:
            env.apply_stockfish_move()
    return env.get_result(), env.metrics
