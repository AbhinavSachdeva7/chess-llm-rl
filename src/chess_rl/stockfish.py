from __future__ import annotations

import atexit
import os
import random
import shutil
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import chess
import chess.engine


# Stockfish 18 UCI_Elo range is [1320, 3190]; below 1320 use Skill Level + random mixing.
# https://official-stockfish.github.io/docs/stockfish-wiki/UCI-&-Commands.html
DIFFICULTY_TIERS: dict[int, dict] = {
    400: {"label": "skill0_rand50", "mode": "skill", "skill_level": 0, "random_chance": 0.50},
    600: {"label": "skill0_rand30", "mode": "skill", "skill_level": 0, "random_chance": 0.30},
    800: {"label": "skill0", "mode": "skill", "skill_level": 0, "random_chance": 0.0},
    1000: {"label": "skill5", "mode": "skill", "skill_level": 5, "random_chance": 0.0},
    1200: {"label": "skill10", "mode": "skill", "skill_level": 10, "random_chance": 0.0},
    1400: {"label": "uci_elo_1400", "mode": "uci_elo", "uci_elo": 1400, "random_chance": 0.0},
}


def difficulty_label(elo: int) -> str:
    """Return an honest, reproducible difficulty label for an integer curriculum level."""
    if elo in DIFFICULTY_TIERS:
        return DIFFICULTY_TIERS[elo]["label"]
    if elo >= 1320:
        return f"uci_elo_{elo}"
    if elo >= 1200:
        return "skill10"
    if elo >= 1000:
        return "skill5"
    if elo >= 800:
        return "skill0"
    if elo > 400:
        return "skill0_rand30"
    return "skill0_rand50"


def make_limit(
    nodes: Optional[int] = None,
    time_limit: Optional[float] = None,
    default_time: float = 0.1,
) -> chess.engine.Limit:
    """Build a chess.engine.Limit preferring fixed-node search when specified."""
    if nodes is not None and nodes > 0:
        return chess.engine.Limit(nodes=int(nodes))
    t = default_time if time_limit is None else float(time_limit)
    return chess.engine.Limit(time=t)


class PositionAnalysisCache:
    """Caches pre-move and post-move Stockfish evaluations per FEN/move."""

    def __init__(self, max_entries: int = 50_000):
        self.max_entries = max_entries
        self._pre_scores: Dict[str, int] = {}
        self._move_scores: Dict[Tuple[str, str], int] = {}
        self.hits = 0
        self.misses = 0

    def _evict_if_needed(self) -> None:
        if len(self._pre_scores) > self.max_entries:
            self._pre_scores.clear()
        if len(self._move_scores) > self.max_entries:
            self._move_scores.clear()

    def get_pre_score(
        self,
        board: chess.Board,
        analyst: chess.engine.SimpleEngine,
        nodes: Optional[int] = None,
        time_limit: Optional[float] = None,
    ) -> int:
        fen = board.fen()
        if fen in self._pre_scores:
            self.hits += 1
            return self._pre_scores[fen]
        self.misses += 1
        info = analyst.analyse(board, make_limit(nodes=nodes, time_limit=time_limit))
        score = info["score"].relative.score(mate_score=10000)
        if score is None:
            raise RuntimeError(f"Stockfish returned None score for FEN: {fen}")
        self._evict_if_needed()
        self._pre_scores[fen] = int(score)
        return int(score)

    def get_post_score(
        self,
        board: chess.Board,
        move: chess.Move,
        analyst: chess.engine.SimpleEngine,
        nodes: Optional[int] = None,
        time_limit: Optional[float] = None,
    ) -> int:
        """Evaluate board after pushing `move`, returning score from mover's POV."""
        key = (board.fen(), move.uci())
        if key in self._move_scores:
            self.hits += 1
            return self._move_scores[key]
        self.misses += 1
        board_copy = board.copy(stack=False)
        board_copy.push(move)
        if board_copy.is_checkmate():
            model_score = 10000
        elif board_copy.is_stalemate() or board_copy.is_insufficient_material():
            model_score = 0
        else:
            info = analyst.analyse(board_copy, make_limit(nodes=nodes, time_limit=time_limit))
            opponent_score = info["score"].relative.score(mate_score=10000)
            if opponent_score is None:
                raise RuntimeError(f"Stockfish returned None post-move score for {key}")
            model_score = -int(opponent_score)
        self._evict_if_needed()
        self._move_scores[key] = model_score
        return model_score

    def clear(self) -> None:
        self._pre_scores.clear()
        self._move_scores.clear()


class StockfishManager:
    """Owns both opponent and full-strength analyst Stockfish subprocesses."""

    def __init__(
        self,
        path: Optional[str] = None,
        threads: int = 1,
        hash_mb: int = 64,
        seed: Optional[int] = None,
    ):
        self.path = Path(path) if path else self._find_binary()
        self.threads = int(threads)
        self.hash_mb = int(hash_mb)
        self._rng = random.Random(seed) if seed is not None else random
        self.opponent_engine: Optional[chess.engine.SimpleEngine] = None
        self.analyst_engine: Optional[chess.engine.SimpleEngine] = None
        self.elo: int = 400
        self.min_uci_elo: int = 1320
        self.max_uci_elo: int = 3190
        self._random_chance: float = 0.50

        self._ensure_opponent()
        atexit.register(self.close)

    def _find_binary(self) -> Path:
        """Locate Stockfish binary in ./stockfish/ or system PATH."""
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

        which = shutil.which("stockfish")
        if which:
            return Path(which)

        raise FileNotFoundError(
            f"Stockfish binary not found in {base.resolve()}. "
            "Run setup_stockfish.sh first."
        )

    def _configure_common(self, engine: chess.engine.SimpleEngine) -> None:
        opts = {}
        if "Threads" in engine.options:
            opts["Threads"] = self.threads
        if "Hash" in engine.options:
            opts["Hash"] = self.hash_mb
        if opts:
            engine.configure(opts)

    def _ensure_opponent(self) -> chess.engine.SimpleEngine:
        if self.opponent_engine is None:
            self.opponent_engine = chess.engine.SimpleEngine.popen_uci(str(self.path))
            self._configure_common(self.opponent_engine)
            if "UCI_Elo" in self.opponent_engine.options:
                opt = self.opponent_engine.options["UCI_Elo"]
                if opt.min is not None:
                    self.min_uci_elo = int(opt.min)
                if opt.max is not None:
                    self.max_uci_elo = int(opt.max)
            self.set_opponent_elo(self.elo)
        return self.opponent_engine

    def _ensure_analyst(self) -> chess.engine.SimpleEngine:
        if self.analyst_engine is None:
            self.analyst_engine = chess.engine.SimpleEngine.popen_uci(str(self.path))
            self._configure_common(self.analyst_engine)
            reset_opts = {}
            if "UCI_LimitStrength" in self.analyst_engine.options:
                reset_opts["UCI_LimitStrength"] = False
            if "Skill Level" in self.analyst_engine.options:
                reset_opts["Skill Level"] = 20
            if reset_opts:
                self.analyst_engine.configure(reset_opts)
        return self.analyst_engine

    def get_analyst(self) -> chess.engine.SimpleEngine:
        """Public accessor returning a ready, full-strength analyst engine."""
        return self._ensure_analyst()

    def set_opponent_elo(self, elo: int) -> str:
        """Configure opponent strength explicitly, resetting both UCI_LimitStrength and Skill Level.

        Returns the honest difficulty label for logging.
        """
        eng = self._ensure_opponent()
        self.elo = int(elo)
        has_limit = "UCI_LimitStrength" in eng.options
        has_skill = "Skill Level" in eng.options

        if self.elo >= self.min_uci_elo:
            clamped = min(self.elo, self.max_uci_elo)
            self.elo = clamped
            self._random_chance = 0.0
            cfg = {}
            if has_skill:
                cfg["Skill Level"] = 20
            if has_limit:
                cfg["UCI_LimitStrength"] = True
                cfg["UCI_Elo"] = clamped
            if cfg:
                eng.configure(cfg)
        else:
            if self.elo >= 1200:
                skill, rand_p = 10, 0.0
            elif self.elo >= 1000:
                skill, rand_p = 5, 0.0
            elif self.elo >= 800:
                skill, rand_p = 0, 0.0
            elif self.elo > 400:
                skill, rand_p = 0, 0.30
            else:
                skill, rand_p = 0, 0.50
            self._random_chance = rand_p
            cfg = {}
            # Reset UCI_LimitStrength explicitly; otherwise Stockfish ignores Skill Level.
            # https://official-stockfish.github.io/docs/stockfish-wiki/UCI-&-Commands.html
            if has_limit:
                cfg["UCI_LimitStrength"] = False
            if has_skill:
                cfg["Skill Level"] = skill
            if cfg:
                eng.configure(cfg)

        return difficulty_label(self.elo)

    def play(
        self,
        board: chess.Board,
        time_limit: Optional[float] = 0.1,
        nodes: Optional[int] = None,
    ) -> chess.Move:
        """Play a move as the opponent. Handles sub-800 tiers with explicit random mixing."""
        eng = self._ensure_opponent()

        if self._random_chance > 0.0 and self._rng.random() < self._random_chance:
            legal = list(board.legal_moves)
            if legal:
                return self._rng.choice(legal)

        limit = make_limit(nodes=nodes, time_limit=time_limit)
        result = eng.play(board, limit)
        if result.move is None:
            raise RuntimeError(f"Stockfish opponent returned no move for FEN: {board.fen()}")
        return result.move

    def analyze(
        self,
        board: chess.Board,
        time_limit: Optional[float] = 0.1,
        nodes: Optional[int] = None,
    ) -> int:
        """Analyze position and return centipawn score from side-to-move POV."""
        eng = self._ensure_analyst()
        info = eng.analyse(board, make_limit(nodes=nodes, time_limit=time_limit))
        score = info["score"].relative.score(mate_score=10000)
        if score is None:
            raise RuntimeError(f"Stockfish analyst returned None score for FEN: {board.fen()}")
        return int(score)

    def close(self) -> None:
        """Quit both Stockfish subprocesses cleanly."""
        if self.opponent_engine is not None:
            try:
                self.opponent_engine.quit()
            except Exception:
                pass
            self.opponent_engine = None

        if self.analyst_engine is not None:
            try:
                self.analyst_engine.quit()
            except Exception:
                pass
            self.analyst_engine = None
