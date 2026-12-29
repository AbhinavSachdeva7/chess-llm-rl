from __future__ import annotations

import atexit
from concurrent.futures import ThreadPoolExecutor
import os
import random
import shutil
import sys
import threading
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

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


def default_worker_count(max_workers: int = 8) -> int:
    return max(1, min(os.cpu_count() or 2, max_workers))


def analyse_all_moves(
    board: chess.Board,
    analyst: chess.engine.SimpleEngine,
    nodes: Optional[int] = 150_000,
    time_limit: Optional[float] = None,
) -> Dict[str, float]:
    """Score every legal move in one MultiPV search; returns `{uci: delta_in_[-10, 0]}`.

    Single shared alpha-beta tree is ~4-12x faster than separate post-move searches:
    https://python-chess.readthedocs.io/en/latest/engine.html#chess.engine.SimpleEngine.analyse
    """
    legal = list(board.legal_moves)
    if not legal:
        return {}
    if len(legal) == 1:
        return {legal[0].uci(): 0.0}

    limit = make_limit(nodes=nodes, time_limit=time_limit)
    infos = analyst.analyse(board, limit, multipv=len(legal))
    if isinstance(infos, dict):
        infos = [infos]

    scores: Dict[str, int] = {}
    best_score: Optional[int] = None
    for info in infos:
        pv = info.get("pv")
        score_obj = info.get("score")
        if not pv or score_obj is None:
            continue
        sc = score_obj.relative.score(mate_score=10000)
        if sc is None:
            continue
        uci = pv[0].uci()
        if best_score is None or sc > best_score:
            best_score = int(sc)
        scores[uci] = int(sc)

    if best_score is None:
        raise RuntimeError(f"Stockfish MultiPV returned no scores for FEN: {board.fen()}")

    deltas: Dict[str, float] = {}
    for mv in legal:
        uci = mv.uci()
        if uci in scores:
            delta = (scores[uci] - best_score) / 100.0
            deltas[uci] = max(-10.0, min(0.0, float(delta)))
        else:
            deltas[uci] = -10.0
    return deltas


class PositionAnalysisCache:
    """Thread-safe cache for Stockfish pre/post scores and MultiPV all-move delta maps."""

    def __init__(self, max_entries: int = 50_000):
        self.max_entries = max_entries
        self._lock = threading.Lock()
        self._pre_scores: Dict[str, int] = {}
        self._move_scores: Dict[Tuple[str, str], int] = {}
        self._all_move_deltas: Dict[str, Dict[str, float]] = {}
        self.hits = 0
        self.misses = 0

    def _evict_if_needed(self) -> None:
        if len(self._pre_scores) > self.max_entries:
            self._pre_scores.clear()
        if len(self._move_scores) > self.max_entries:
            self._move_scores.clear()
        if len(self._all_move_deltas) > self.max_entries:
            self._all_move_deltas.clear()

    def get_all_move_deltas(self, fen: str) -> Optional[Dict[str, float]]:
        with self._lock:
            hit = self._all_move_deltas.get(fen)
            if hit is not None:
                self.hits += 1
            return hit

    def set_all_move_deltas(self, fen: str, deltas: Dict[str, float]) -> None:
        with self._lock:
            self._evict_if_needed()
            self._all_move_deltas[fen] = deltas
            self.misses += 1

    def get_pre_score(
        self,
        board: chess.Board,
        analyst: chess.engine.SimpleEngine,
        nodes: Optional[int] = None,
        time_limit: Optional[float] = None,
    ) -> int:
        fen = board.fen()
        with self._lock:
            if fen in self._pre_scores:
                self.hits += 1
                return self._pre_scores[fen]
        info = analyst.analyse(board, make_limit(nodes=nodes, time_limit=time_limit))
        score = info["score"].relative.score(mate_score=10000)
        if score is None:
            raise RuntimeError(f"Stockfish returned None score for FEN: {fen}")
        with self._lock:
            self._evict_if_needed()
            self._pre_scores[fen] = int(score)
            self.misses += 1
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
        with self._lock:
            if key in self._move_scores:
                self.hits += 1
                return self._move_scores[key]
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
        with self._lock:
            self._evict_if_needed()
            self._move_scores[key] = model_score
            self.misses += 1
        return model_score

    def clear(self) -> None:
        with self._lock:
            self._pre_scores.clear()
            self._move_scores.clear()
            self._all_move_deltas.clear()


class StockfishManager:
    """Owns opponent engine(s) and a multi-worker full-strength analyst pool."""

    def __init__(
        self,
        path: Optional[str] = None,
        threads: int = 1,
        hash_mb: int = 64,
        seed: Optional[int] = None,
        num_workers: Optional[int] = None,
    ):
        self.path = Path(path).resolve() if path else self._find_binary().resolve()
        self.threads = int(threads)
        self.hash_mb = int(hash_mb)
        self.num_workers = int(num_workers) if num_workers is not None else default_worker_count(8)
        self._rng = random.Random(seed) if seed is not None else random
        self.opponent_engine: Optional[chess.engine.SimpleEngine] = None
        self.analyst_engine: Optional[chess.engine.SimpleEngine] = None
        self._analyst_pool: List[chess.engine.SimpleEngine] = []
        self._opponent_pool: List[chess.engine.SimpleEngine] = []
        self._executor: Optional[ThreadPoolExecutor] = None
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

    def _configure_common(self, engine: chess.engine.SimpleEngine, hash_mb: Optional[int] = None) -> None:
        opts = {}
        if "Threads" in engine.options:
            opts["Threads"] = self.threads
        if "Hash" in engine.options:
            opts["Hash"] = self.hash_mb if hash_mb is None else int(hash_mb)
        if opts:
            engine.configure(opts)

    def _configure_full_strength(self, engine: chess.engine.SimpleEngine, hash_mb: Optional[int] = None) -> None:
        self._configure_common(engine, hash_mb=hash_mb)
        reset_opts = {}
        if "UCI_LimitStrength" in engine.options:
            reset_opts["UCI_LimitStrength"] = False
        if "Skill Level" in engine.options:
            reset_opts["Skill Level"] = 20
        if reset_opts:
            engine.configure(reset_opts)

    def _apply_elo_to_engine(self, eng: chess.engine.SimpleEngine, elo: int) -> None:
        has_limit = "UCI_LimitStrength" in eng.options
        has_skill = "Skill Level" in eng.options

        if elo >= self.min_uci_elo:
            clamped = min(elo, self.max_uci_elo)
            cfg = {}
            if has_skill:
                cfg["Skill Level"] = 20
            if has_limit:
                cfg["UCI_LimitStrength"] = True
                cfg["UCI_Elo"] = clamped
            if cfg:
                eng.configure(cfg)
        else:
            if elo >= 1200:
                skill = 10
            elif elo >= 1000:
                skill = 5
            else:
                skill = 0
            cfg = {}
            # Reset UCI_LimitStrength explicitly; otherwise Stockfish ignores Skill Level.
            # https://official-stockfish.github.io/docs/stockfish-wiki/UCI-&-Commands.html
            if has_limit:
                cfg["UCI_LimitStrength"] = False
            if has_skill:
                cfg["Skill Level"] = skill
            if cfg:
                eng.configure(cfg)

    @staticmethod
    def _is_engine_alive(eng: Optional[chess.engine.SimpleEngine]) -> bool:
        if eng is None or getattr(eng, "_shutdown", False):
            return False
        proto = getattr(eng, "protocol", None)
        rc = getattr(proto, "returncode", None)
        if rc is not None and hasattr(rc, "done"):
            return not rc.done()
        return True

    def _ensure_opponent(self) -> chess.engine.SimpleEngine:
        if not self._is_engine_alive(self.opponent_engine):
            self.opponent_engine = None
            self._opponent_pool = [e for e in self._opponent_pool if self._is_engine_alive(e)]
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
        if not self._is_engine_alive(self.analyst_engine):
            self.analyst_engine = None
            self._analyst_pool = [e for e in self._analyst_pool if self._is_engine_alive(e)]
        if self.analyst_engine is None:
            self.analyst_engine = chess.engine.SimpleEngine.popen_uci(str(self.path))
            self._configure_full_strength(self.analyst_engine)
        return self.analyst_engine

    def _ensure_executor(self) -> ThreadPoolExecutor:
        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=max(1, self.num_workers))
        return self._executor

    def _ensure_analyst_pool(self, needed: int) -> List[chess.engine.SimpleEngine]:
        target = max(1, min(self.num_workers, needed))
        self._analyst_pool = [e for e in self._analyst_pool if self._is_engine_alive(e)]
        if not self._analyst_pool:
            self._analyst_pool.append(self._ensure_analyst())
        worker_hash = max(16, min(self.hash_mb, 32))
        while len(self._analyst_pool) < target:
            eng = chess.engine.SimpleEngine.popen_uci(str(self.path))
            self._configure_full_strength(eng, hash_mb=worker_hash)
            self._analyst_pool.append(eng)
        return self._analyst_pool[:target]

    def _ensure_opponent_pool(self, needed: int) -> List[chess.engine.SimpleEngine]:
        target = max(1, min(self.num_workers, needed))
        self._opponent_pool = [e for e in self._opponent_pool if self._is_engine_alive(e)]
        if not self._opponent_pool:
            self._opponent_pool.append(self._ensure_opponent())
        worker_hash = max(16, min(self.hash_mb, 32))
        while len(self._opponent_pool) < target:
            eng = chess.engine.SimpleEngine.popen_uci(str(self.path))
            self._configure_common(eng, hash_mb=worker_hash)
            self._apply_elo_to_engine(eng, self.elo)
            self._opponent_pool.append(eng)
        return self._opponent_pool[:target]

    def get_analyst(self) -> chess.engine.SimpleEngine:
        """Public accessor returning a ready, full-strength analyst engine."""
        return self._ensure_analyst()

    def set_opponent_elo(self, elo: int) -> str:
        """Configure opponent strength explicitly across all opponent workers."""
        eng = self._ensure_opponent()
        self.elo = min(int(elo), self.max_uci_elo) if int(elo) >= self.min_uci_elo else int(elo)
        if self.elo >= self.min_uci_elo or self.elo >= 800:
            self._random_chance = 0.0
        elif self.elo > 400:
            self._random_chance = 0.30
        else:
            self._random_chance = 0.50

        self._opponent_pool = [e for e in self._opponent_pool if self._is_engine_alive(e)]
        engines = self._opponent_pool if self._opponent_pool else [eng]
        for e in engines:
            self._apply_elo_to_engine(e, self.elo)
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

    def play_batch(
        self,
        boards: Sequence[chess.Board],
        time_limit: Optional[float] = 0.1,
        nodes: Optional[int] = None,
    ) -> List[chess.Move]:
        """Play opponent moves for multiple boards concurrently across the opponent pool."""
        if not boards:
            return []
        if len(boards) == 1 or self.num_workers <= 1:
            return [self.play(b, time_limit=time_limit, nodes=nodes) for b in boards]

        moves: List[Optional[chess.Move]] = [None] * len(boards)
        engine_jobs: List[Tuple[int, chess.Board]] = []
        for idx, b in enumerate(boards):
            if self._random_chance > 0.0 and self._rng.random() < self._random_chance:
                legal = list(b.legal_moves)
                if legal:
                    moves[idx] = self._rng.choice(legal)
                    continue
            engine_jobs.append((idx, b))

        if engine_jobs:
            pool_engines = self._ensure_opponent_pool(len(engine_jobs))
            limit = make_limit(nodes=nodes, time_limit=time_limit)
            # Partition jobs across workers so each engine handles its own slice sequentially.
            buckets: List[List[Tuple[int, chess.Board]]] = [[] for _ in pool_engines]
            for j, item in enumerate(engine_jobs):
                buckets[j % len(pool_engines)].append(item)

            def _run_bucket(eng: chess.engine.SimpleEngine, bucket: List[Tuple[int, chess.Board]]):
                out = []
                for idx, bd in bucket:
                    res = eng.play(bd, limit)
                    if res.move is None:
                        raise RuntimeError(f"Stockfish opponent returned no move for FEN: {bd.fen()}")
                    out.append((idx, res.move))
                return out

            ex = self._ensure_executor()
            for batch_res in ex.map(_run_bucket, pool_engines, buckets):
                for idx, mv in batch_res:
                    moves[idx] = mv

        return [mv for mv in moves if mv is not None]

    def score_all_moves_batch(
        self,
        fens: Sequence[str],
        cache: Optional[PositionAnalysisCache] = None,
        nodes: Optional[int] = 150_000,
        time_limit: Optional[float] = None,
    ) -> Dict[str, Dict[str, float]]:
        """Score every legal move of each unique FEN in parallel using MultiPV.

        Returns `{fen: {uci: delta_in_[-10, 0]}}`. Deduplicates FENs and populates `cache`.
        """
        results: Dict[str, Dict[str, float]] = {}
        missing: List[str] = []
        seen: set[str] = set()
        for fen in fens:
            if fen in seen:
                continue
            seen.add(fen)
            if cache is not None:
                hit = cache.get_all_move_deltas(fen)
                if hit is not None:
                    results[fen] = hit
                    continue
            missing.append(fen)

        if not missing:
            return results

        if len(missing) == 1 or self.num_workers <= 1:
            eng = self._ensure_analyst()
            for fen in missing:
                deltas = analyse_all_moves(chess.Board(fen), eng, nodes=nodes, time_limit=time_limit)
                results[fen] = deltas
                if cache is not None:
                    cache.set_all_move_deltas(fen, deltas)
            return results

        pool_engines = self._ensure_analyst_pool(len(missing))
        buckets: List[List[str]] = [[] for _ in pool_engines]
        for j, fen in enumerate(missing):
            buckets[j % len(pool_engines)].append(fen)

        def _run_bucket(eng: chess.engine.SimpleEngine, bucket: List[str]):
            out = []
            for fen in bucket:
                deltas = analyse_all_moves(chess.Board(fen), eng, nodes=nodes, time_limit=time_limit)
                out.append((fen, deltas))
            return out

        ex = self._ensure_executor()
        for batch_res in ex.map(_run_bucket, pool_engines, buckets):
            for fen, deltas in batch_res:
                results[fen] = deltas
                if cache is not None:
                    cache.set_all_move_deltas(fen, deltas)

        return results

    def score_moves_batch(
        self,
        fen_uci_pairs: Sequence[Tuple[str, str]],
        cache: Optional[PositionAnalysisCache] = None,
        nodes: Optional[int] = 50_000,
        time_limit: Optional[float] = None,
    ) -> Dict[Tuple[str, str], float]:
        """Evaluate specific `(fen, uci)` moves in parallel with full per-move node budgets."""
        from .rewards import evaluate_move_delta

        unique_pairs: List[Tuple[str, str]] = []
        seen: set[Tuple[str, str]] = set()
        for pair in fen_uci_pairs:
            if pair not in seen:
                seen.add(pair)
                unique_pairs.append(pair)
        if not unique_pairs:
            return {}

        if len(unique_pairs) == 1 or self.num_workers <= 1:
            eng = self._ensure_analyst()
            return {
                (fen, uci): evaluate_move_delta(
                    chess.Move.from_uci(uci), chess.Board(fen), eng,
                    cache=cache, nodes=nodes, time_limit=time_limit,
                )
                for fen, uci in unique_pairs
            }

        pool_engines = self._ensure_analyst_pool(len(unique_pairs))
        # Group by FEN onto the same worker so pre-move cache hits stay hot.
        fen_order: Dict[str, int] = {}
        buckets: List[List[Tuple[str, str]]] = [[] for _ in pool_engines]
        for fen, uci in unique_pairs:
            if fen not in fen_order:
                fen_order[fen] = len(fen_order)
            buckets[fen_order[fen] % len(pool_engines)].append((fen, uci))

        def _run_bucket(eng: chess.engine.SimpleEngine, bucket: List[Tuple[str, str]]):
            out = []
            for fen, uci in bucket:
                delta = evaluate_move_delta(
                    chess.Move.from_uci(uci), chess.Board(fen), eng,
                    cache=cache, nodes=nodes, time_limit=time_limit,
                )
                out.append(((fen, uci), delta))
            return out

        results: Dict[Tuple[str, str], float] = {}
        ex = self._ensure_executor()
        for batch_res in ex.map(_run_bucket, pool_engines, buckets):
            for key, delta in batch_res:
                results[key] = delta
        return results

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
        """Quit all opponent and analyst Stockfish subprocesses cleanly."""
        atexit.unregister(self.close)
        if self._executor is not None:
            self._executor.shutdown(wait=False)
            self._executor = None
        seen_ids: set[int] = set()
        for eng in [self.opponent_engine, self.analyst_engine, *self._opponent_pool, *self._analyst_pool]:
            if eng is None or id(eng) in seen_ids:
                continue
            seen_ids.add(id(eng))
            try:
                eng.quit()
            except Exception:
                pass
        self.opponent_engine = None
        self.analyst_engine = None
        self._opponent_pool.clear()
        self._analyst_pool.clear()
