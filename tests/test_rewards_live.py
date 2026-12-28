"""Live Stockfish integration test (marked `stockfish`, skipped if binary missing)."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import chess
import pytest

from chess_rl.rewards import (
    compute_move_reward,
    compute_reward,
    reward_format,
    reward_legality,
    reward_strategic,
)
from chess_rl.stockfish import PositionAnalysisCache, StockfishManager

_sf_missing = not (
    os.path.exists("stockfish/stockfish.exe")
    or os.path.exists("stockfish/stockfish")
)


@pytest.mark.stockfish
@pytest.mark.skipif(_sf_missing, reason="stockfish binary not found")
def test_live_stockfish_rewards_and_elo_reset():
    assert reward_format("<move>Nf3</move>", require_think=False) == 0.2
    assert reward_format("<move>O-O+</move>", require_think=False) == 0.2
    assert reward_format("I play e4", require_think=False) == -1.0

    b = chess.Board()
    assert reward_legality("<move>e4</move>", b) == 0.5
    assert reward_legality("<move>e5</move>", b) == -5.0

    mgr = StockfishManager(threads=1, hash_mb=32)
    try:
        # Verify UCI_LimitStrength resets properly when dropping 1400 -> 400
        assert mgr.set_opponent_elo(1400) == "uci_elo_1400"
        assert mgr.set_opponent_elo(400) == "skill0_rand50"

        analyst = mgr.get_analyst()
        cache = PositionAnalysisCache()

        r_e4 = reward_strategic("<move>e4</move>", b, analyst, cache=cache, nodes=20000)
        r_a4 = reward_strategic("<move>a4</move>", b, analyst, cache=cache, nodes=20000)
        assert r_e4 is not None and r_a4 is not None
        assert r_e4 > r_a4, f"Expected e4 ({r_e4}) > a4 ({r_a4})"

        # Repeat e4 should hit cache identically
        r_e4_cached = reward_strategic("<move>e4</move>", b, analyst, cache=cache, nodes=20000)
        assert r_e4_cached == r_e4
        assert cache.hits >= 2

        tot_move, delta_move = compute_move_reward(b.parse_san("e4"), b, analyst, cache=cache, nodes=20000)
        assert delta_move == r_e4
        assert tot_move >= r_e4

        combined = compute_reward("<move>e4</move>", b, analyst, require_think=False, cache=cache, nodes=20000)
        assert combined > 0.0
    finally:
        mgr.close()
