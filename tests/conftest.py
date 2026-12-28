import pytest
from unittest.mock import MagicMock


@pytest.fixture
def mock_analyst():
    """Stub SimpleEngine returning +25 cp (side-to-move POV; negated post-move = -50 cp delta)."""
    eng = MagicMock()
    info = {"score": MagicMock()}
    info["score"].relative.score = MagicMock(return_value=25)
    eng.analyse.return_value = info
    return eng


@pytest.fixture
def mock_stockfish():
    """Stub StockfishManager-like object. .play() returns the first legal move."""
    m = MagicMock()

    def _play(board, time_limit=0.1, nodes=None):
        return next(iter(board.legal_moves))

    def _play_batch(boards, time_limit=0.1, nodes=None):
        return [_play(b) for b in boards]

    def _score_all(fens, cache=None, nodes=None, time_limit=None):
        import chess
        return {fen: {mv.uci(): 0.0 for mv in chess.Board(fen).legal_moves} for fen in fens}

    def _score_moves(pairs, cache=None, nodes=None, time_limit=None):
        return {pair: 0.0 for pair in pairs}

    m.play.side_effect = _play
    m.play_batch.side_effect = _play_batch
    m.score_all_moves_batch.side_effect = _score_all
    m.score_moves_batch.side_effect = _score_moves
    m.get_analyst.return_value = MagicMock()
    m.analyst_engine = m.get_analyst.return_value
    return m
