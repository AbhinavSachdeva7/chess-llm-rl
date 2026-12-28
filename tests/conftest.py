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

    m.play.side_effect = _play
    m.get_analyst.return_value = MagicMock()
    m.analyst_engine = m.get_analyst.return_value
    return m
