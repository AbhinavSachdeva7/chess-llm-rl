from collections import deque


class Curriculum:
    def __init__(
        self,
        start_elo: int = 400,
        step: int = 200,
        win_rate_threshold: float = 0.6,
        min_games_at_level: int = 20,
        window: int = 30,
        max_elo: int = 3000,
    ):
        self.elo = int(start_elo)
        self.step = int(step)
        self.threshold = float(win_rate_threshold)
        self.min_games = int(min_games_at_level)
        self.window_size = int(window)
        self.max_elo = int(max_elo)
        self._results = deque(maxlen=window)
        self._games_at_level = 0

    def record(self, result: str) -> None:
        # Standard chess scoring: win=1.0, draw=0.5, loss=0.0.
        self._results.append(result)
        self._games_at_level += 1

    def win_rate(self) -> float:
        if not self._results:
            return 0.0
        pts = sum(1.0 if r == "win" else (0.5 if r == "draw" else 0.0) for r in self._results)
        return pts / len(self._results)

    def should_advance(self) -> bool:
        return (
            self.elo < self.max_elo
            and self._games_at_level >= self.min_games
            and len(self._results) >= self.min_games
            and self.win_rate() > self.threshold
        )

    def advance(self) -> int:
        self.elo = min(self.max_elo, self.elo + self.step)
        self._results.clear()
        self._games_at_level = 0
        return self.elo
