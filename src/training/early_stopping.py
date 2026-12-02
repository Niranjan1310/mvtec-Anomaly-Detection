"""Early stopping utility."""

from __future__ import annotations


class EarlyStopping:
    """Stop training once validation score fails to improve for `patience` epochs."""

    def __init__(
        self,
        patience: int = 15,
        min_delta: float = 0.0,
        mode: str = "min",
    ) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = float("inf") if mode == "min" else float("-inf")
        self.should_stop = False

    def __call__(self, score: float) -> bool:
        """Update plateau counter and return True if training should halt."""
        if self.mode == "min":
            improved = score < self.best_score - self.min_delta
        else:
            improved = score > self.best_score + self.min_delta

        if improved:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1

        self.should_stop = self.counter >= self.patience
        return self.should_stop
