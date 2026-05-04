"""Adaptive z-score thresholding for anomaly detection."""

from __future__ import annotations

from collections import deque
from typing import Deque, Optional

import numpy as np


class AdaptiveThreshold:
    """Rolling-window z-score threshold for anomaly detection.
    
    Maintains a sliding window of recent scores and dynamically computes
    threshold as: mean + sigma * std
    """

    def __init__(
        self,
        window_size: int = 100,
        sigma: float = 2.5,
        warmup_samples: int = 20,
    ) -> None:
        self.window_size = window_size
        self.sigma = sigma
        self.warmup_samples = warmup_samples
        self._window: Deque[float] = deque(maxlen=window_size)
        self._samples_seen = 0

    def reset(self) -> None:
        """Clear all statistics and warmup counter."""
        self._window.clear()
        self._samples_seen = 0

    def update(self, score: float) -> None:
        """Add a new score to the window."""
        self._window.append(float(score))
        self._samples_seen += 1

    def get_threshold(self) -> float:
        """Compute current threshold; returns inf during warmup."""
        if self._samples_seen < self.warmup_samples or len(self._window) < 2:
            return float("inf")
        scores = np.array(list(self._window), dtype=np.float64)
        mean = float(np.mean(scores))
        std = float(np.std(scores))
        return mean + self.sigma * std

    def is_anomaly(self, score: float) -> bool:
        """Check if score exceeds current threshold."""
        return score > self.get_threshold()

    def get_stats(self) -> tuple[Optional[float], Optional[float]]:
        """Return (mean, std) if enough data, else (None, None)."""
        if len(self._window) < 2:
            return None, None
        scores = np.array(list(self._window), dtype=np.float64)
        return float(np.mean(scores)), float(np.std(scores))

