import numpy as np
from collections import deque


class AdaptiveThreshold:
    """Adaptive thresholding over a rolling history of normal scores."""

    def __init__(
        self,
        window_size: int = 60,
        z_multiplier: float = 2.0,
        min_history: int = 8,
        ema_alpha: float = 0.35,
        quantile_guard: float = 0.98,
    ) -> None:
        self.window_size = window_size
        self.z_multiplier = z_multiplier
        self.min_history = min_history
        self.ema_alpha = ema_alpha
        self.quantile_guard = quantile_guard
        self.history = deque(maxlen=window_size)
        self.current_threshold = 0.0

    def _bootstrap_threshold(self, anomaly_score: float) -> float:
        """Compute threshold while history is still warming up."""
        if len(self.history) > 1:
            return float(np.quantile(self.history, self.quantile_guard))
        return anomaly_score * 1.5

    def _target_threshold(self) -> float:
        """Compute target threshold from current normal-score history."""
        mean_score = np.mean(self.history)
        std_score = np.std(self.history) + 1e-6
        high_quantile = float(np.quantile(self.history, self.quantile_guard))
        return max(mean_score + (self.z_multiplier * std_score), high_quantile)

    def update_and_check(self, anomaly_score: float) -> tuple[bool, float]:
        """Update threshold and return (is_anomaly, current_threshold)."""
        if len(self.history) < self.min_history:
            self.history.append(anomaly_score)
            self.current_threshold = self._bootstrap_threshold(anomaly_score)
            return False, self.current_threshold

        target_threshold = self._target_threshold()
        if self.current_threshold <= 0:
            self.current_threshold = target_threshold
        else:
            self.current_threshold = (
                (1 - self.ema_alpha) * self.current_threshold
                + self.ema_alpha * target_threshold
            )
        
        is_anomaly = anomaly_score > self.current_threshold

                # Only normal points are allowed to update baseline history.
        if not is_anomaly:
            self.history.append(anomaly_score)

        return is_anomaly, self.current_threshold
