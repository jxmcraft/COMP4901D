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
        fixed_threshold: float | None = None,
        freeze_after_calls: int | None = None,
        log_material_moves: bool = True,
        material_rel_delta: float = 0.05,
        material_abs_delta: float = 1.0,
    ) -> None:
        self.window_size = window_size
        self.z_multiplier = z_multiplier
        self.min_history = min_history
        self.ema_alpha = ema_alpha
        self.quantile_guard = quantile_guard
        self.fixed_threshold = fixed_threshold
        self.freeze_after_calls = freeze_after_calls
        self.log_material_moves = log_material_moves
        self.material_rel_delta = material_rel_delta
        self.material_abs_delta = material_abs_delta
        self.history = deque(maxlen=window_size)
        self.current_threshold = 0.0
        self._frozen = False
        self._calls = 0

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
        self._calls += 1

        if self.fixed_threshold is not None:
            thr = float(self.fixed_threshold)
            return anomaly_score > thr, thr

        if self._frozen:
            return anomaly_score > self.current_threshold, self.current_threshold

        if len(self.history) < self.min_history:
            self.history.append(anomaly_score)
            self.current_threshold = self._bootstrap_threshold(anomaly_score)
            return False, self.current_threshold

        prev_thr = float(self.current_threshold)
        target_threshold = self._target_threshold()
        if self.current_threshold <= 0:
            self.current_threshold = target_threshold
        else:
            self.current_threshold = (
                (1 - self.ema_alpha) * self.current_threshold
                + self.ema_alpha * target_threshold
            )

        if (
            self.log_material_moves
            and prev_thr > 0
            and self.current_threshold > 0
        ):
            delta = abs(self.current_threshold - prev_thr)
            if delta >= self.material_abs_delta or delta / max(prev_thr, 1e-9) >= self.material_rel_delta:
                print(
                    f"[threshold] call={self._calls} prev={prev_thr:.4f} now={self.current_threshold:.4f} "
                    f"delta={delta:.4f} rel={delta / max(prev_thr, 1e-9):.4f}",
                    flush=True,
                )

        is_anomaly = anomaly_score > self.current_threshold

        # Only normal points are allowed to update baseline history.
        if not is_anomaly:
            self.history.append(anomaly_score)

        if (
            self.freeze_after_calls is not None
            and not self._frozen
            and self._calls >= self.freeze_after_calls
        ):
            self._frozen = True

        return is_anomaly, self.current_threshold
