import numpy as np
from collections import deque

class AdaptiveThreshold:
    """
    Handles Drift Adaptation using a rolling window of recent normal scores.
    """
    def __init__(
        self,
        window_size=60,
        z_multiplier=2.0,
        min_history=8,
        ema_alpha=0.35,
        quantile_guard=0.98,
    ):
        self.window_size = window_size
        self.z_multiplier = z_multiplier
        self.min_history = min_history
        self.ema_alpha = ema_alpha
        self.quantile_guard = quantile_guard
        self.history = deque(maxlen=window_size)
        self.current_threshold = 0.0

    def update_and_check(self, anomaly_score):
        """
        Takes a new anomaly score, updates the baseline if it's normal, 
        and determines if the current score is an anomaly.
        """
        if len(self.history) < self.min_history:
            # We don't have enough history to make a judgment yet.
            # Add everything to history and assume normal.
            self.history.append(anomaly_score)
            if len(self.history) > 1:
                self.current_threshold = float(np.quantile(self.history, self.quantile_guard))
            else:
                self.current_threshold = anomaly_score * 1.5
            return False, self.current_threshold

        # Calculate dynamic threshold based on recent history
        mean_score = np.mean(self.history)
        std_score = np.std(self.history) + 1e-6 # small epsilon to prevent zero division
        high_quantile = float(np.quantile(self.history, self.quantile_guard))
        
        target_threshold = max(mean_score + (self.z_multiplier * std_score), high_quantile)
        if self.current_threshold <= 0:
            self.current_threshold = target_threshold
        else:
            self.current_threshold = (
                (1 - self.ema_alpha) * self.current_threshold
                + self.ema_alpha * target_threshold
            )
        
        is_anomaly = anomaly_score > self.current_threshold
        
        # DRIFT ADAPTATION CRITICAL RULE:
        # Only add the score to history if it is NOT an anomaly. 
        # If we add anomalies to the history, the threshold will spike 
        # and subsequent anomalies will be ignored (poisoning the baseline).
        if not is_anomaly:
            self.history.append(anomaly_score)

        return is_anomaly, self.current_threshold
