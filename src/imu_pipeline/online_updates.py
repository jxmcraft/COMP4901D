"""Independent online model updates for live monitoring (PEM-only)."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional

import numpy as np
import torch

from imu_pipeline import config
from imu_pipeline.models import (
    PredictionModel,
    train_prediction_model,
)


@dataclass(slots=True)
class OnlineUpdateConfig:
    enabled: bool = config.ONLINE_UPDATE_ENABLED
    buffer_size: int = config.ONLINE_UPDATE_BUFFER_SIZE
    min_buffer_size: int = config.ONLINE_UPDATE_MIN_BUFFER_SIZE
    score_window: int = config.ONLINE_UPDATE_SCORE_WINDOW
    update_every_windows: int = config.ONLINE_UPDATE_EVERY_WINDOWS
    update_every_seconds: float = config.ONLINE_UPDATE_EVERY_SECONDS
    learning_rate: float = config.ONLINE_UPDATE_LR
    pem_epochs: int = config.ONLINE_UPDATE_PEM_EPOCHS
    batch_size: int = config.ONLINE_UPDATE_BATCH_SIZE
    safe_sigma: float = config.ONLINE_UPDATE_SAFE_SIGMA
    warmup_samples: int = config.ONLINE_UPDATE_WARMUP_SAMPLES
    batch_trigger_size: int = config.ONLINE_UPDATE_BATCH_TRIGGER_SIZE
    trigger_on_drift: bool = config.ONLINE_UPDATE_ON_DRIFT
    update_mode: str = "inline"


class OnlineUpdateManager:
    """Buffer and periodically retrain PEM on safe live samples."""

    def __init__(
        self,
        pem_model: PredictionModel,
        device: str | torch.device = "cpu",
        config_: Optional[OnlineUpdateConfig] = None,
    ) -> None:
        self.pem = pem_model
        self.device = torch.device(device)
        self.config = config_ or OnlineUpdateConfig()
        self._samples: Deque[np.ndarray] = deque(maxlen=self.config.buffer_size)
        self._pem_scores: Deque[float] = deque(maxlen=self.config.score_window)
        self._windows_since_update = 0
        self._last_update_ts = time.time()
        self._pending_reason: Optional[str] = None
        self._warmup_seen = 0

    def reset(self) -> None:
        """Clear all buffers and counters."""
        self._samples.clear()
        self._pem_scores.clear()
        self._windows_since_update = 0
        self._last_update_ts = time.time()
        self._pending_reason = None
        self._warmup_seen = 0

    def buffer_size(self) -> int:
        """Current number of buffered samples."""
        return len(self._samples)

    def has_pending_update(self) -> bool:
        """Check if update is queued."""
        return self._pending_reason is not None

    def observe(
        self,
        feature_vec: np.ndarray,
        pem_score: float,
        *,
        safe_sample: bool,
        drift_signal: bool = False,
    ) -> bool:
        """Store a live sample and run a scheduled update if one is due.
        
        Args:
            feature_vec: Feature vector
            pem_score: PEM prediction error score
            safe_sample: Whether sample is classified as "normal" (low anomaly score)
            drift_signal: Whether drift detector triggered
        
        Returns:
            True if update was executed, False otherwise.
        """
        if not self.config.enabled:
            return False

        now = time.time()
        self._windows_since_update += 1
        self._pem_scores.append(float(pem_score))

        if self._should_store_sample(safe_sample, pem_score):
            self._samples.append(np.asarray(feature_vec, dtype=np.float32).ravel())
            self._warmup_seen += 1

        due_reason = self._due_reason(now, drift_signal)
        if due_reason is not None:
            if self.config.update_mode == "batch":
                self._pending_reason = due_reason
            else:
                return self._run_update(due_reason)

        if self._pending_reason is not None and len(self._samples) >= self.config.batch_trigger_size:
            return self._run_update(self._pending_reason)

        return False

    def flush(self) -> bool:
        """Run any queued batch update immediately if enough samples are buffered."""
        if self._pending_reason is None or len(self._samples) < self.config.min_buffer_size:
            return False
        return self._run_update(self._pending_reason)

    def _should_store_sample(self, safe_sample: bool, pem_score: float) -> bool:
        """Decide whether to buffer a sample for retraining."""
        if not safe_sample:
            return False
        if self._warmup_seen < self.config.warmup_samples:
            return True

        pem_limit = self._safe_score_limit(self._pem_scores)
        if pem_limit is None:
            return False
        return pem_score <= pem_limit

    def _safe_score_limit(self, scores) -> Optional[float]:
        """Compute safe score limit: mean + safe_sigma * std."""
        if len(scores) < 2:
            return None
        arr = np.asarray(scores, dtype=np.float64)
        return float(np.mean(arr) + self.config.safe_sigma * np.std(arr))

    def _due_reason(self, now: float, drift_signal: bool) -> Optional[str]:
        """Check if an update is due."""
        if drift_signal and self.config.trigger_on_drift:
            return "drift"
        if self.config.update_every_windows > 0 and self._windows_since_update >= self.config.update_every_windows:
            return "frequency"
        if self.config.update_every_seconds > 0.0 and (now - self._last_update_ts) >= self.config.update_every_seconds:
            return "time"
        return None

    def _run_update(self, _reason: str) -> bool:
        """Execute PEM retraining on buffered samples."""
        if len(self._samples) < self.config.min_buffer_size:
            return False

        feats = np.stack(list(self._samples), axis=0)
        train_prediction_model(
            self.pem,
            feats,
            history=config.PEM_HISTORY,
            epochs=self.config.pem_epochs,
            lr=self.config.learning_rate,
            batch_size=self.config.batch_size,
            device=self.device,
        )
        self.pem.eval()
        self._windows_since_update = 0
        self._last_update_ts = time.time()
        self._pending_reason = None
        return True

